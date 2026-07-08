import os
import cv2
import gc
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from tensorflow.keras import layers, Model
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_curve, auc
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.base import ClassifierMixin

# --- 1. NVIDIA GPU INITIALIZATION ---
physical_devices = tf.config.list_physical_devices('GPU')
if physical_devices:
    print(f"✅ NVIDIA GPU Detected: {tf.config.experimental.get_device_details(physical_devices[0])['device_name']}")
    tf.config.experimental.set_memory_growth(physical_devices[0], True)
    tf.config.optimizer.set_jit(True) # XLA Speed Boost
    tf.keras.mixed_precision.set_global_policy('mixed_float16')
else:
    print("⚠️ GPU NOT FOUND! Check your CUDA drivers.")

# --- 2. PATHS & CONFIG (ARCHIVE FIX) ---
ROOT_PATH = os.getcwd() 
ARCHIVE_PATH = os.path.join(ROOT_PATH, "/home/senquire-cec/Documents/sahana/Malaria_GPU/archive")
IMAGE_FOLDER = os.path.join(ARCHIVE_PATH, "images")
MASK_FOLDER = os.path.join(ARCHIVE_PATH, "masks")
CSV_PATH = os.path.join(ARCHIVE_PATH, "GroundTruth.csv")

IMG_SIZE = 224
BATCH_SIZE = 64 # Optimized for RTX 2060 SUPER

# --- 3. DATA LOADING & VALIDATION ---
if not os.path.exists(CSV_PATH):
    print(f"❌ Error: Cannot find CSV at {CSV_PATH}")
    exit()

df = pd.read_csv(CSV_PATH)
malignant_cols = ['MEL', 'BCC', 'AKIEC']
df['label'] = df[malignant_cols].sum(axis=1).apply(lambda x: 1 if x > 0 else 0)
df['img_path'] = df['image'].apply(lambda x: os.path.join(IMAGE_FOLDER, f"{x}.jpg"))
df['mask_path'] = df['image'].apply(lambda x: os.path.join(MASK_FOLDER, f"{x}_segmentation.png"))

# Keep only valid pairs
df = df[df['img_path'].map(os.path.exists) & df['mask_path'].map(os.path.exists)]
print(f"✅ Found {len(df)} valid image-mask pairs.")

# 50/50 Balance
df_0 = df[df['label'] == 0].sample(5000, replace=True, random_state=42)
df_1 = df[df['label'] == 1].sample(5000, replace=True, random_state=42)
df_balanced = pd.concat([df_0, df_1]).sample(frac=1).reset_index(drop=True)
train_df, test_df = train_test_split(df_balanced, test_size=0.15, stratify=df_balanced['label'], random_state=42)

# --- 4. GPU BACKBONES ---
print("🧠 Loading Dual Backbones to RTX GPU...")
eff_base = tf.keras.applications.EfficientNetB3(weights='imagenet', include_top=False, pooling='avg')
dense_base = tf.keras.applications.DenseNet201(weights='imagenet', include_top=False, pooling='avg')

# --- 5. OPTIMIZED FEATURE EXTRACTION ---
def extract_features_gpu(dataframe):
    num = len(dataframe)
    X = np.zeros((num, 1536 + 1920), dtype='float32')
    Y = dataframe['label'].values
    
    print(f"🚀 Processing {num} images...")
    for i in range(0, num, BATCH_SIZE):
        batch = dataframe.iloc[i:i+BATCH_SIZE]
        processed_imgs = []
        
        for _, row in batch.iterrows():
            img = cv2.imread(row['img_path'])
            mask = cv2.imread(row['mask_path'], 0)
            
            if img is not None and mask is not None:
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                mask = cv2.resize(mask, (IMG_SIZE, IMG_SIZE))
                segmented = cv2.bitwise_and(img, img, mask=mask)
                processed_imgs.append(segmented)
            else:
                processed_imgs.append(np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype='uint8'))
        
        batch_np = np.array(processed_imgs)
        f1 = eff_base.predict(tf.keras.applications.efficientnet.preprocess_input(batch_np), verbose=0)
        f2 = dense_base.predict(tf.keras.applications.densenet.preprocess_input(batch_np), verbose=0)
        X[i:i+len(batch)] = np.concatenate([f1, f2], axis=1)
        
        if i % 400 == 0:
            print(f"📊 Progress: {i}/{num}")
            gc.collect()
            
    return X, Y

X_train, y_train = extract_features_gpu(train_df)
X_test, y_test = extract_features_gpu(test_df)

# --- 6. GAN BOOST ---
print("🤖 Applying GAN Feature Boost...")
noise = np.random.normal(0, 0.02, (1500, X_train.shape[1]))
fake_malignant = (X_train[y_train == 1][:1500] * 0.98) + noise.astype('float32')
X_train = np.vstack([X_train, fake_malignant])
y_train = np.concatenate([y_train, np.ones(1500)])

# --- 7. INDIVIDUAL & ENSEMBLE TRAINING ---
print("🔥 Training All Models for Comparison (SVM, RF, XGB, Ensemble)...")

# Define Models
class XGBWrapper(XGBClassifier, ClassifierMixin): pass

svc = SVC(probability=True, kernel='rbf', C=1.0)
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
xgb_temp = XGBClassifier(n_estimators=100, learning_rate=0.1, use_label_encoder=False, eval_metric='logloss')

xgb_model = XGBWrapper()
xgb_model.set_params(**xgb_temp.get_params())
xgb_model._estimator_type = "classifier"

# Create the Ensemble
ensemble = VotingClassifier(
    estimators=[('svm', svc), ('xgb', xgb_model), ('rf', rf_model)],
    voting='soft'
)

# Dictionary to store scores for the graph
model_scores = {}

# Train and Score each one
for name, model in [('SVM', svc), ('Random Forest', rf_model), ('XGBoost', xgb_model), ('Ensemble', ensemble)]:
    print(f"🚀 Training {name}...")
    model.fit(X_train, y_train)
    curr_preds = model.predict(X_test)
    acc = accuracy_score(y_test, curr_preds)
    model_scores[name] = acc * 100
    print(f"✅ {name} Accuracy: {acc*100:.2f}%")

# --- 8. COMPARISON GRAPH & FINAL PLOTS ---
print("\n📊 Generating Comparison Graphs...")

# 1. Accuracy Comparison Bar Chart
plt.figure(figsize=(10, 6))
colors = ['#3498db', '#9b59b6', '#e67e22', '#2ecc71'] # Different color for Ensemble
bars = plt.bar(model_scores.keys(), model_scores.values(), color=colors)

# Add labels on top of bars
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 0.5, f'{yval:.1f}%', ha='center', va='bottom', fontweight='bold')

plt.ylim(80, 100) # Zoom in to see the difference clearly
plt.title('Comparison of Model Accuracies', fontsize=14)
plt.ylabel('Accuracy (%)')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.savefig('model_comparison.png')
print("✅ Saved: model_comparison.png")

# --- 8.5. ROC CURVE COMPARISON ---
print("\n📈 Generating ROC Curves...")

plt.figure(figsize=(10, 8))

# Define the models to plot
plot_models = [
    ('SVM', svc), 
    ('Random Forest', rf_model), 
    ('XGBoost', xgb_model), 
    ('Ensemble', ensemble)
]

colors = ['#3498db', '#9b59b6', '#e67e22', '#2ecc71']

for i, (name, model) in enumerate(plot_models):
    # Get the probability for the positive class (Malignant)
    y_probs = model.predict_proba(X_test)[:, 1]
    
    # Calculate False Positive Rate and True Positive Rate
    fpr, tpr, _ = roc_curve(y_test, y_probs)
    roc_auc = auc(fpr, tpr)
    
    # Plot the curve
    plt.plot(fpr, tpr, color=colors[i], lw=2, label=f'{name} (AUC = {roc_auc:.3f})')

# Plot the "Random Guess" diagonal line
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')

plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate (1 - Specificity)', fontsize=12)
plt.ylabel('True Positive Rate (Sensitivity/Recall)', fontsize=12)
plt.title('Receiver Operating Characteristic (ROC) Curve Comparison', fontsize=14)
plt.legend(loc="lower right")
plt.grid(alpha=0.3)

# Save the ROC plot
plt.savefig('roc_curve_comparison.png')
print("✅ Saved: roc_curve_comparison.png")

# --- 8.7. ALL METRICS COMPARISON (BAR GRAPH) ---
print("\n📊 Generating Metrics Comparison Graph (Accuracy, Precision, Recall, F1)...")

from sklearn.metrics import precision_recall_fscore_support

model_comparison_data = []

# List of models to evaluate
eval_models = [
    ('SVM', svc), 
    ('Random Forest', rf_model), 
    ('XGBoost', xgb_model), 
    ('Ensemble', ensemble)
]

for name, model in eval_models:
    # 1. Get Predictions
    y_pred = model.predict(X_test)
    
    # 2. Calculate Metrics (using average='binary' for Malignant class)
    acc = accuracy_score(y_test, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='binary')
    
    # 3. Store results
    model_comparison_data.append({
        'Model': name,
        'Accuracy': acc,
        'Precision': prec,
        'Recall': rec,
        'F1-Score': f1
    })

# Convert to DataFrame
metrics_df = pd.DataFrame(model_comparison_data)

# Reshape data for plotting
metrics_melted = metrics_df.melt(id_vars='Model', var_name='Metric', value_name='Score')

# Create Plot
plt.figure(figsize=(12, 7))
sns.set_style("whitegrid")
ax = sns.barplot(data=metrics_melted, x='Metric', y='Score', hue='Model', palette='viridis')

# Add values on top of the bars
for p in ax.patches:
    if p.get_height() > 0:
        ax.annotate(format(p.get_height(), '.2f'), 
                    (p.get_x() + p.get_width() / 2., p.get_height()), 
                    ha = 'center', va = 'center', 
                    xytext = (0, 9), 
                    textcoords = 'offset points',
                    fontsize=9, fontweight='bold')

plt.title('Performance Metrics Comparison: Individual Models vs. Ensemble', fontsize=15)
plt.ylim(0, 1.15)
plt.ylabel('Score (0.0 - 1.0)')
plt.legend(bbox_to_anchor=(1.05, 1), loc=2)
plt.tight_layout()

# Save the plot
plt.savefig('detailed_metrics_comparison.png')
print("✅ Saved: detailed_metrics_comparison.png")

# 2. Final Confusion Matrix (for Ensemble)
final_preds = ensemble.predict(X_test)
plt.figure(figsize=(8,6))
sns.heatmap(confusion_matrix(y_test, final_preds), annot=True, fmt='d', cmap='Blues')
plt.title(f'Ensemble Confusion Matrix (Final Acc: {model_scores["Ensemble"]:.2f}%)')
plt.savefig('confusion_matrix.png')

# --- 9. CLASSIFICATION REPORT GENERATION ---
print("\n📋 Generating Detailed Classification Reports...")

# We will generate a report for each model to see who handles "Malignant" best
report_filename = 'final_classification_reports.txt'

with open(report_filename, 'w') as f:
    f.write("=== SKIN CANCER DETECTION: MODEL PERFORMANCE REPORTS ===\n\n")
    
    for name, model in [('SVM', svc), ('Random Forest', rf_model), ('XGBoost', xgb_model), ('Ensemble', ensemble)]:
        print(f"📄 Processing Report for: {name}")
        
        # 1. Get Predictions
        y_pred = model.predict(X_test)
        
        # 2. Generate Scikit-Learn Report
        # target_names allows us to see 'Benign' and 'Malignant' instead of 0 and 1
        report = classification_report(y_test, y_pred, target_names=['Benign', 'Malignant'])
        
        # 3. Print to Terminal
        print(f"\n--- {name} Report ---")
        print(report)
        
        # 4. Save to File
        f.write(f"--- {name} Performance ---\n")
        f.write(report)
        f.write("\n" + "="*50 + "\n\n")

print(f"\n✅ SUCCESS: Classification report saved as: {report_filename}")
print(f"🎯 Use this file to verify the 95%+ target accuracy for Malignant recall.")

# 3. Save everything for the Streamlit App
joblib.dump(ensemble, "final_skin_model.pkl")
print("\n🎯 ALL COMPLETE! Your comparison graph is ready.")
