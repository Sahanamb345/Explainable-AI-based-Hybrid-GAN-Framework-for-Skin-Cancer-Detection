import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
import joblib
from PIL import Image
from xgboost import XGBClassifier
from sklearn.base import ClassifierMixin

# --- 1. MANDATORY: MATCH THE TRAINING CLASS ---
class XGBWrapper(XGBClassifier, ClassifierMixin): 
    pass

# --- 2. SETTINGS & MODEL LOADING ---
st.set_page_config(page_title="Skin Cancer AI", layout="wide")
st.title("命 High-Precision Skin Cancer Diagnostic")

@st.cache_resource
def load_all_models():
    eff_model = tf.keras.applications.EfficientNetB3(
        weights='imagenet', include_top=False, pooling='avg'
    )
    dense_model = tf.keras.applications.DenseNet201(
        weights='imagenet', include_top=False, pooling='avg'
    )
    ensemble = joblib.load("final_skin_model.pkl")
    return eff_model, dense_model, ensemble

eff_backbone, dense_backbone, classifier = load_all_models()

# --- 3. GRAD-CAM FUNCTION ---
def get_gradcam(img_batch, model):
    last_conv_layer = model.get_layer("top_conv")

    grad_model = tf.keras.models.Model(
        inputs=model.input,
        outputs=[last_conv_layer.output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, preds = grad_model(img_batch)
        class_channel = preds[:, 1]  # malignant class

    grads = tape.gradient(class_channel, conv_outputs)

    if grads is None:
        raise ValueError("Gradients are None")

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    # Normalize
    heatmap = np.maximum(heatmap, 0)
    heatmap /= (np.max(heatmap) + 1e-10)

    # 🔥 BOOST RED VISIBILITY
    heatmap = np.power(heatmap, 0.5)

    return heatmap

# --- 4. PREPROCESSING ---
def prepare_input(image):
    img = np.array(image.convert('RGB'))
    img_res = cv2.resize(img, (224, 224))
    
    # Segmentation
    gray = cv2.cvtColor(img_res, cv2.COLOR_RGB2GRAY)
    _, mask = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    img_seg = cv2.bitwise_and(img_res, img_res, mask=mask)
    
    img_batch = np.expand_dims(img_res, axis=0).astype('float32')
    return img_res, img_seg, img_batch

# --- 5. STREAMLIT UI ---
uploaded_file = st.file_uploader("Upload Image...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    img_orig, img_seg, img_batch = prepare_input(Image.open(uploaded_file))

    col1, col2, col3 = st.columns(3)

    with col1:
        st.image(img_orig, caption="Original Image", use_container_width=True)

    with col2:
        st.image(img_seg, caption="Segmented Lesion", use_container_width=True)

    with st.spinner('Analyzing...'):
        # Preprocessing
        f1_in = tf.keras.applications.efficientnet.preprocess_input(img_batch.copy())
        f2_in = tf.keras.applications.densenet.preprocess_input(img_batch.copy())

        # Prediction
        f1 = eff_backbone.predict(f1_in, verbose=0)
        f2 = dense_backbone.predict(f2_in, verbose=0)

        features = np.concatenate([f1, f2], axis=1)

        probs = classifier.predict_proba(features)[0]
        mal_prob = probs[1]

        # --- Grad-CAM ---
        try:
            heatmap = get_gradcam(f1_in, eff_backbone)
            heatmap_resized = cv2.resize(heatmap, (224, 224))

            # 🔥 Keep strongest regions
            threshold = np.percentile(heatmap_resized, 80)
            heatmap_resized[heatmap_resized < threshold] = 0

            # Convert to color
            heatmap_uint8 = np.uint8(255 * heatmap_resized)
            heatmap_color = cv2.applyColorMap(
                heatmap_uint8, cv2.COLORMAP_JET
            )

            # Convert BGR → RGB
            heatmap_color = cv2.cvtColor(
                heatmap_color, cv2.COLOR_BGR2RGB
            )

            # Apply segmentation mask
            mask_binary = cv2.cvtColor(img_seg, cv2.COLOR_RGB2GRAY)
            mask_binary = (mask_binary > 0).astype(np.uint8)
            heatmap_color[mask_binary == 0] = 0

            # 🔥 Strong overlay (RED clearly visible)
            grad_cam_img = cv2.addWeighted(
                img_orig, 0.5, heatmap_color, 0.7, 0
            )

            with col3:
                st.image(
                    grad_cam_img,
                    caption="AI Heatmap (Grad-CAM)",
                    use_container_width=True
                )

        except Exception as e:
            st.error(f"Grad-CAM Error: {str(e)}")

    st.divider()

    # --- Final Output ---
    if mal_prob > 0.25:
        st.error(f"**RESULT: MALIGNANT**")
    else:
        st.success(f"**RESULT: BENIGN**")
