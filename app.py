import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
import base64
from io import BytesIO
import streamlit.components.v1 as components
from config import MODEL_PATH, IMAGE_SIZE, CLASS_NAMES
from gradcam import make_gradcam, overlay_heatmap

st.set_page_config(page_title="Diabetic Retinopathy Screening", page_icon="👁️")
st.title("Diabetic Retinopathy Screening")
st.caption("Research prototype using binary DR / No DR classification.")

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return tf.keras.models.load_model(MODEL_PATH)

model = load_model()
if model is None:
    st.error("Trained model not found. Run `python train.py` in the project terminal first.")
    st.stop()

uploaded = st.file_uploader("Upload a retinal fundus image", type=["jpg", "jpeg", "png"])
if uploaded is not None:
    image = Image.open(uploaded).convert("RGB")
    display_image = image.resize(IMAGE_SIZE)
    arr = np.asarray(display_image, dtype=np.float32)
    batch = np.expand_dims(arr, axis=0)
    batch = tf.keras.applications.efficientnet.preprocess_input(batch)

    probabilities = model.predict(batch, verbose=0)[0]
    predicted_index = int(np.argmax(probabilities))
    predicted_class = CLASS_NAMES[predicted_index]

    st.subheader("Prediction")
    if predicted_class == "DR":
        st.warning("DR detected by the model")
    else:
        st.success("No DR detected by the model")

    st.write(f"**Predicted class:** {predicted_class.replace('_', ' ')}")
    st.write(f"**Model probability:** {probabilities[predicted_index] * 100:.2f}%")

    st.subheader("Class probabilities")
    st.progress(float(probabilities[0]), text=f"DR: {probabilities[0] * 100:.2f}%")
    st.progress(float(probabilities[1]), text=f"No DR: {probabilities[1] * 100:.2f}%")


    # st.subheader("Grad-CAM visualization")
    #
    # try:
    #     heatmap = make_gradcam(model, batch)
    #
    #     original_array = np.asarray(
    #         display_image.convert("RGB"),
    #         dtype=np.uint8
    #     )
    #
    #     overlay = overlay_heatmap(original_array, heatmap)
    #
    #     original_buffer = BytesIO()
    #     display_image.convert("RGB").save(
    #         original_buffer, format="PNG"
    #     )
    #
    #     overlay_buffer = BytesIO()
    #     Image.fromarray(overlay).save(
    #         overlay_buffer, format="PNG"
    #     )
    #
    #     col1, col2 = st.columns(2)
    #
    #     with col1:
    #         st.image(
    #             original_buffer.getvalue(),
    #             caption="Original Retinal Image",
    #             output_format="PNG"
    #         )
    #
    #     with col2:
    #         st.image(
    #             overlay_buffer.getvalue(),
    #             caption="Grad-CAM Heatmap Overlay",
    #             output_format="PNG"
    #         )

    st.subheader("Grad-CAM Visualization")

    try:
        # Generate heatmap
        heatmap = make_gradcam(model, batch)

        # Original image
        original_array = np.asarray(
            display_image.convert("RGB"),
            dtype=np.uint8
        )

        # Generate overlay
        overlay = overlay_heatmap(original_array, heatmap)

        # Convert original image to PNG bytes
        original_buffer = BytesIO()
        Image.fromarray(original_array).save(
            original_buffer, format="PNG"
        )

        # Convert Grad-CAM image to PNG bytes
        gradcam_buffer = BytesIO()
        Image.fromarray(
            np.asarray(overlay, dtype=np.uint8)
        ).save(gradcam_buffer, format="PNG")

        # Encode images into Base64
        original_base64 = base64.b64encode(
            original_buffer.getvalue()
        ).decode("utf-8")

        gradcam_base64 = base64.b64encode(
            gradcam_buffer.getvalue()
        ).decode("utf-8")

        # HTML image viewer
        html_code = f"""
        <html>
        <head>
        <style>
            body {{
                background-color: #0e1117;
                color: white;
                font-family: Arial, sans-serif;
                margin: 0;
            }}

            .container {{
                display: flex;
                gap: 20px;
                justify-content: center;
                flex-wrap: wrap;
            }}

            .image-box {{
                flex: 1;
                min-width: 260px;
                text-align: center;
            }}

            img {{
                width: 100%;
                max-width: 400px;
                height: auto;
                border-radius: 10px;
                border: 2px solid #444;
            }}

            h3 {{
                color: white;
                font-size: 17px;
            }}
        </style>
        </head>

        <body>
            <div class="container">

                <div class="image-box">
                    <h3>Original Retinal Image</h3>
                    <img src="data:image/png;base64,{original_base64}">
                </div>

                <div class="image-box">
                    <h3>Grad-CAM Heatmap Overlay</h3>
                    <img src="data:image/png;base64,{gradcam_base64}">
                </div>

            </div>
        </body>
        </html>
        """

        components.html(
            html_code,
            height=440,
            scrolling=False
        )

        st.success("Both images generated successfully.")

    except Exception as e:
        st.error(f"Grad-CAM visualization error: {e}")
        st.exception(e)


    except Exception as e:
        st.error(f"Grad-CAM Error: {e}")
        st.exception(e)


    except Exception as exc:
        st.error(f"Grad-CAM Error: {str(exc)}")
        st.exception(exc)




    except Exception as exc:
        st.warning(f"Grad-CAM could not be generated: {exc}")

st.divider()
st.caption(
    "For research and educational use only. This binary model is not a medical diagnosis "
    "and must not replace assessment by a qualified eye-care professional."
)
