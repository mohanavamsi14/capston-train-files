
import cv2
import numpy as np
import tensorflow as tf


def make_gradcam(model, image_array):

    last_conv_layer = model.get_layer("top_conv")

    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[last_conv_layer.output, model.output]
    )

    with tf.GradientTape() as tape:

        conv_outputs, predictions = grad_model(
            image_array, training=False
        )

        predicted_class = tf.argmax(predictions[0])
        class_score = predictions[:, predicted_class]

    gradients = tape.gradient(class_score, conv_outputs)

    pooled_gradients = tf.reduce_mean(
        gradients, axis=(0, 1, 2)
    )

    conv_outputs = conv_outputs[0]

    heatmap = tf.reduce_sum(
        conv_outputs * pooled_gradients, axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)

    heatmap = heatmap / (
        tf.reduce_max(heatmap) + tf.keras.backend.epsilon()
    )

    heatmap = heatmap.numpy()
    heatmap = cv2.resize(heatmap, (224, 224))

    return np.uint8(255 * heatmap)


def overlay_heatmap(original_rgb, heatmap, alpha=0.4):

    colored = cv2.applyColorMap(
        heatmap, cv2.COLORMAP_JET
    )

    colored = cv2.cvtColor(
        colored, cv2.COLOR_BGR2RGB
    )

    return cv2.addWeighted(
        np.asarray(original_rgb, dtype=np.uint8),
        1 - alpha,
        colored,
        alpha,
        0
    )
