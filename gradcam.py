import tensorflow as tf
import numpy as np
import cv2
import matplotlib.pyplot as plt


def make_gradcam_heatmap(img_array, model, last_conv_layer_name):

    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[
            model.get_layer(last_conv_layer_name).output,
            model.output
        ]
    )

    with tf.GradientTape() as tape:

        conv_outputs, predictions = grad_model(img_array)

        pred_index = tf.argmax(predictions[0])

        class_channel = predictions[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]

    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]

    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0)

    heatmap /= tf.math.reduce_max(heatmap)

    return heatmap.numpy()


def save_gradcam(img_path, heatmap, save_path):

    img = cv2.imread(img_path)

    heatmap = np.uint8(255 * heatmap)

    jet = plt.get_cmap("jet")

    jet_colors = jet(np.arange(256))[:, :3]

    jet_heatmap = jet_colors[heatmap]

    jet_heatmap = cv2.resize(
        jet_heatmap,
        (img.shape[1], img.shape[0])
    )

    jet_heatmap = np.uint8(255 * jet_heatmap)

    jet_heatmap = cv2.cvtColor(
        jet_heatmap,
        cv2.COLOR_RGB2BGR
    )

    superimposed = cv2.addWeighted(
        img,
        0.6,
        jet_heatmap,
        0.4,
        0
    )

    cv2.imwrite(save_path, superimposed)