import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
from tensorflow.keras import layers

MODEL_PATH = "models/footwear_cgan_generator.keras"
CLASS_NAMES = ["Boot", "Sandal", "Shoe"]
NOISE_DIM = 100
COLUMNS = 4
SCALE = 3

st.set_page_config(page_title="Footwear Generator", page_icon="👟", layout="centered")

st.markdown(
    """
    <style>
    .stApp { background: #F5F4ED; }
    html, body, [class*="st-"] { color: #3D3929; }
    h1 { font-family: Georgia, "Times New Roman", serif; font-weight: 500; text-align: center; }
    #MainMenu, footer, header { visibility: hidden; }
    .block-container { max-width: 640px; padding-top: 4rem; }
    .stButton > button {
        width: 100%; background: #C96442; color: #fff; border: 0;
        border-radius: 12px; padding: 0.6rem 1rem; font-weight: 500;
    }
    .stButton > button:hover { background: #B5573A; color: #fff; }
    div[data-testid="stImage"] img { border-radius: 14px; }
    </style>
    """,
    unsafe_allow_html=True,
)


def build_generator():
    noise = tf.keras.Input(shape=(NOISE_DIM,))
    label = tf.keras.Input(shape=(len(CLASS_NAMES),))
    x = layers.Concatenate()([noise, label])

    x = layers.Dense(4 * 5 * 256, use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU()(x)
    x = layers.Reshape((4, 5, 256))(x)

    for filters in [128, 64, 32]:
        x = layers.Conv2DTranspose(filters, (5, 5), strides=(2, 2), padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.LeakyReLU()(x)

    image = layers.Conv2DTranspose(1, (5, 5), strides=(2, 2), padding="same", use_bias=False,
                                   activation="tanh")(x)
    return tf.keras.Model([noise, label], image, name="generator")


@st.cache_resource
def load_generator():
    model = build_generator()
    model.load_weights(MODEL_PATH)  # weights only, independent of the Keras version
    return model


def generate(model, class_name, n):
    label = tf.one_hot([CLASS_NAMES.index(class_name)] * n, len(CLASS_NAMES))
    noise = tf.random.normal([n, NOISE_DIM])
    images = model([noise, label], training=False).numpy()[:, :, :, 0]
    return ((images * 127.5) + 127.5).clip(0, 255).astype(np.uint8)


def make_grid(images, columns=COLUMNS, pad=8):
    n, h, w = images.shape
    rows = -(-n // columns)
    canvas = np.full((rows * (h + pad) + pad, columns * (w + pad) + pad), 255, np.uint8)
    for i, img in enumerate(images):
        r, c = divmod(i, columns)
        y, x = pad + r * (h + pad), pad + c * (w + pad)
        canvas[y:y + h, x:x + w] = img
    grid = Image.fromarray(canvas)
    return grid.resize((grid.width * SCALE, grid.height * SCALE), Image.LANCZOS)


st.title("Footwear Generator")

class_name = st.segmented_control("Type", CLASS_NAMES, default=CLASS_NAMES[0])
count = st.select_slider("Images", options=[4, 8, 12], value=8)

if st.button("Generate") and class_name:
    with st.spinner("Generating..."):
        images = generate(load_generator(), class_name, count)
    st.image(make_grid(images), width="stretch")