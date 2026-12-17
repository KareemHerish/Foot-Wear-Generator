# Footwear Conditional GAN

A conditional GAN that generates grayscale footwear images for a chosen class: **Boot**, **Sandal** or **Shoe**. Includes the training notebook and a minimal Streamlit app.

**Live demo:** [https://your-app-name.streamlit.app](https://foot-wear-generator.streamlit.app/)

![Generated footwear](assets/final_results.png)

## How it works

| Network | Input | Output |
|---|---|---|
| Generator | noise (100) + one-hot class label | 64x80 grayscale image |
| Discriminator | image + class label | real / fake |

- DCGAN-style architecture conditioned on the class label
- Random shift, brightness and contrast augmentation on real and generated images
- Label smoothing, dropout and an EMA copy of the generator for stable, smoother results
- Dataset: [Footwear](https://www.kaggle.com/datasets/adityakadam1/footwear) (3,000 images, 1,000 per class)

## Training

![Training progress](assets/cgan_training.gif)

![Loss curves](assets/loss_curves.png)

## Project structure

```
.
├── main.py                  # Streamlit app
├── requirements.txt
├── .streamlit/config.toml   # theme
├── models/                  # trained generator weights
├── notebooks/               # training notebook
└── assets/                  # result images
```

## Run locally

```bash
pip install -r requirements.txt
streamlit run main.py
```

## Retrain

Open `notebooks/Footwear_conditional_gan.ipynb` in Colab (GPU), run all cells, then place the exported `footwear_cgan_generator.keras` in `models/`.
