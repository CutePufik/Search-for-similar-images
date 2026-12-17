import json
import pickle
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

ARTIFACTS_DIR = Path("artifacts")

st.set_page_config(page_title="Поиск похожих изображений", layout="wide")
st.title("Поиск похожих изображений")
st.write("Загрузите изображение — система найдёт K похожих фотографий из базы.")


@st.cache_resource
def load_assets():
    required_files = [
        "kmeans.pkl",
        "nearest_neighbors.pkl",
        "image_index.csv",
        "config.json",
    ]
    missing = [name for name in required_files if not (ARTIFACTS_DIR / name).exists()]
    if missing:
        raise FileNotFoundError(
            "Не найдены артефакты: " + ", ".join(missing)
            + ". Сначала выполните Jupyter Notebook до конца."
        )

    with open(ARTIFACTS_DIR / "kmeans.pkl", "rb") as file:
        codebook = pickle.load(file)
    with open(ARTIFACTS_DIR / "nearest_neighbors.pkl", "rb") as file:
        nearest_neighbors = pickle.load(file)
    index_table = pd.read_csv(
        ARTIFACTS_DIR / "image_index.csv",
        usecols=["id", "path"]
    )
    with open(ARTIFACTS_DIR / "config.json", "r", encoding="utf-8") as file:
        config = json.load(file)

    return codebook, nearest_neighbors, index_table, config


def encode_uploaded_image(uploaded_image, codebook, sift_nfeatures):
    image = ImageOps.exif_transpose(uploaded_image).convert("RGB")
    rgb = np.asarray(image)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    sift = cv2.SIFT_create(nfeatures=int(sift_nfeatures))
    _, descriptors = sift.detectAndCompute(gray, None)

    if descriptors is None or len(descriptors) == 0:
        return None, 0

    descriptors = descriptors.astype(np.float32, copy=False)
    word_ids = codebook.predict(descriptors)
    histogram = np.bincount(word_ids, minlength=codebook.n_clusters).astype(np.float32)
    norm = np.linalg.norm(histogram)
    if norm == 0:
        return None, len(descriptors)

    return histogram / norm, len(descriptors)


try:
    codebook, nearest_neighbors, index_table, config = load_assets()
except Exception as error:
    st.error(str(error))
    st.stop()

if index_table.empty:
    st.error("База изображений пуста.")
    st.stop()

max_k = min(20, len(index_table))
k = st.slider(
    "Количество похожих изображений (K)",
    min_value=1,
    max_value=max_k,
    value=min(5, max_k)
)

uploaded_file = st.file_uploader(
    "Загрузите изображение",
    type=["png", "jpg", "jpeg", "webp", "tiff", "tif", "bmp"]
)

if uploaded_file is not None:
    try:
        query_image = ImageOps.exif_transpose(Image.open(uploaded_file)).convert("RGB")
        st.subheader("Исходное изображение")
        st.image(query_image, width=350)

        if st.button("Найти похожие изображения", type="primary"):
            with st.spinner("Извлекаем SIFT-дескрипторы и выполняем поиск..."):
                query_vector, keypoint_count = encode_uploaded_image(
                    query_image,
                    codebook,
                    config["sift_nfeatures"]
                )

                if query_vector is None:
                    st.warning(
                        "На изображении не удалось найти SIFT-ключевые точки. "
                        "Попробуйте изображение с большим количеством деталей."
                    )
                else:
                    distances, indices = nearest_neighbors.kneighbors(
                        query_vector.reshape(1, -1),
                        n_neighbors=min(k, len(index_table))
                    )

                    st.success(f"Поиск завершён. Найдено ключевых точек: {keypoint_count}.")
                    st.subheader("Похожие изображения")
                    columns = st.columns(3)

                    for position, (distance, index) in enumerate(zip(distances[0], indices[0])):
                        row = index_table.iloc[int(index)]
                        image_path = Path(str(row["path"]))
                        with columns[position % 3]:
                            try:
                                with Image.open(image_path) as result_image:
                                    result_image = ImageOps.exif_transpose(result_image).convert("RGB")
                                st.image(result_image, use_container_width=True)
                                st.caption(
                                    f"ID: {int(row['id'])} · "
                                    f"Сходство векторов: {1.0 - float(distance):.3f}"
                                )
                            except (OSError, UnidentifiedImageError):
                                st.warning(f"Не удалось открыть файл: {image_path}")
    except Exception as error:
        st.error(f"Ошибка обработки изображения: {error}")
