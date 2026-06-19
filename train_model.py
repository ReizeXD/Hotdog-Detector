import os
import cv2
import joblib
import kagglehub
import numpy as np

from sklearn.svm import SVC

from services.feature_extractor import extract_features


caminho_base = kagglehub.dataset_download(
    "thedatasith/hotdog-nothotdog"
)

PASTA_TRAIN = os.path.join(
    caminho_base,
    "hotdog-nothotdog",
    "hotdog-nothotdog",
    "train"
)

PASTA_HOTDOG = os.path.join(PASTA_TRAIN, "hotdog")
PASTA_NOT_HOTDOG = os.path.join(PASTA_TRAIN, "nothotdog")


def data_upload():
    X = []
    y = []

    print("Processando hotdogs...")

    for arquivo in os.listdir(PASTA_HOTDOG):
        caminho = os.path.join(PASTA_HOTDOG, arquivo)
        img = cv2.imread(caminho)
        if img is None:
            continue
        X.append(extract_features(img))
        y.append(1)

    print("Processando nao-hotdogs...")

    for arquivo in os.listdir(PASTA_NOT_HOTDOG):
        caminho = os.path.join(PASTA_NOT_HOTDOG, arquivo)
        img = cv2.imread(caminho)
        if img is None:
            continue
        X.append(extract_features(img))
        y.append(0)

    return np.array(X), np.array(y)


if __name__ == "__main__":

    print("Carregando dataset...")
    X, y = data_upload()
    print(f"Total de imagens processadas: {len(X)}")

    print("Treinando SVM...")

    classificador = SVC(
        kernel="rbf",
        C=10,
        gamma="scale",
        probability=True
    )

    classificador.fit(X, y)

    joblib.dump(classificador, "modelo_svm.pkl")
    print("Modelo salvo em modelo_svm.pkl")