import os
import cv2
import joblib
import kagglehub

from sklearn.metrics import accuracy_score, confusion_matrix

from services.feature_extractor import extract_features


modelo = joblib.load("modelo_svm.pkl")

caminho_base = kagglehub.dataset_download(
    "thedatasith/hotdog-nothotdog"
)

PASTA_TEST = os.path.join(
    caminho_base,
    "hotdog-nothotdog",
    "hotdog-nothotdog",
    "test"
)

PASTA_HOTDOG = os.path.join(PASTA_TEST, "hotdog")
PASTA_NOT_HOTDOG = os.path.join(PASTA_TEST, "nothotdog")

X = []
y_real = []

print("Processando hotdogs de teste...")

for arquivo in os.listdir(PASTA_HOTDOG):
    caminho = os.path.join(PASTA_HOTDOG, arquivo)
    img = cv2.imread(caminho)
    if img is None:
        continue
    X.append(extract_features(img))
    y_real.append(1)

print("Processando não-hotdogs de teste...")

for arquivo in os.listdir(PASTA_NOT_HOTDOG):
    caminho = os.path.join(PASTA_NOT_HOTDOG, arquivo)
    img = cv2.imread(caminho)
    if img is None:
        continue
    X.append(extract_features(img))
    y_real.append(0)

y_pred = modelo.predict(X)

print()
print("Acurácia:")
print(accuracy_score(y_real, y_pred))

print()
print("Matriz de confusão:")
print(confusion_matrix(y_real, y_pred))