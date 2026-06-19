import cv2
import numpy as np
import joblib

from services.feature_extractor import extract_features


modelo = joblib.load("modelo_svm.pkl")


def classifier_bytes(conteudo_imagem: bytes) -> bool:
    """
    Recebe bytes da imagem e retorna:
    True  -> Hotdog
    False -> Não Hotdog
    """

    nparr = np.frombuffer(conteudo_imagem, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    vetor = extract_features(img)

    predicao = modelo.predict(vetor.reshape(1, -1))

    probabilidades = modelo.predict_proba(
        vetor.reshape(1, -1)
    )[0]

    print("Não Hotdog:", probabilidades[0])
    print("Hotdog:", probabilidades[1])

    return bool(predicao[0] == 1)