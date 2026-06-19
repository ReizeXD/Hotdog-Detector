import cv2
import numpy as np
from skimage.feature import hog


def extract_features(img):
    """
    Recebe uma imagem OpenCV e retorna o vetor de características.
    """

    # Redimensiona para formato paisagem (hotdogs são horizontais)
    img_redimensionada = cv2.resize(img, (128, 64))

    # Histograma HSV (canal Hue é mais discriminativo para comida)
    hsv = cv2.cvtColor(img_redimensionada, cv2.COLOR_BGR2HSV)
    hist_h = cv2.calcHist([hsv], [0], None, [32], [0, 180])
    hist_s = cv2.calcHist([hsv], [1], None, [32], [0, 256])
    hist_h = cv2.normalize(hist_h, hist_h).flatten()
    hist_s = cv2.normalize(hist_s, hist_s).flatten()
    hist_cores = np.hstack([hist_h, hist_s])

    # HOG sem equalização e com blur leve
    cinza = cv2.cvtColor(img_redimensionada, cv2.COLOR_BGR2GRAY)
    suavizada = cv2.GaussianBlur(cinza, (3, 3), 0)

    vetor_hog = hog(
        suavizada,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm='L2-Hys'
    )

    return np.hstack([vetor_hog, hist_cores])