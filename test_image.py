import os

import numpy as np
import cv2

ASSETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
TEST_PATH = os.path.join(ASSETS_DIR, "test.png")


def make_test_image() -> np.ndarray:
    size = 512
    img = np.zeros((size, size, 3), dtype=np.uint8)

    gx = np.linspace(60, 220, size)
    gy = np.linspace(40, 200, size)
    img[..., 0] = np.tile(gy[:, None], (1, size)).astype(np.uint8)
    img[..., 2] = np.tile(gx[None, :], (size, 1)).astype(np.uint8)
    img[..., 1] = 150

    cell = 20
    for i in range(0, 160, cell):
        for j in range(0, 160, cell):
            if (i // cell + j // cell) % 2 == 0:
                img[i : i + cell, j : j + cell] = (255, 255, 255)
            else:
                img[i : i + cell, j : j + cell] = (30, 30, 30)

    cv2.circle(img, (380, 140), 80, (255, 255, 255), -1)
    cv2.circle(img, (380, 140), 40, (0, 0, 255), -1)

    cv2.fillPoly(img, [np.array([[120, 470], [250, 300], [380, 470]], np.int32)], (0, 200, 0))
    cv2.rectangle(img, (300, 330), (470, 450), (0, 255, 255), 8)

    cv2.putText(img, "RoboCup Vision", (30, 240), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 0), 2)
    cv2.putText(img, "CV HW1", (30, 280), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)

    rng = np.random.default_rng(42)
    patch = img[440:512, 440:512]
    noise = rng.integers(0, 2, patch.shape[:2]).astype(bool)
    patch[noise] = 0
    patch[~noise] = 255
    img[440:512, 440:512] = patch

    return img


def load_image(filename: str) -> np.ndarray:
    img = cv2.imread(os.path.join(ASSETS_DIR, filename), cv2.IMREAD_COLOR)
    if img is None:
        img = cv2.imread(TEST_PATH, cv2.IMREAD_COLOR)
    if img is None:
        img = make_test_image()
        os.makedirs(ASSETS_DIR, exist_ok=True)
        cv2.imwrite(TEST_PATH, img)
    return img


def load_test_image() -> np.ndarray:
    return load_image("test.png")
