# 姓名：朱大为
import numpy as np
import matplotlib.pyplot as plt
import cv2


def gaussian_kernel(ksize, sigma):
    if ksize <= 0 or ksize % 2 == 0 or sigma <= 0:
        raise ValueError("核大小必须是正奇数，sigma 必须大于 0")

    ax = np.arange(ksize) - (ksize - 1) / 2.0
    xx, yy = np.meshgrid(ax, ax)

    kernel = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
    kernel /= 2.0 * np.pi * sigma**2
    kernel /= kernel.sum()
    return kernel


def my_filter2d(img, kernel):
    h, w = img.shape
    k = kernel.shape[0]
    pad = (k - 1) // 2

    padded = np.zeros((h + 2 * pad, w + 2 * pad))
    padded[pad:pad + h, pad:pad + w] = img

    out = np.zeros((h, w))
    for i in range(h):
        for j in range(w):
            region = padded[i:i + k, j:j + k]
            out[i, j] = np.sum(region * kernel)

    return np.clip(np.round(out), 0, 255).astype(np.uint8)


img = cv2.imread("row_picture.jpg", cv2.IMREAD_GRAYSCALE)
if img is None:
    raise FileNotFoundError("无法读取 row_picture.jpg，请检查工作目录和图片文件。")

params = [(5, 1.0), (21, 6.0), (51, 9.0)]
fig, axes = plt.subplots(2, 2, figsize=(16, 10))
axes[0, 0].imshow(img, cmap="gray", vmin=0, vmax=255)
axes[0, 0].set_title("Original Image")
axes[0, 0].axis("off")

for index, (ksize, sigma) in enumerate(params, start=1):
    print(f"正在滤波：{ksize}×{ksize}，σ={sigma}")
    kernel = gaussian_kernel(ksize, sigma)
    blur = my_filter2d(img, kernel)

    ax = axes.flat[index]
    ax.imshow(blur, cmap="gray", vmin=0, vmax=255)
    ax.set_title(f"Gaussian Blur ({ksize}×{ksize}, σ={sigma})")
    ax.axis("off")

plt.tight_layout()
plt.savefig("task3_blur_compare.png", dpi=150)
plt.show()
