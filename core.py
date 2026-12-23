import numpy as np


# 二維高斯核，最後做歸一化
def gaussian_kernel(size, sigma):
    if size <= 0 or size % 2 == 0:
        raise ValueError("size 必須是正奇數")
    if sigma <= 0:
        raise ValueError("sigma 必須大於 0")

    r = size // 2
    x = np.arange(-r, r + 1)
    xx, yy = np.meshgrid(x, x)
    kernel = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
    return kernel / kernel.sum()


def pad_image(image, pad, mode="zero"):
    if mode not in ("zero", "reflect"):
        raise ValueError("mode 只能是 zero 或 reflect")

    h, w, c = image.shape
    if mode == "zero":
        padded = np.zeros((h + 2 * pad, w + 2 * pad, c), dtype=image.dtype)
        padded[pad:pad + h, pad:pad + w] = image
    else:
        # reflect：邊界不重複，直接對應到鏡射後的位置
        ys = np.arange(-pad, h + pad)
        xs = np.arange(-pad, w + pad)
        ys = np.where(ys < 0, -ys, ys)
        ys = np.where(ys >= h, 2 * h - 2 - ys, ys)
        xs = np.where(xs < 0, -xs, xs)
        xs = np.where(xs >= w, 2 * w - 2 - xs, xs)
        padded = image[ys][:, xs, :]

    return padded


def filter2d(image, kernel, padding_mode="reflect"):
    if kernel.ndim != 2 or kernel.shape[0] != kernel.shape[1]:
        raise ValueError("只支援方形濾波核")
    if kernel.shape[0] % 2 == 0:
        raise ValueError("濾波核大小必須是奇數")

    image = np.asarray(image, dtype=np.float32)
    h, w, c = image.shape
    pad = kernel.shape[0] // 2
    padded = pad_image(image, pad, padding_mode)
    output = np.zeros((h, w, c), dtype=np.float32)

    # 逐點乘上權重再加總
    for ky in range(kernel.shape[0]):
        for kx in range(kernel.shape[1]):
            weight = kernel[ky, kx]
            if weight == 0:
                continue
            output += weight * padded[ky:ky + h, kx:kx + w, :]

    return output
