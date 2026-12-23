"""任务 2~4 用到的手写函数。

这里只使用 numpy，不调用 OpenCV。OpenCV 只在 task2 中用来生成参考高斯核。
"""

import numpy as np


def gaussian_kernel(size, sigma):
    """根据二维高斯函数生成 size x size 的归一化高斯核。"""
    if size <= 0 or size % 2 == 0:
        raise ValueError("size 必须是正奇数")
    if sigma <= 0:
        raise ValueError("sigma 必须大于 0")

    radius = size // 2
    x = np.arange(-radius, radius + 1)
    xx, yy = np.meshgrid(x, x)
    kernel = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
    kernel = kernel / kernel.sum()
    return kernel


def pad_image(image, pad, mode="zero"):
    """手动给图像加 pad 圈边界，支持 zero 和 reflect 两种方式。"""
    if mode not in ("zero", "reflect"):
        raise ValueError("mode 只能是 zero 或 reflect")

    image = np.asarray(image)
    if image.ndim == 2:
        image = image[:, :, None]
        gray = True
    else:
        gray = False

    h, w, c = image.shape
    if mode == "zero":
        padded = np.zeros((h + 2 * pad, w + 2 * pad, c), dtype=image.dtype)
        padded[pad:pad + h, pad:pad + w] = image
    else:
        # reflect：边界不重复。例如 [a, b, c] 往左补 2 个是 [c, b, a, b, c]
        ys = np.arange(-pad, h + pad)
        xs = np.arange(-pad, w + pad)
        ys = np.where(ys < 0, -ys, ys)
        ys = np.where(ys >= h, 2 * h - 2 - ys, ys)
        xs = np.where(xs < 0, -xs, xs)
        xs = np.where(xs >= w, 2 * w - 2 - xs, xs)
        padded = image[ys][:, xs, :]

    return padded[:, :, 0] if gray else padded


def filter2d(image, kernel, padding_mode="reflect"):
    """手动做二维滤波：先 padding，再用核逐点加权求和。"""
    if kernel.ndim != 2 or kernel.shape[0] != kernel.shape[1]:
        raise ValueError("这里只实现方形滤波核")
    if kernel.shape[0] % 2 == 0:
        raise ValueError("滤波核大小必须是奇数")

    image = np.asarray(image, dtype=np.float32)
    if image.ndim == 2:
        image = image[:, :, None]
        gray = True
    else:
        gray = False

    h, w, c = image.shape
    pad = kernel.shape[0] // 2
    padded = pad_image(image, pad, padding_mode)
    output = np.zeros((h, w, c), dtype=np.float32)

    # 等价于卷积/相关。高斯核和均值核都是对称的，所以这里结果一样。
    for ky in range(kernel.shape[0]):
        for kx in range(kernel.shape[1]):
            weight = kernel[ky, kx]
            if weight == 0:
                continue
            output += weight * padded[ky:ky + h, kx:kx + w, :]

    return output[:, :, 0] if gray else output
