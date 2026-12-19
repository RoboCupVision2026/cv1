import numpy as np


def zero_padding(image, pad):

    h, w = image.shape[:2]

    # 创建扩大后的全零数组
    new_shape = (h + 2 * pad, w + 2 * pad) + image.shape[2:]

    result = np.zeros(new_shape, dtype=image.dtype)

    # 将原图复制到中心区域
    result[pad:pad + h, pad:pad + w] = image

    return result


def replicate_padding(image, pad):
    """手动实现边缘复制填充"""

    h, w = image.shape[:2]

    new_shape = (h + 2 * pad, w + 2 * pad) + image.shape[2:]

    result = np.zeros(new_shape, dtype=image.dtype)

    # 遍历新图像的每一个像素
    for i in range(h + 2 * pad):
        for j in range(w + 2 * pad):

            # 映射回原图坐标，并限制在合法范围内
            x = min(max(i - pad, 0), h - 1)
            y = min(max(j - pad, 0), w - 1)

            result[i, j] = image[x, y]

    return result