import numpy as np
import math


def gaussian_kernel(size, sigma):

    if size <= 0 or size % 2 == 0:
        raise ValueError("Kernel size must be a positive odd number")

    if sigma <= 0:
        raise ValueError("Sigma must be positive")

    # 创建二维数组
    kernel = np.zeros((size, size), dtype=np.float64)

    # 确定中心位置
    center = size // 2

    # 遍历矩阵，计算每个位置的高斯权重
    for i in range(size):
        for j in range(size):

            x = j - center
            y = i - center

            kernel[i, j] = (
                1 / (2 * math.pi * sigma ** 2)
                * math.exp(-(x ** 2 + y ** 2) / (2 * sigma ** 2))
            )

    # 归一化
    kernel = kernel / np.sum(kernel)

    return kernel