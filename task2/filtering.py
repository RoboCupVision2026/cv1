import numpy as np
from task3.padding import replicate_padding


def gaussian_filter(image, kernel):
    """手动实现高斯滤波"""

    h, w = image.shape[:2]

    # 获取高斯核大小
    size = kernel.shape[0]

    # 计算边界填充宽度
    pad = size // 2

    # 调用 Task 3 的边缘复制填充
    padded = replicate_padding(image, pad)

    # 创建浮点型结果数组
    result = np.zeros(image.shape, dtype=np.float64)

    # 遍历高斯核中的每个权重
    for i in range(size):
        for j in range(size):

            # 提取对应偏移位置的图像区域
            region = padded[i:i + h, j:j + w]

            # 加权累加
            result += region * kernel[i, j]

    # 转换回图像数据类型
    result = np.clip(np.round(result), 0, 255)

    return result.astype(np.uint8)
