#高斯滤波核的手动实现
import numpy as np
import math

def gaussian_kernel(size,sigma):
    if size <= 0 or size%2 == 0:
        raise ValueError("size应该为正奇数")


    kernel = np.zeros((size,size))

    center = size // 2

    #双重循环遍历所有的点
    for i in range(size):
        for j in range(size):

            x = j - center
            y = i - center

            kernel[i,j] = (math.exp(-(x**2+y**2)/(2*sigma**2)))/(2*math.pi*sigma**2)

    kernel = kernel / np.sum(kernel)#归一化

    return kernel

if __name__ == "__main__":
    kernel = gaussian_kernel(3, 1.0)

    print("高斯滤波核：")
    print(kernel)

    print("矩阵形状：", kernel.shape)
    print("权重总和：", kernel.sum())