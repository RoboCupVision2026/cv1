#与opencv库进行对比
import cv2
import numpy as np
from gaussian_k import gaussian_kernel

def compare_kernel(size,sigma):

    #use my gaussian
    my_gaussian = gaussian_kernel(size,sigma)

    #use opencv
    op_gaussian_1 = cv2.getGaussianKernel(size,sigma)
    op_gaussian = op_gaussian_1 @ op_gaussian_1.T

    #calculate the delta
    different = np.abs(my_gaussian - op_gaussian)

    print(f"\nsize = {size},sigma = {sigma}")
    print(f"手动实现的结果:{my_gaussian}")
    print(f"opencv的结果:{op_gaussian}")
    print(f"平均误差:{np.mean(different)}")

if __name__ == "__main__":

    params = [
        (3, 0.5),
        (5, 1.0),
        (7, 2.0)
    ]

    for size, sigma in params:
        compare_kernel(size, sigma)