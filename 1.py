import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

#手动实现二维高斯核
def my_gaussian_kernel_2d(size, sigma):
    assert size % 2 == 1, "Size must be odd."
    k = size // 2
    x = np.arange(-k, k + 1, dtype=np.float64)
    xx, yy = np.meshgrid(x, x)
    # 二维高斯函数公式
    kernel = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2)) / (2.0 * np.pi * sigma ** 2)
    kernel /= kernel.sum()
    return kernel

# OpenCV 生成二维高斯核
def cv_gaussian_kernel_2d(size, sigma):
    k1d = cv2.getGaussianKernel(size, sigma)
    return np.outer(k1d, k1d)


if __name__ == "__main__":
    # 创建保存图片的文件夹（已存在则跳过）
    os.makedirs("figures", exist_ok=True)

    param_sets = [
        (5, 0.8),
        (9, 1.5),
        (15, 3.0),
        (21, 4.5),
    ]

    np.set_printoptions(precision=4, suppress=True)

    for size, sigma in param_sets:
        my_kernel = my_gaussian_kernel_2d(size, sigma)  
        cv_kernel = cv_gaussian_kernel_2d(size, sigma)  

        diff = np.abs(my_kernel - cv_kernel)

        print("=" * 60)
        print(f"size = {size}, sigma = {sigma}")
        print("my kernel:")
        print(my_kernel)
        print(f"sum(my) = {my_kernel.sum():.6f}, sum(cv) = {cv_kernel.sum():.6f}")
        print(f"max|my - cv|         = {diff.max():.3e}")
        print()

        x = np.arange(size)
        X, Y = np.meshgrid(x, x)

        # 可视化：手动核 3D 图 / OpenCV 核 3D 图 / 两者差值热力图
        fig = plt.figure(figsize=(15, 4.5))

        ax1 = fig.add_subplot(1, 3, 1, projection="3d")
        ax1.plot_surface(X, Y, my_kernel, cmap="viridis")
        ax1.set_title(f"My 2D kernel (size={size}, sigma={sigma})")

        ax2 = fig.add_subplot(1, 3, 2, projection="3d")
        ax2.plot_surface(X, Y, cv_kernel, cmap="viridis")
        ax2.set_title("OpenCV 2D kernel")

        ax3 = fig.add_subplot(1, 3, 3)
        im = ax3.imshow(diff, cmap="hot")
        ax3.set_title("|My - OpenCV|")
        ax3.set_xticks(range(size))
        ax3.set_yticks(range(size))
        fig.colorbar(im, ax=ax3, fraction=0.046)

        plt.tight_layout()
        # 保存图片到当前目录（文件名包含核大小和方差，可自行修改）
        plt.savefig(f"figures/gaussian_kernel_size{size}_sigma{sigma}.png", dpi=150)
        plt.show()

    # 附加对比：把两个核分别作用到同一张测试图上，滤波结果应一致
    test_img = np.random.rand(128, 128).astype(np.float32)
    out_my = cv2.filter2D(test_img, -1, my_gaussian_kernel_2d(9, 1.5))
    out_cv = cv2.GaussianBlur(test_img, (9, 9), 1.5)
    print("=" * 60)
    print("filter result max|my - cv| =", np.abs(out_my - out_cv).max())
