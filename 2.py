import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from numpy.lib.stride_tricks import sliding_window_view


# 手动实现二维高斯核
def my_gaussian_kernel_2d(size, sigma):
    assert size % 2 == 1
    k = size // 2
    x = np.arange(-k, k + 1, dtype=np.float64)
    xx, yy = np.meshgrid(x, x)
    kernel = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2)) / (2.0 * np.pi * sigma ** 2)
    kernel /= kernel.sum()
    return kernel


# 手动实现二维滤波（卷积）操作
# 高斯核对称，卷积与相关等价；边界用边缘复制填充，输出与输入同尺寸
def my_conv2d(img, kernel):
    ksize = kernel.shape[0]
    k = ksize // 2
    padded = np.pad(img, k, mode="edge")                  
    windows = sliding_window_view(padded, (ksize, ksize))  
    return np.einsum("ijkl,kl->ij", windows, kernel)       


# BGR 转灰度
def rgb2gray(img):
    b, g, r = img[..., 0], img[..., 1], img[..., 2]
    return 0.114 * b + 0.587 * g + 0.299 * r


if __name__ == "__main__":
    os.makedirs("figures2", exist_ok=True)

    # 读取图片
    img = cv2.imread("btsox2ivzc3.jpg")
    gray = rgb2gray(img)
    print("image shape:", gray.shape)

    # 正确性自检：
    rng = np.random.default_rng(0)
    small = rng.random((20, 20)) * 255
    ker = my_gaussian_kernel_2d(5, 1.5)
    fast = my_conv2d(small, ker)
    pad = np.pad(small, 2, mode="edge")
    slow = np.zeros_like(small)
    for i in range(20):
        for j in range(20):
            slow[i, j] = (pad[i:i + 5, j:j + 5] * ker).sum()
    print(f"self-check: max diff vs naive loop = {np.abs(fast - slow).max():.2e}")

    # 不同大小、不同 σ 的高斯核
    param_sets = [(3, 0.8), (5, 1.5), (11, 3.0), (21, 5.0)]

    results = []
    for size, sigma in param_sets:
        kernel = my_gaussian_kernel_2d(size, sigma)
        blurred = my_conv2d(gray, kernel)
        results.append((size, sigma, blurred))
        print(f"size={size:2d}, sigma={sigma:<4} blurred done, "
              f"mean={blurred.mean():.2f}")

    # 可视化：原图 + 不同参数下的模糊结果对比
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.ravel()
    axes[0].imshow(gray, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("Original")
    for ax, (size, sigma, blurred) in zip(axes[1:], results):
        ax.imshow(blurred, cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"Gaussian blur: size={size}, sigma={sigma}")
    axes[-1].axis("off")
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    plt.tight_layout()
    plt.savefig("figures2/gaussian_blur_compare.png", dpi=150)

    # 每张模糊结果单独保存一份
    for size, sigma, blurred in results:
        plt.imsave(f"figures2/blurred_size{size}_sigma{sigma}.png",
                   blurred, cmap="gray", vmin=0, vmax=255)

    plt.show()
