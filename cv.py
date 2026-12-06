import cv2
import numpy as np
import matplotlib.pyplot as plt
from numpy.lib.stride_tricks import sliding_window_view  # 提速神器


# ==========================================
# 第2题：手动实现二维高斯核
# ==========================================
def create_gaussian_kernel(size, sigma):
    if size % 2 == 0:
        size += 1
    ax = np.arange(-size // 2 + 1., size // 2 + 1.)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx ** 2 + yy ** 2) / (2. * sigma ** 2))
    kernel = kernel / np.sum(kernel)
    return kernel


# ==========================================
# 第4题：手动实现两种边界 Padding
# ==========================================
def my_padding(img, pad_size, mode='zero'):
    h, w = img.shape
    padded_img = np.zeros((h + 2 * pad_size, w + 2 * pad_size), dtype=img.dtype)
    if mode == 'zero':
        padded_img[pad_size:pad_size + h, pad_size:pad_size + w] = img
    elif mode == 'replicate':
        padded_img[pad_size:pad_size + h, pad_size:pad_size + w] = img
        padded_img[0:pad_size, pad_size:pad_size + w] = img[0:1, :]
        padded_img[pad_size + h:, pad_size:pad_size + w] = img[-1:, :]
        padded_img[pad_size:pad_size + h, 0:pad_size] = img[:, 0:1]
        padded_img[pad_size:pad_size + h, pad_size + w:] = img[:, -1:]
        padded_img[0:pad_size, 0:pad_size] = img[0, 0]
        padded_img[0:pad_size, pad_size + w:] = img[0, -1]
        padded_img[pad_size + h:, 0:pad_size] = img[-1, 0]
        padded_img[pad_size + h:, pad_size + w:] = img[-1, -1]
    return padded_img


# ==========================================
# 第3题：手动实现滤波（极速优化版）
# ==========================================
def my_filter2D(img, kernel):
    k_h, k_w = kernel.shape
    pad_h = k_h // 2
    pad_w = k_w // 2

    # 填充边缘
    padded_img = my_padding(img, pad_h, mode='zero')

    # 使用 numpy 的高效滑动窗口 (绝不使用 cv2)
    # 提取出每一个窗口，尺寸为 (h, w, k_h, k_w)
    windows = sliding_window_view(padded_img, (k_h, k_w))

    # 矩阵对应相乘，并在最后两个维度（即核的宽高）求和
    output = np.sum(windows * kernel, axis=(-2, -1))

    return output.clip(0, 255).astype(np.uint8)


# ==========================================
# 主程序运行（可视化）
# ==========================================
if __name__ == "__main__":
    # 确保你文件夹下有这张图！
    img = cv2.imread('test1.png', cv2.IMREAD_GRAYSCALE)

    if img is None:
        print("严重错误：找不到图片！请检查图片名字是不是叫 test.png，并且和代码在同一个文件夹！")
    else:
        # 为了防止图片太大导致显示窗口卡顿，如果你原图很大，可以缩小一点
        # img = cv2.resize(img, (400, 400))

        '''# 第2题可视化：对比手动和OpenCV的核
        plt.figure(figsize=(12, 4))
        params = [(3, 1.0), (5, 1.5), (7, 2.0)]
        for i, (size, sigma) in enumerate(params):
            my_kernel = create_gaussian_kernel(size, sigma)
            ax = plt.subplot(1, 3, i+1, projection='3d')
            X, Y = np.meshgrid(np.arange(size), np.arange(size))
            ax.plot_surface(X, Y, my_kernel, cmap='viridis')
            ax.set_title(f'Kernel Size={size}, Sigma={sigma}')
        plt.suptitle("Task 2: Manual Gaussian Kernel 3D View")
        plt.show()'''

        # ================ 第2题可视化：手写核 vs OpenCV核 ================
        print("=== 第2题：手写高斯核 vs OpenCV高斯核 对比 ===")
        plt.figure(figsize=(15, 5))
        params = [(3, 1.0), (5, 1.5), (7, 2.0)]

        for i, (size, sigma) in enumerate(params):
            # 1. 手动计算生成
            my_kernel = create_gaussian_kernel(size, sigma)

            # 2. 调用 OpenCV 生成 (OpenCV返回的是1D列向量，需要用外积转成2D)
            cv_kernel_1d = cv2.getGaussianKernel(size, sigma)
            cv_kernel_2d = np.outer(cv_kernel_1d, cv_kernel_1d)

            # 3. 在终端打印最大误差（证明两者算出来的结果一模一样）
            max_diff = np.max(np.abs(my_kernel - cv_kernel_2d))
            print(f"Size: {size}, Sigma: {sigma} | 最大误差: {max_diff:.6e}")

            # 4. 可视化：把手算的图画成曲面，把 OpenCV 算的图画成红点
            ax = plt.subplot(1, 3, i + 1, projection='3d')
            X, Y = np.meshgrid(np.arange(size), np.arange(size))

            # 手写核（曲面）
            ax.plot_surface(X, Y, my_kernel, cmap='viridis', alpha=0.7)
            # OpenCV核（红点）
            ax.scatter(X, Y, cv_kernel_2d, color='red', s=20, label='OpenCV')

            ax.set_title(f'Size={size}, Sigma={sigma}')
            if i == 0:  # 只给第一张图加图例
                ax.legend()

        plt.suptitle("Task 2: Manual vs OpenCV Gaussian Kernel (Red dots = OpenCV)")
        plt.show()

        # 第3题可视化：不同参数的滤波
        test_params = [(3, 0.5), (7, 2.0), (15, 5.0)]
        plt.figure(figsize=(16, 10))
        plt.subplot(2, 2, 1), plt.imshow(img, cmap='gray'), plt.title('Original Image')
        for i, (size, sigma) in enumerate(test_params):
            kernel = create_gaussian_kernel(size, sigma)
            blurred = my_filter2D(img, kernel)  # 现在瞬间就能算完
            plt.subplot(2, 2, i + 2), plt.imshow(blurred, cmap='gray')
            plt.title(f'Filtered: Size={size}, Sigma={sigma}')
        plt.suptitle("Task 3: Manual Gaussian Filter Results")
        plt.show()

        # 第4题可视化：边界填充
        plt.figure(figsize=(12, 4))
        padded_zero = my_padding(img, 20, mode='zero')
        padded_rep = my_padding(img, 20, mode='replicate')
        plt.subplot(1, 3, 1), plt.imshow(img, cmap='gray'), plt.title('Original')
        plt.subplot(1, 3, 2), plt.imshow(padded_zero, cmap='gray'), plt.title('Zero Padding')
        plt.subplot(1, 3, 3), plt.imshow(padded_rep, cmap='gray'), plt.title('Replicate Padding')
        plt.suptitle("Task 4: Manual Boundary Padding")
        plt.show()