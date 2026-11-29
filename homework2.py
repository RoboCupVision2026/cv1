import numpy as np
import matplotlib.pyplot as plt
import cv2

def gaussian_kernel_2d(kernel_size, sigma):
    k = kernel_size // 2
    x = np.arange(-k, k + 1, 1)
    y = np.arange(-k, k + 1, 1)
    x_grid, y_grid = np.meshgrid(x, y)
    kernel = np.exp(-(x_grid**2 + y_grid**2) / (2 * sigma**2))
    kernel /= np.sum(kernel)
    return kernel

def cv_gaussian_kernel(kernel_size, sigma):
    g = cv2.getGaussianKernel(kernel_size, sigma)
    return g @ g.T

if __name__ == '__main__':

    configs = [(3, 0.5), (5, 1.0), (7, 2.0), (9, 3.0)]

    fig, axes = plt.subplots(len(configs), 3, figsize=(12, 4*len(configs)))

    for row, (k, s) in enumerate(configs):
        my_k = gaussian_kernel_2d(k, s)
        cv_k = cv_gaussian_kernel(k, s)
        diff = np.abs(my_k - cv_k)

        axes[row, 0].imshow(my_k, cmap='gray')
        axes[row, 0].set_title(f'Manual k={k}, σ={s}')

        axes[row, 1].imshow(cv_k, cmap='gray')
        axes[row, 1].set_title('OpenCV kernel')

        axes[row, 2].imshow(diff, cmap='hot')
        axes[row, 2].set_title('Difference')

        print(f"k={k}, sigma={s}, max_diff={diff.max():.2e}")

    plt.tight_layout()
    plt.savefig('task2_kernel_compare.png', dpi=150)
    plt.show()