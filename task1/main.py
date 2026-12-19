import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from gaussian import gaussian_kernel


# 实验参数
params = [(3, 1), (7, 1), (7, 2), (15, 3)]

# 创建结果文件夹
result_dir = Path(__file__).parent / "results"
result_dir.mkdir(exist_ok=True)

# 创建画布
fig, axes = plt.subplots(4, 3, figsize=(13, 15))

for i, (size, sigma) in enumerate(params):

    # 手动生成高斯核
    kernel_manual = gaussian_kernel(size, sigma)

    # OpenCV 生成高斯核
    kernel_1d = cv2.getGaussianKernel(size, sigma)
    kernel_cv = kernel_1d @ kernel_1d.T

    # 计算绝对误差
    error = np.abs(kernel_manual - kernel_cv)
    max_error = np.max(error)

    # 输出实验数据
    print(f"Kernel: {size}x{size}, Sigma: {sigma}")
    print(f"Manual Sum: {np.sum(kernel_manual):.8f}")
    print(f"OpenCV Sum: {np.sum(kernel_cv):.8f}")
    print(f"Max Error: {max_error:.2e}")
    print("-" * 40)

    # 统一同组高斯核的颜色范围
    vmax = max(kernel_manual.max(), kernel_cv.max())

    # 手动生成的高斯核
    im1 = axes[i, 0].imshow(
        kernel_manual, cmap="viridis", vmin=0, vmax=vmax
    )
    axes[i, 0].set_title(f"Manual | {size}x{size}, sigma={sigma}")
    fig.colorbar(im1, ax=axes[i, 0], shrink=0.8)

    # OpenCV 生成的高斯核
    im2 = axes[i, 1].imshow(
        kernel_cv, cmap="viridis", vmin=0, vmax=vmax
    )
    axes[i, 1].set_title(f"OpenCV | {size}x{size}, sigma={sigma}")
    fig.colorbar(im2, ax=axes[i, 1], shrink=0.8)

    # 误差分布
    im3 = axes[i, 2].imshow(
        error, cmap="Reds", vmin=0, vmax=1e-15
    )
    axes[i, 2].set_title(f"Absolute Error | Max={max_error:.2e}")
    fig.colorbar(im3, ax=axes[i, 2], shrink=0.8)


fig.suptitle("Gaussian Kernel Comparison", fontsize=18)

plt.tight_layout()

# 保存实验结果
plt.savefig(result_dir / "kernel_comparison.png", dpi=200)

plt.show()