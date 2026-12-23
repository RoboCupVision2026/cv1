# 姓名：朱大为
import numpy as np
import matplotlib.pyplot as plt
import cv2


def gaussian_kernel(ksize, sigma):
    if ksize <= 0 or ksize % 2 == 0 or sigma <= 0:
        raise ValueError("核大小必须是正奇数，sigma 必须大于 0")

    ax = np.arange(ksize) - (ksize - 1) / 2.0
    xx, yy = np.meshgrid(ax, ax)

    kernel = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
    kernel /= 2.0 * np.pi * sigma**2
    kernel /= kernel.sum()
    return kernel


params = [(5, 1.0), (21, 6.0), (51, 9.0)]
fig, axes = plt.subplots(len(params), 3, figsize=(12, 11), squeeze=False)
fig.suptitle("Gaussian kernel comparison", fontsize=16)

for row, (ksize, sigma) in enumerate(params):
    mine = gaussian_kernel(ksize, sigma)

    # 在中心放一个亮点，取出模糊后中心的 ksize × ksize 区域。
    size = 2 * ksize + 1
    center = size // 2
    impulse = np.zeros((size, size))
    impulse[center, center] = 1.0
    out = cv2.GaussianBlur(impulse, (ksize, ksize), sigma)
    start = center - ksize // 2
    end = start + ksize
    cv_k = out[start:end, start:end]

    diff = np.abs(mine - cv_k)
    print(f"{ksize}×{ksize}，σ={sigma}，核元素之和={mine.sum():.12f}，最大绝对误差={diff.max():.2e}")

    vmax = max(mine.max(), cv_k.max())
    im0 = axes[row, 0].imshow(mine, cmap="viridis", vmin=0, vmax=vmax)
    axes[row, 0].set_title(f"Manual  |  {ksize}×{ksize}, σ={sigma}")
    fig.colorbar(im0, ax=axes[row, 0], fraction=0.046)

    im1 = axes[row, 1].imshow(cv_k, cmap="viridis", vmin=0, vmax=vmax)
    axes[row, 1].set_title(f"OpenCV  |  {ksize}×{ksize}, σ={sigma}")
    fig.colorbar(im1, ax=axes[row, 1], fraction=0.046)

    im2 = axes[row, 2].imshow(diff, cmap="magma", vmin=0)
    axes[row, 2].set_title(f"Absolute error  |  max {diff.max():.2e}", pad=18)
    fig.colorbar(im2, ax=axes[row, 2], fraction=0.046)

    for ax in axes[row]:
        ax.axis("off")

plt.tight_layout()
plt.savefig("task2_result.png", dpi=150, bbox_inches="tight")
plt.show()

