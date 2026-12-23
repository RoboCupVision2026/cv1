from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from core import gaussian_kernel

plt.rcParams["font.sans-serif"] = [
    "Microsoft JhengHei", "Noto Sans CJK TC", "Noto Sans TC", "DejaVu Sans"
]
plt.rcParams["axes.unicode_minus"] = False

BASE_DIR = Path(__file__).resolve().parent
RESULT_DIR = BASE_DIR / "results"
CASES = [(5, 1.0), (9, 2.0), (15, 4.0)]


def main():
    RESULT_DIR.mkdir(exist_ok=True)
    rows = []
    for size, sigma in CASES:
        our_kernel = gaussian_kernel(size, sigma)
        g1d = cv2.getGaussianKernel(size, sigma)
        cv_kernel = g1d @ g1d.T
        error = np.max(np.abs(our_kernel - cv_kernel))
        rows.append((size, sigma, our_kernel, cv_kernel))
        print(f"{size}×{size}, σ={sigma}：最大誤差 {error:.3e}")

    fig, axes = plt.subplots(len(CASES), 2, figsize=(8, 3.5 * len(CASES)))
    for i, (size, sigma, our_kernel, cv_kernel) in enumerate(rows):
        for j, (data, name) in enumerate([
            (our_kernel, "自己算的"),
            (cv_kernel, "OpenCV"),
        ]):
            im = axes[i, j].imshow(data, cmap="viridis")
            axes[i, j].set_title(f"{name}  {size}×{size}, σ={sigma}")
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
            fig.colorbar(im, ax=axes[i, j], fraction=0.046, pad=0.04)

    fig.suptitle("高斯核對比", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    output = RESULT_DIR / "kernel_comparison.png"
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"已儲存：{output}")
    return rows


if __name__ == "__main__":
    main()
