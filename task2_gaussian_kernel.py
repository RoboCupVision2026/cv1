"""任务 2：手动生成二维高斯核，和 OpenCV 的结果对比。"""

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from core import gaussian_kernel

BASE_DIR = Path(__file__).resolve().parent
RESULT_DIR = BASE_DIR / "results"
CASES = [(5, 1.0), (9, 2.0), (15, 4.0)]


def main():
    RESULT_DIR.mkdir(exist_ok=True)
    rows = []
    for size, sigma in CASES:
        manual = gaussian_kernel(size, sigma)
        g1d = cv2.getGaussianKernel(size, sigma)
        opencv = g1d @ g1d.T
        max_error = np.max(np.abs(manual - opencv))
        rows.append((size, sigma, manual, opencv, max_error))
        print(f"{size}x{size}, sigma={sigma}: max |manual - opencv| = {max_error:.3e}")

    fig, axes = plt.subplots(len(CASES), 3, figsize=(11.5, 3.5 * len(CASES)))
    for i, (size, sigma, manual, opencv, max_error) in enumerate(rows):
        vmax = manual.max()
        for j, (data, title) in enumerate([
            (manual, "Manual"),
            (opencv, "OpenCV getGaussianKernel"),
        ]):
            image = axes[i, j].imshow(data, cmap="viridis", vmin=0, vmax=vmax)
            axes[i, j].set_title(f"{title}\n{size}x{size}, sigma={sigma}")
            fig.colorbar(image, ax=axes[i, j], fraction=0.046, pad=0.04)
        diff = np.abs(manual - opencv)
        image = axes[i, 2].imshow(diff, cmap="magma", vmin=0)
        axes[i, 2].set_title(f"Absolute difference\nmax = {max_error:.2e}")
        fig.colorbar(image, ax=axes[i, 2], fraction=0.046, pad=0.04)
        for j in range(3):
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])

    fig.suptitle("Gaussian kernels: manual implementation vs OpenCV", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    output = RESULT_DIR / "kernel_comparison.png"
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存: {output}")
    return rows


if __name__ == "__main__":
    main()
