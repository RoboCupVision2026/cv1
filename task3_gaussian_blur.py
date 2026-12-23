"""任务 3：用手写的高斯核和高斯滤波做图像模糊（没有调用 OpenCV）。"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from core import filter2d, gaussian_kernel

BASE_DIR = Path(__file__).resolve().parent
RESULT_DIR = BASE_DIR / "results"
CASES = [(3, 0.6), (7, 1.5), (11, 3.0), (21, 5.0), (31, 9.0)]


def main():
    RESULT_DIR.mkdir(exist_ok=True)
    image = np.asarray(Image.open(BASE_DIR / "test_image.png").convert("RGB"))

    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    axes = axes.flatten()
    axes[0].imshow(image)
    axes[0].set_title("Original")

    for ax, (size, sigma) in zip(axes[1:], CASES):
        kernel = gaussian_kernel(size, sigma)
        blurred = filter2d(image, kernel, padding_mode="reflect")
        blurred = np.clip(blurred, 0, 255).astype(np.uint8)
        ax.imshow(blurred)
        ax.set_title(f"{size}x{size}, sigma={sigma}")
        print(f"完成: {size}x{size}, sigma={sigma}")

    for ax in axes:
        ax.axis("off")
    fig.suptitle("Manual Gaussian blur with different kernel sizes and sigmas", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    output = RESULT_DIR / "blur_comparison.png"
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存: {output}")


if __name__ == "__main__":
    main()
