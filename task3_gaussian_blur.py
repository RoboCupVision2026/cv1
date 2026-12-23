from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from core import filter2d, gaussian_kernel

plt.rcParams["font.sans-serif"] = [
    "Microsoft JhengHei", "Noto Sans CJK TC", "Noto Sans TC", "DejaVu Sans"
]
plt.rcParams["axes.unicode_minus"] = False

BASE_DIR = Path(__file__).resolve().parent
RESULT_DIR = BASE_DIR / "results"
CASES = [(3, 0.6), (7, 1.5), (11, 3.0), (21, 5.0), (31, 9.0)]


def main():
    RESULT_DIR.mkdir(exist_ok=True)
    image = np.asarray(Image.open(BASE_DIR / "test_image.png").convert("RGB"))

    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    axes = axes.flatten()
    axes[0].imshow(image)
    axes[0].set_title("原圖")

    for ax, (size, sigma) in zip(axes[1:], CASES):
        kernel = gaussian_kernel(size, sigma)
        blurred = filter2d(image, kernel, padding_mode="reflect")
        blurred = np.clip(blurred, 0, 255).astype(np.uint8)
        ax.imshow(blurred)
        ax.set_title(f"{size}×{size}, σ={sigma}")
        print(f"完成：{size}×{size}, σ={sigma}")

    for ax in axes:
        ax.axis("off")
    fig.suptitle("不同大小和 σ 的高斯模糊", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    output = RESULT_DIR / "blur_comparison.png"
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"已儲存：{output}")


if __name__ == "__main__":
    main()
