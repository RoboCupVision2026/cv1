"""任务 4：手动实现 zero padding 和 reflect padding（没有调用 OpenCV）。"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from core import filter2d, pad_image

BASE_DIR = Path(__file__).resolve().parent
RESULT_DIR = BASE_DIR / "results"
PAD = 24


def main():
    RESULT_DIR.mkdir(exist_ok=True)
    image = np.asarray(Image.open(BASE_DIR / "test_image.png").convert("RGB"))

    zero_padded = pad_image(image, PAD, "zero")
    reflect_padded = pad_image(image, PAD, "reflect")

    # 用同一个 25x25 均值核滤波，看看两种 padding 对边缘的影响
    box_kernel = np.ones((25, 25), dtype=np.float32) / (25 * 25)
    zero_filtered = filter2d(image, box_kernel, padding_mode="zero")
    reflect_filtered = filter2d(image, box_kernel, padding_mode="reflect")
    diff = np.abs(zero_filtered - reflect_filtered)

    fig, axes = plt.subplots(2, 3, figsize=(14, 8.5), layout="constrained")
    axes[0, 0].imshow(image)
    axes[0, 0].set_title("Original")
    axes[0, 1].imshow(zero_padded)
    axes[0, 1].set_title(f"Zero padding ({PAD} px)")
    axes[0, 2].imshow(reflect_padded)
    axes[0, 2].set_title(f"Reflect padding ({PAD} px)")

    axes[1, 0].imshow(np.clip(zero_filtered, 0, 255).astype(np.uint8))
    axes[1, 0].set_title("Zero pad + 25x25 mean filter")
    axes[1, 1].imshow(np.clip(reflect_filtered, 0, 255).astype(np.uint8))
    axes[1, 1].set_title("Reflect pad + 25x25 mean filter")
    im = axes[1, 2].imshow(diff.mean(axis=2), cmap="magma")
    axes[1, 2].set_title("|zero - reflect|")
    fig.colorbar(im, ax=axes[1, 2], fraction=0.046, pad=0.04)

    for ax in axes.flatten():
        ax.axis("off")
    fig.suptitle("Two padding methods implemented by hand", fontsize=14)
    output = RESULT_DIR / "padding_comparison.png"
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存: {output}")


if __name__ == "__main__":
    main()
