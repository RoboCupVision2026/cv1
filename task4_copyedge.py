# 姓名：朱大为
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path

PAD = 50


def check_pad(pad):
    if type(pad) != int or pad < 0:
        raise ValueError("填充宽度必须是非负整数")


def copy_edge_padding(img, pad):
    check_pad(pad)
    h, w = img.shape
    out = np.zeros((h + 2 * pad, w + 2 * pad), dtype=img.dtype)
    out[pad:pad + h, pad:pad + w] = img

    out[:pad, pad:pad + w] = img[0, :]
    out[pad + h:, pad:pad + w] = img[-1, :]
    out[pad:pad + h, :pad] = img[:, 0:1]
    out[pad:pad + h, pad + w:] = img[:, -1:]

    out[:pad, :pad] = img[0, 0]
    out[:pad, pad + w:] = img[0, -1]
    out[pad + h:, :pad] = img[-1, 0]
    out[pad + h:, pad + w:] = img[-1, -1]
    return out


def mirror_padding(img, pad):
    check_pad(pad)
    h, w = img.shape
    out = np.zeros((h + 2 * pad, w + 2 * pad), dtype=img.dtype)
    out[pad:pad + h, pad:pad + w] = img

    # 镜像包含边缘像素，先填上下，再整列翻折填出左右和四角。
    for i in range(pad):
        out[pad - 1 - i, :] = out[pad + i, :]
        out[pad + h + i, :] = out[pad + h - 1 - i, :]

    for j in range(pad):
        out[:, pad - 1 - j] = out[:, pad + j]
        out[:, pad + w + j] = out[:, pad + w - 1 - j]
    return out


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent
    try:
        with Image.open(folder / "row_picture2.jpg") as picture:
            img = np.array(picture.convert("L"))
    except OSError as error:
        raise SystemExit(f"无法读取 row_picture2.jpg：{error}")

    pad_copy = copy_edge_padding(img, PAD)
    pad_mirror = mirror_padding(img, PAD)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    axes[0].imshow(img, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("Original Image")
    axes[1].imshow(pad_copy, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title(f"Replicate Padding ({PAD} px)")
    axes[2].imshow(pad_mirror, cmap="gray", vmin=0, vmax=255)
    axes[2].set_title(f"Symmetric Mirror Padding ({PAD} px)")
    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(folder / "task4_padding_compare.png", dpi=150, bbox_inches="tight")
    plt.show()
