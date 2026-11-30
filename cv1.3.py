import numpy as np
import cv2
import matplotlib.pyplot as plt

from test_image import load_image

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False


def pad_zero(img: np.ndarray, pad: int) -> np.ndarray:
    h, w = img.shape[:2]
    out_shape = (h + 2 * pad, w + 2 * pad) + img.shape[2:]
    out = np.zeros(out_shape, dtype=img.dtype)
    out[pad : pad + h, pad : pad + w] = img
    return out


def pad_replicate(img: np.ndarray, pad: int) -> np.ndarray:
    h, w = img.shape[:2]
    out_shape = (h + 2 * pad, w + 2 * pad) + img.shape[2:]
    out = np.empty(out_shape, dtype=img.dtype)

    out[pad : pad + h, pad : pad + w] = img
    out[:pad, pad : pad + w] = img[0:1, :]
    out[pad + h :, pad : pad + w] = img[-1:, :]
    out[pad : pad + h, :pad] = img[:, 0:1]
    out[pad : pad + h, pad + w :] = img[:, -1:]
    out[:pad, :pad] = img[0, 0]
    out[:pad, pad + w :] = img[0, -1]
    out[pad + h :, :pad] = img[-1, 0]
    out[pad + h :, pad + w :] = img[-1, -1]
    return out


def pad_reflect(img: np.ndarray, pad: int) -> np.ndarray:
    h, w = img.shape[:2]
    out_shape = (h + 2 * pad, w + 2 * pad) + img.shape[2:]
    out = np.empty(out_shape, dtype=img.dtype)

    out[pad : pad + h, pad : pad + w] = img
    out[:pad, pad : pad + w] = img[pad : 0 : -1, :]
    out[pad + h :, pad : pad + w] = img[-2 : -(pad + 2) if pad + 2 <= h else None : -1, :]
    out[pad : pad + h, :pad] = img[:, pad : 0 : -1]
    out[pad : pad + h, pad + w :] = img[:, -2 : -(pad + 2) if pad + 2 <= w else None : -1]
    out[:pad, :pad] = img[pad : 0 : -1, pad : 0 : -1]
    out[:pad, pad + w :] = img[pad : 0 : -1, -2 : -(pad + 2) : -1]
    out[pad + h :, :pad] = img[-2 : -(pad + 2) : -1, pad : 0 : -1]
    out[pad + h :, pad + w :] = img[-2 : -(pad + 2) : -1, -2 : -(pad + 2) : -1]
    return out


def with_numpy_ref(img: np.ndarray, pad: int):
    return {
        "zero": np.pad(img, ((pad, pad), (pad, pad), (0, 0)), mode="constant"),
        "replicate": np.pad(img, ((pad, pad), (pad, pad), (0, 0)), mode="edge"),
        "reflect": np.pad(img, ((pad, pad), (pad, pad), (0, 0)), mode="reflect"),
    }


def main():
    img = load_image("ppt_photo.png")
    pad = 40

    results = {
        "zero": pad_zero(img, pad),
        "replicate": pad_replicate(img, pad),
        "reflect": pad_reflect(img, pad),
    }

    ref = with_numpy_ref(img, pad)
    print("manual vs numpy.pad:")
    for name, res in results.items():
        same = np.array_equal(res, ref[name])
        print(f"  {name:>9}: {'identical' if same else 'DIFFERENT'}")

    fig, axes = plt.subplots(2, 2, figsize=(12, 12))
    h0, w0 = img.shape[:2]
    titles = [f"原图 ({w0}x{h0})", f"零填充 Zero Padding ({w0 + 2 * pad}x{h0 + 2 * pad})",
              f"复制填充 Replicate Padding ({w0 + 2 * pad}x{h0 + 2 * pad})",
              f"镜像填充 Reflect Padding ({w0 + 2 * pad}x{h0 + 2 * pad})"]
    images = [img, results["zero"], results["replicate"], results["reflect"]]

    for ax, im, title in zip(axes.ravel(), images, titles):
        ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=13)
        ax.axis("off")
        h, w = im.shape[:2]
        ax.add_patch(plt.Rectangle((pad if w > w0 else 0, pad if h > h0 else 0), w0, h0,
                                   edgecolor="red", linewidth=1.5, facecolor="none"))

    fig.tight_layout()
    out_path = "results/hw4_padding_compare.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"saved: {out_path}")
    plt.show()


if __name__ == "__main__":
    main()
