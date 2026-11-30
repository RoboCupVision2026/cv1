import numpy as np
import cv2
import matplotlib.pyplot as plt

from test_image import load_image

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False


def manual_gaussian_kernel_2d(ksize: int, sigma: float) -> np.ndarray:
    ax = np.arange(ksize, dtype=np.float64) - (ksize - 1) / 2.0
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2)) / (2.0 * np.pi * sigma**2)
    return kernel / kernel.sum()


def manual_filter2d(img: np.ndarray, kernel: np.ndarray, pad_value: int = 0) -> np.ndarray:
    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2
    h, w = img.shape

    if pad_value == 0:
        padded = np.pad(img.astype(np.float64), ((ph, ph), (pw, pw)), mode="constant")
    else:
        padded = np.full((h + 2 * ph, w + 2 * pw), float(pad_value), dtype=np.float64)
        padded[ph : ph + h, pw : pw + w] = img

    out = np.zeros((h, w), dtype=np.float64)
    for i in range(kh):
        for j in range(kw):
            k = kernel[i, j]
            if k != 0:
                out += k * padded[i : i + h, j : j + w]
    return out


def manual_gaussian_blur(img_bgr: np.ndarray, ksize: int, sigma: float) -> np.ndarray:
    kernel = manual_gaussian_kernel_2d(ksize, sigma)
    channels = [manual_filter2d(img_bgr[:, :, c], kernel) for c in range(3)]
    return np.clip(np.stack(channels, axis=2), 0, 255).astype(np.uint8)


def main():
    img = load_image("ppt_photo.png")

    cases = [
        (3, 0.5),
        (5, 1.0),
        (9, 1.5),
        (15, 3.0),
    ]

    results = [manual_gaussian_blur(img, k, s) for k, s in cases]

    print("manual vs opencv (zero padding border):")
    for (k, s), res in zip(cases, results):
        ref = cv2.GaussianBlur(img, (k, k), s, borderType=cv2.BORDER_CONSTANT)
        diff = np.abs(res.astype(np.int16) - ref.astype(np.int16))
        print(f"  ksize={k:2d}, sigma={s:<4} -> max pixel diff = {diff.max()}, mean pixel diff = {diff.mean():.4f}")

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes[0, 0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title("原图")

    positions = [(0, 1), (0, 2), (1, 0), (1, 1)]
    for (r, c), (k, s), res in zip(positions, cases, results):
        axes[r, c].imshow(cv2.cvtColor(res, cv2.COLOR_BGR2RGB))
        axes[r, c].set_title(f"ksize={k}, σ={s}")

    h, w = img.shape[:2]
    zoom = slice(h // 2 - 80, h // 2 + 80), slice(w // 2 - 80, w // 2 + 80)
    ax = axes[1, 2]
    ax.imshow(cv2.cvtColor(img[zoom], cv2.COLOR_BGR2RGB))
    ax.set_title("原图局部（放大观察细节）")

    for ax_ in axes.ravel():
        ax_.axis("off")
    fig.tight_layout()
    out_path = "results/hw3_gaussian_blur_compare.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"saved: {out_path}")
    plt.show()


if __name__ == "__main__":
    main()
