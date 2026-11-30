import numpy as np
import cv2
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False


def manual_gaussian_kernel_2d(ksize: int, sigma: float) -> np.ndarray:
    ax = np.arange(ksize, dtype=np.float64) - (ksize - 1) / 2.0
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2)) / (2.0 * np.pi * sigma**2)
    return kernel / kernel.sum()


def opencv_gaussian_kernel_2d(ksize: int, sigma: float) -> np.ndarray:
    k1 = cv2.getGaussianKernel(ksize, sigma, cv2.CV_64F)
    return k1 @ k1.T


CASES = [
    (3, 0.5),
    (5, 1.0),
    (9, 1.5),
]


def main():
    fig = plt.figure(figsize=(16, 10))

    for idx, (ksize, sigma) in enumerate(CASES):
        k_manual = manual_gaussian_kernel_2d(ksize, sigma)
        k_cv = opencv_gaussian_kernel_2d(ksize, sigma)
        diff = np.abs(k_manual - k_cv)

        print(f"case {idx + 1}: ksize={ksize}, sigma={sigma}")
        print(f"  manual sum = {k_manual.sum():.8f}, opencv sum = {k_cv.sum():.8f}")
        print(f"  max abs diff = {diff.max():.3e}, mean abs diff = {diff.mean():.3e}")

        ax1 = fig.add_subplot(3, 4, idx * 4 + 1)
        im = ax1.imshow(k_manual, cmap="viridis")
        ax1.set_title(f"手动实现核 ({ksize}x{ksize}, σ={sigma})")
        plt.colorbar(im, ax=ax1, fraction=0.046)

        ax2 = fig.add_subplot(3, 4, idx * 4 + 2)
        im = ax2.imshow(k_cv, cmap="viridis")
        ax2.set_title(f"OpenCV 生成核 ({ksize}x{ksize}, σ={sigma})")
        plt.colorbar(im, ax=ax2, fraction=0.046)

        ax3 = fig.add_subplot(3, 4, idx * 4 + 3)
        im = ax3.imshow(diff, cmap="hot")
        ax3.set_title(f"绝对误差 (max={diff.max():.2e})")
        plt.colorbar(im, ax=ax3, fraction=0.046)

        ax4 = fig.add_subplot(3, 4, idx * 4 + 4, projection="3d")
        ax = np.arange(ksize) - (ksize - 1) / 2.0
        xx, yy = np.meshgrid(ax, ax)
        ax4.plot_surface(xx, yy, k_manual, cmap="viridis", edgecolor="none")
        ax4.set_title("手动核 3D 曲面")
        ax4.view_init(elev=30, azim=-60)

    fig.tight_layout()
    out_path = "results/hw2_gaussian_kernel_compare.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"saved: {out_path}")
    plt.show()


if __name__ == "__main__":
    main()
