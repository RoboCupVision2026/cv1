import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

BASE_DIR = Path(__file__).resolve().parent
IMAGE_DIR = BASE_DIR / "images"
TASK3_DIR = IMAGE_DIR / "task3_images"
TASK4_DIR = IMAGE_DIR / "task4_images"
SRC_IMAGE = IMAGE_DIR / "lena.jpg"          # 素材图（512x512）


def _ensure_dirs():
    for d in (TASK3_DIR, TASK4_DIR):
        d.mkdir(parents=True, exist_ok=True)


def _save_fig(fig, path):
    """统一保存图片，父目录不存在就创建。"""
    _ensure_dirs()
    fig.savefig(str(path), dpi=150, bbox_inches="tight")
    print(f"    已保存: {path}")


def _load_gray(path=SRC_IMAGE):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"读不到图片: {path}（素材图应放在 images/ 下）")
    return img


def _load_rgb(path=SRC_IMAGE):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"读不到图片: {path}（素材图应放在 images/ 下）")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)   # 给 matplotlib 显示用


def _to_uint8(arr):
    """显示/保存前把 float 结果转成 uint8（四舍五入 + 截断）。"""
    return np.clip(np.rint(arr), 0, 255).astype(np.uint8)


def gauss_ker(size, sigma):
    vec = np.linspace(-(size // 2), size // 2, size)  # 生成坐标系的基础向量，原点在中间，大小为size
    xx, yy = np.meshgrid(vec, vec)                     # 用基础向量vec拼成坐标系
    ker = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma * sigma))  # 按照公式计算
    return ker / np.sum(ker)                           # 归一化


def getpicture(data1, data2):
    # 创建热力图
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    im0 = axes[0].imshow(data1, cmap='hot', interpolation='nearest')
    im1 = axes[1].imshow(data2, cmap='hot', interpolation='nearest')
    im2 = axes[2].imshow(np.abs(data2 - data1), cmap='hot', interpolation='nearest')
    fig.colorbar(im0, ax=axes[0])
    fig.colorbar(im1, ax=axes[1])
    fig.colorbar(im2, ax=axes[2])
    plt.show()


def comparation_the_kernel():
    examples = [(5, 1.0), (9, 2.0), (15, 3.0)]
    i = 1
    for example in examples:
        size, sigma = example
        ker1, ker2 = gauss_ker(size, sigma), np.outer(cv2.getGaussianKernel(size, sigma),
                                                      cv2.getGaussianKernel(size, sigma))
        getpicture(ker1, ker2)
        if np.allclose(ker1, ker2):
            print("example", i, "numberic compration pass!")
        else:
            print("Warning: numberic compration failed!")
        i += 1


def pad_image(img, p, mode="zero"):
    H, W = img.shape[:2]
    if mode == "zero":
        out = np.zeros((H + 2 * p, W + 2 * p) + img.shape[2:], img.dtype)
        out[p:p + H, p:p + W] = img
        return out
    rows = np.arange(-p, H + p)
    cols = np.arange(-p, W + p)
    if mode == "wrap":
        return img[np.ix_(rows % H, cols % W)]


def convolve2d(image, kernel, mode="zero"):
    k = kernel.shape[0]
    p = k // 2
    H, W = image.shape[0], image.shape[1]
    out = np.zeros(image.shape, dtype=float)
    image = pad_image(image, p, mode)
    for m in range(H):
        for n in range(W):
            acc = 0
            for i in range(k):
                for j in range(k):
                    acc += kernel[i, j] * image[i + m, j + n]  # 由于高斯核是对称的，所以这个写法没问题
            out[m, n] = acc
    out = np.clip(out, 0, 255)  # 限制输出范围
    return out.astype(int)


def gaussian_blur(image, size, sigma):
    ker = gauss_ker(size, sigma)
    return convolve2d(image, ker)

def task3_gaussian_blur_demo():
    print("\n[Task 3 可视化] 不同大小/σ 的高斯模糊对比")
    img = _load_gray()                       # 512x512 灰度，计算量比彩色小 3 倍
    params = [(3, 0.5), (9, 2.0), (21, 5.0)]
    print("    注意：convolve2d 是纯 Python 双重循环，512x512 + k=21 大约要 1~2 分钟，请耐心等")

    results, timings = [], []
    for size, sigma in params:
        print(f"    正在计算 k={size}, sigma={sigma} ...")
        t0 = time.time()
        blurred = gaussian_blur(img, size, sigma)   # 自己的实现，没有调用 cv2 滤波
        dt = time.time() - t0
        results.append((size, sigma, blurred))
        timings.append((size, sigma, dt))
        print(f"      完成，耗时 {dt:.1f}s")

    # 保存耗时记录，方便报告里写
    with open(TASK3_DIR / "task3_runtime.txt", "w", encoding="utf-8") as f:
        f.write("手写高斯模糊耗时（纯 Python 循环）\n")
        for size, sigma, dt in timings:
            f.write(f"k={size:2d}, sigma={sigma}: {dt:.1f}s\n")
        f.write("注：时间为本机实测，仅说明朴素实现的速度，不代表算法复杂度。\n")
    print(f"    已保存: {TASK3_DIR / 'task3_runtime.txt'}")

    # 取脸部区域放大对比细节
    y0, x0, zh = 120, 140, 160
    fig, axes = plt.subplots(2, 4, figsize=(17, 9))
    axes[0, 0].imshow(img, cmap="gray", vmin=0, vmax=255)
    axes[0, 0].set_title("original (512x512)")
    axes[1, 0].imshow(img[y0:y0 + zh, x0:x0 + zh], cmap="gray", vmin=0, vmax=255)
    axes[1, 0].set_title("zoom (face)")
    for idx, (size, sigma, blurred) in enumerate(results, start=1):
        axes[0, idx].imshow(blurred, cmap="gray", vmin=0, vmax=255)
        axes[0, idx].set_title(f"k={size}, sigma={sigma}")
        axes[1, idx].imshow(blurred[y0:y0 + zh, x0:x0 + zh], cmap="gray", vmin=0, vmax=255)
        axes[1, idx].set_title(f"zoom: k={size}, sigma={sigma}")
    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle("Task 3: manual Gaussian blur (pure Python, no cv2 filtering)", fontsize=14)
    _save_fig(fig, TASK3_DIR / "task3_gaussian_blur_comparison.png")
    plt.show()
    plt.close(fig)
    print("    观察：k 和 sigma 越大，图像越模糊；sigma 比 ksize 更能决定模糊强度")

def task4_padding_demo():
    print("\n[Task 4 可视化] 两种边界 padding")
    rgb = _load_rgb()
    H, W = rgb.shape[:2]
    p = 40
    zero_pad = pad_image(rgb, p, "zero")
    wrap_pad = pad_image(rgb, p, "wrap")
    print(f"    原图 {H}x{W}，p={p} -> zero: {zero_pad.shape}, wrap: {wrap_pad.shape}")

    # ---- 图1：整图对比（红框标出“原图所在区域”） ----
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.5))
    panels = [(rgb, "original"),
              (zero_pad, f"zero padding (p={p})"),
              (wrap_pad, f"wrap padding (p={p})")]
    for ax, (data, title) in zip(axes, panels):
        ax.imshow(data)
        ax.set_title(title)
        ax.axis("off")
        if data is not rgb:
            # 红框 = 原来的图像区域，框外就是填充出来的部分
            ax.add_patch(Rectangle((p - 0.5, p - 0.5), W, H,
                                   fill=False, edgecolor="red", linewidth=2))
    fig.suptitle("Task 4: two padding modes (red box = original image area)", fontsize=14)
    _save_fig(fig, TASK4_DIR / "task4_padding_zero_vs_wrap.png")
    plt.show()
    plt.close(fig)

    # ---- 图2：左上角局部放大，看清填充像素的排列规律 ----
    z = 150
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes[0, 0].imshow(rgb)
    axes[0, 0].set_title("original")
    axes[0, 1].imshow(zero_pad)
    axes[0, 1].set_title(f"zero padding (p={p})")
    axes[0, 2].imshow(wrap_pad)
    axes[0, 2].set_title(f"wrap padding (p={p})")
    for ax in axes[0]:
        ax.axis("off")
    axes[1, 0].imshow(rgb[:z, :z])
    axes[1, 0].set_title("original: top-left corner")
    axes[1, 1].imshow(zero_pad[:p + z, :p + z])
    axes[1, 1].set_title("zero padding: corner")
    axes[1, 2].imshow(wrap_pad[:p + z, :p + z])
    axes[1, 2].set_title("wrap padding: corner")
    for ax in axes[1]:
        ax.axis("off")
    for ax in (axes[1, 1], axes[1, 2]):
        ax.add_patch(Rectangle((p - 0.5, p - 0.5), z, z,
                               fill=False, edgecolor="red", linewidth=2))
    fig.suptitle("Task 4: corner zoom — how pad pixels are arranged", fontsize=14)
    _save_fig(fig, TASK4_DIR / "task4_padding_corner_zoom.png")
    plt.show()
    plt.close(fig)

    # ---- 图3：padding 方式会影响“边界像素”的滤波结果 ----
    print("    演示 padding 对滤波边界的影响 ...")
    gray = _load_gray()
    crop = gray[100:196, 150:246]                     # 96x96 小图，卷积很快
    ker = gauss_ker(5, 1.2)
    blur_zero = convolve2d(crop, ker, "zero")
    blur_wrap = convolve2d(crop, ker, "wrap")

    fig, axes = plt.subplots(1, 4, figsize=(19, 5))
    axes[0].imshow(crop, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("input crop (96x96)")
    axes[1].imshow(blur_zero, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title("blur, zero padding\n(border darker)")
    axes[2].imshow(blur_wrap, cmap="gray", vmin=0, vmax=255)
    axes[2].set_title("blur, wrap padding\n(no dark border)")
    diff = np.abs(blur_zero.astype(np.float64) - blur_wrap.astype(np.float64))
    im = axes[3].imshow(diff, cmap="hot")
    axes[3].set_title("abs(zero - wrap)\n(= difference caused by border handling)")
    fig.colorbar(im, ax=axes[3], fraction=0.046, pad=0.04)
    for ax in axes:
        ax.axis("off")
    fig.suptitle("Task 4: why padding matters — border effect during filtering", fontsize=14)
    _save_fig(fig, TASK4_DIR / "task4_padding_effect_on_filter.png")
    plt.show()
    plt.close(fig)

    # 数值证据：同一张“全 100”的图，zero padding 下边界被 0 拉暗
    const = np.full((20, 20), 100, dtype=np.uint8)
    out = convolve2d(const, np.ones((3, 3)) / 9.0, "zero")
    print(f"    数值证据：全 100 的图 + 3x3 均值核，zero padding 下角落={out[0, 0]}，中心={out[10, 10]}")


if __name__ == "__main__":
    _ensure_dirs()
    print("=" * 72)
    print("Task 2: 手写二维高斯核 vs cv2.getGaussianKernel")
    print("=" * 72)
    comparation_the_kernel()

    print("\n" + "=" * 72)
    print("Task 3: 手写滤波可视化")
    print("=" * 72)
    task3_gaussian_blur_demo()

    print("\n" + "=" * 72)
    print("Task 4: 手写 padding可视化")
    print("=" * 72)
    task4_padding_demo()

    print("\n全部完成。图片见:", IMAGE_DIR)
