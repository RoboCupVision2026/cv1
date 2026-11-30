import numpy as np

def gaussian_kernel_2d(ksize, sigma):
    if ksize <= 0 or ksize % 2 == 0:
        raise ValueError("ksize 必须是正奇数")
    if sigma <= 0:
        raise ValueError("sigma 必须大于 0")

    r = (ksize - 1) / 2
    coords = np.arange(ksize) - r
    x, y = np.meshgrid(coords, coords)
    K = np.exp(-(x**2 + y**2) / (2 * sigma**2)) / (2 * np.pi * sigma**2)
    return (K / K.sum()).astype(np.float32)

def _reflect_mode_index(i, n):
    i = np.mod(i, 2 * n)
    return np.where(i >= n, 2 * n - 1 - i, i)

def _reflect101_mode_index(i, n):
    i = np.mod(i, 2 * n - 2)
    return np.where(i >= n, 2 * n - 2 - i, i)


def pad_image(img, pad, mode="replicate"):
    H, W = img.shape[:2]
    yy = np.arange(-pad, H + pad)
    xx = np.arange(-pad, W + pad)

    if mode == "replicate":
        yy = np.clip(yy, 0, H - 1)
        xx = np.clip(xx, 0, W - 1)
        out = img[yy][:, xx]
    elif mode == "reflect":
        out = img[_reflect_mode_index(yy, H)][:, _reflect_mode_index(xx, W)]
    elif mode == "reflect101":
        out = img[_reflect101_mode_index(yy, H)][:, _reflect101_mode_index(xx, W)]
    elif mode == "zero":
        out = np.zeros((H + 2 * pad, W + 2 * pad, img.shape[2]), dtype=img.dtype)
        out[pad:pad + H, pad:pad + W] = img
    else:
        raise ValueError(f"未知的 padding 模式: {mode}")

    return np.ascontiguousarray(out)

def conv2d(img, kernel, mode="replicate"):
    kh, kw = kernel.shape
    if kh != kw or kh % 2 == 0:
        raise ValueError("只支持方形奇数核")
    r = kh // 2

    padded = pad_image(img, r, mode)
    win = np.lib.stride_tricks.sliding_window_view(padded, (kh, kw), axis=(0, 1))
    return np.einsum("ijckl,kl->ijc", win, kernel, optimize=False)


def conv2d_naive(img, kernel, mode="replicate"):
    H, W = img.shape[:2]
    kh, kw = kernel.shape
    r = kh // 2

    padded = pad_image(img, r, mode)
    out = np.empty_like(img)
    for i in range(H):
        for j in range(W):
            patch = padded[i:i + kh, j:j + kw]          # (kh, kw, C)
            out[i, j] = np.tensordot(patch, kernel, axes=([0, 1], [0, 1]))
    return out

def to_float(img_bgr_uint8):
    rgb = img_bgr_uint8[:, :, ::-1].astype(np.float32) / 255.0
    return np.ascontiguousarray(rgb)

def to_uint8(img_float):
    return np.clip(np.rint(img_float * 255.0), 0, 255).astype(np.uint8)
