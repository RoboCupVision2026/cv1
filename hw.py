#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CV 作业 2：手写高斯核与高斯滤波

题1 自己算二维高斯核，与 cv2.getGaussianKernel 对比
题2 自己写卷积做模糊，与 cv2.GaussianBlur 对比
题3 自己实现 zero / replicate / reflect / reflect101 四种边界填充

脚本和 test.jpg 放同一目录，运行 python3 gaussian_hw.py
"""

import os

import cv2
import matplotlib.pyplot as plt
import numpy as np

# 不写这一行，中文标题会变成方框：Noto 合体字体在 matplotlib 里只注册成 JP 名字
plt.rcParams['font.sans-serif'] = ['Noto Sans CJK JP', 'Noto Sans CJK SC',
                                   'WenQuanYi Micro Hei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, 'figures')

PARAMS = [(5, 1.0), (11, 2.5), (21, 6.0)]


def my_kernel(ksize, sigma):
    """G(x,y) = exp(-(x^2+y^2)/2σ^2)，最后除以总和归一化"""
    if ksize < 1 or ksize % 2 == 0:
        raise ValueError(f'核大小必须是正奇数，现在是 {ksize}')
    r = ksize // 2
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    g = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
    return g / g.sum()


def cv_kernel(ksize, sigma):
    """OpenCV 是算一维核再外积"""
    g = cv2.getGaussianKernel(ksize, sigma)
    return np.outer(g, g)


# 边界填充，四种模式都是自己写的


def pad(img, mode, r):
    h, w = img.shape
    if r >= min(h, w):
        raise ValueError('填充半径不能超过图像短边')
    out = np.zeros((h + 2 * r, w + 2 * r), dtype=np.float64)
    out[r:r + h, r:r + w] = img
    if mode == 'zero':
        return out

    if mode == 'replicate':
        out[:r, r:r + w] = img[0]
        out[r + h:, r:r + w] = img[-1]
        out[:, :r] = out[:, r:r + 1]
        out[:, r + w:] = out[:, r + w - 1:r + w]
        return out

    if mode in ('reflect', 'reflect101'):
        # OpenCV 的命名有点反直觉：BORDER_REFLECT 会把边缘那行/列再重复一遍，
        # BORDER_REFLECT_101 才是真正的镜像（GaussianBlur 默认用的就是它）
        off = 0 if mode == 'reflect' else 1
        for i in range(r):
            out[r - 1 - i, r:r + w] = img[i + off]
            out[r + h + i, r:r + w] = img[h - 1 - i - off]
        for j in range(r):
            out[:, r - 1 - j] = out[:, r + j + off]
            out[:, r + w + j] = out[:, r + w - 1 - j - off]
        return out

    raise ValueError(mode)


# 卷积，只做乘法累加，不调用 cv2 的滤波


def conv_same(img, kernel, mode):
    h, w = img.shape
    r = kernel.shape[0] // 2
    p = pad(img.astype(np.float64), mode, r)
    out = np.zeros((h, w), dtype=np.float64)
    for i in range(kernel.shape[0]):
        for j in range(kernel.shape[1]):
            out += kernel[i, j] * p[i:i + h, j:j + w]
    return out


def my_blur(img_bgr, ksize, sigma, mode):
    k = my_kernel(ksize, sigma)
    chans = [conv_same(img_bgr[:, :, c], k, mode) for c in range(3)]
    return np.clip(np.stack(chans, axis=-1), 0, 255).astype(np.uint8)


# 小工具


def load_image(name='test.jpg', max_side=1200):
    path = os.path.join(HERE, name)
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f'没读到 {path}')
    print(f'用 {name}，尺寸 {img.shape}')
    h, w = img.shape[:2]
    if max(h, w) > max_side:      # 手机照片太大，缩一下，卷积快很多
        s = max_side / max(h, w)
        img = cv2.resize(img, (int(w * s), int(h * s)),
                         interpolation=cv2.INTER_AREA)
        print(f'缩放到 {img.shape[1]}x{img.shape[0]}')
    return img


def rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def save(fig, name):
    p = os.path.join(FIG_DIR, name)
    fig.savefig(p, dpi=130)
    print('已保存 figures/' + name)


# 题1


def task1():
    print('\n[题1] 手动核 vs OpenCV 核')
    print(' ksize  sigma     最大差异    手写和      CV和')
    for ksize, sigma in PARAMS:
        km, kc = my_kernel(ksize, sigma), cv_kernel(ksize, sigma)
        print(f'{ksize:6d} {sigma:6.1f}  {np.abs(km - kc).max():11.3e}'
              f'  {km.sum():8.6f}  {kc.sum():8.6f}')

    fig, axes = plt.subplots(2, len(PARAMS), figsize=(12, 6.8))
    for c, (ksize, sigma) in enumerate(PARAMS):
        for r, (name, k) in enumerate([('手写', my_kernel(ksize, sigma)),
                                       ('OpenCV', cv_kernel(ksize, sigma))]):
            im = axes[r, c].imshow(k, cmap='viridis')
            axes[r, c].set_title(f'{name}  k={ksize}, σ={sigma}', fontsize=10)
            fig.colorbar(im, ax=axes[r, c], fraction=0.046)
    fig.suptitle('题1：二维高斯核（上：手写，下：OpenCV）', fontsize=13)
    fig.tight_layout()
    save(fig, 'fig1_kernels_2d.png')

    ksize, sigma = PARAMS[2]
    k = my_kernel(ksize, sigma)
    ii, jj = np.meshgrid(np.arange(ksize), np.arange(ksize))
    fig = plt.figure(figsize=(6.5, 4.8))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot_surface(ii, jj, k, cmap='viridis', linewidth=0)
    ax.set_title(f'题1：核的三维形状 k={ksize}, σ={sigma}', fontsize=12)
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_zlabel('权重', labelpad=10)
    fig.tight_layout()
    save(fig, 'fig1b_kernel_3d.png')
    plt.close('all')


# 题2


def task2(img):
    # cv2.GaussianBlur 默认边界是 BORDER_REFLECT_101（纯镜像、不重复边缘），
    # 手写这边用同样的模式，比较的才是同一件事
    print('\n[题2] 手写卷积 vs cv2.GaussianBlur（都用 reflect101 边界）')
    print(' ksize  sigma   最大像素差    平均差')
    fig, axes = plt.subplots(len(PARAMS), 4, figsize=(15, 3.9 * len(PARAMS)))

    h, w = img.shape[:2]
    y0, x0 = h // 3, w // 3
    for r, (ksize, sigma) in enumerate(PARAMS):
        mine = my_blur(img, ksize, sigma, 'reflect101')
        cvres = cv2.GaussianBlur(img, (ksize, ksize), sigma)
        diff = np.abs(mine.astype(np.int16) - cvres.astype(np.int16))
        print(f'{ksize:6d} {sigma:6.1f} {diff.max():11d} {diff.mean():9.4f}')

        axes[r, 0].imshow(rgb(mine))
        axes[r, 0].set_title(f'手写  k={ksize}, σ={sigma}', fontsize=10)
        axes[r, 1].imshow(rgb(cvres))
        axes[r, 1].set_title(f'OpenCV  k={ksize}, σ={sigma}', fontsize=10)
        axes[r, 2].imshow(np.clip(diff * 40, 0, 255).astype(np.uint8), cmap='hot')
        axes[r, 2].set_title('差异 ×40', fontsize=10)
        zoom = np.hstack([mine[y0:y0 + 90, x0:x0 + 90],
                          cvres[y0:y0 + 90, x0:x0 + 90]])
        axes[r, 3].imshow(rgb(zoom), interpolation='nearest')
        axes[r, 3].set_title('局部放大（左手写 / 右 OpenCV）', fontsize=10)

    for ax in axes.ravel():
        ax.axis('off')
    fig.suptitle('题2：手写卷积与 OpenCV 高斯模糊对比', fontsize=14)
    fig.tight_layout()
    save(fig, 'fig2_filter_compare.png')
    plt.close('all')


# 题3


def task3(img):
    print('\n[题3] 四种边界填充')
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64)
    ksize, sigma = PARAMS[2]
    k = my_kernel(ksize, sigma)
    r = ksize // 2
    modes = ['zero', 'replicate', 'reflect', 'reflect101']
    label = {'zero': 'zero 零填充', 'replicate': 'replicate 边缘复制',
             'reflect': 'reflect 镜像(重复边缘)',
             'reflect101': 'reflect101 镜像(不重复)'}
    res = {m: np.clip(conv_same(gray, k, m), 0, 255) for m in modes}

    fig, axes = plt.subplots(2, len(modes) + 1,
                             figsize=(4 * (len(modes) + 1), 8.6))
    axes[0, 0].imshow(gray, cmap='gray', vmin=0, vmax=255)
    axes[0, 0].set_title('原图（灰度）', fontsize=10)
    axes[1, 0].imshow(gray[:70, :70], cmap='gray', vmin=0, vmax=255,
                      interpolation='nearest')
    axes[1, 0].set_title('原图左上角', fontsize=10)
    for c, m in enumerate(modes, start=1):
        axes[0, c].imshow(res[m], cmap='gray', vmin=0, vmax=255)
        axes[0, c].set_title(f'{label[m]}\n滤波结果', fontsize=10)
        padded = pad(gray, m, r)
        axes[1, c].imshow(padded[:r + 70, :r + 70], cmap='gray', vmin=0,
                          vmax=255, interpolation='nearest')
        axes[1, c].set_title(f'{label[m]}\n填充后左上角', fontsize=10)
    for ax in axes.ravel():
        ax.axis('off')
    fig.suptitle(f'题3：四种边界填充对比（k={ksize}, σ={sigma}）', fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=3.0)
    save(fig, 'fig3_padding.png')
    plt.close('all')

    band = max(r, 10)

    def edge_mean(a):
        return np.concatenate([a[:band].ravel(), a[-band:].ravel(),
                               a[:, :band].ravel(), a[:, -band:].ravel()]).mean()

    print(f' 外圈 {band} 像素平均亮度：')
    print(f'   {"原图":<22}{edge_mean(gray):8.3f}')
    for m in modes:
        print(f'   {label[m]:<22}{edge_mean(res[m]):8.3f}')


def main():
    print('OpenCV', cv2.__version__, '/ NumPy', np.__version__)
    os.makedirs(FIG_DIR, exist_ok=True)
    img = load_image()
    task1()
    task2(img)
    task3(img)
    print('\n图片都在 figures/')


if __name__ == '__main__':
    main()
