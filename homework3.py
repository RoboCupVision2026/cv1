import numpy as np
import matplotlib.pyplot as plt
import cv2

def gaussian_kernel_2d(kernel_size, sigma):
    k = kernel_size // 2
    x = np.arange(-k, k + 1, 1)
    y = np.arange(-k, k + 1, 1)
    x_grid, y_grid = np.meshgrid(x, y)
    kernel = np.exp(-(x_grid**2 + y_grid**2) / (2 * sigma**2))
    kernel /= np.sum(kernel)
    return kernel

def pad_image(img, pad_size, mode='reflect'):
    if img.ndim == 3:
        H, W, C = img.shape
        padded = np.zeros((H + 2*pad_size, W + 2*pad_size, C), dtype=img.dtype)
    else:
        H, W = img.shape
        padded = np.zeros((H + 2*pad_size, W + 2*pad_size), dtype=img.dtype)

    if img.ndim == 3:
        padded[pad_size:pad_size+H, pad_size:pad_size+W, :] = img
    else:
        padded[pad_size:pad_size+H, pad_size:pad_size+W] = img

    if mode == 'reflect':
        if img.ndim == 2:
            padded[:pad_size, pad_size:pad_size+W] = img[1:pad_size+1][::-1]
            padded[pad_size+H:, pad_size:pad_size+W] = img[-2:-pad_size-2:-1]
        else:
            padded[:pad_size, pad_size:pad_size+W] = img[1:pad_size+1][::-1, :]
            padded[pad_size+H:, pad_size:pad_size+W] = img[-2:-pad_size-2:-1, :]
        padded[:, :pad_size] = padded[:, pad_size+1:2*pad_size+1][:, ::-1]
        padded[:, pad_size+W:] = padded[:, pad_size+W-pad_size-1:pad_size+W-1][:, ::-1]
    return padded

def manual_conv2d(img, kernel):
    ks = kernel.shape[0]
    pad = ks // 2
    padded = pad_image(img, pad, mode='reflect')
    out = np.zeros_like(img, dtype=np.float32)
    kernel = kernel.astype(np.float32)

    if img.ndim == 2:
        for i in range(img.shape[0]):
            for j in range(img.shape[1]):
                region = padded[i:i+ks, j:j+ks].astype(np.float32)
                out[i, j] = np.sum(region * kernel)
    else:
        for c in range(img.shape[2]):
            out[:, :, c] = manual_conv2d(img[:, :, c], kernel)

    return np.clip(out, 0, 255).astype(np.uint8)

if __name__ == '__main__':

    img = cv2.imread('tupian.jpg')
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    blur_configs = [(3, 0.5), (5, 1), (9, 2), (15, 4)]

    fig, axes = plt.subplots(1, len(blur_configs)+1, figsize=(5*len(blur_configs)+5, 5))

    axes[0].imshow(img_rgb)
    axes[0].set_title('Original')
    axes[0].axis('off')

    for i, (k, s) in enumerate(blur_configs):
        kern = gaussian_kernel_2d(k, s)
        blurred = manual_conv2d(img_rgb, kern)
        axes[i+1].imshow(blurred)
        axes[i+1].set_title(f'k={k}, σ={s}')
        axes[i+1].axis('off')

    plt.tight_layout()
    plt.savefig('task3_gaussian_blur_compare.png', dpi=150)
    plt.show()