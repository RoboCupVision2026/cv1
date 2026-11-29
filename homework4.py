import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import cv2

def pad_image(img, pad_size, mode='copy'):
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

    if mode == 'copy':
        if img.ndim == 2:
            padded[:pad_size, pad_size:pad_size+W] = img[0:1, :]
            padded[pad_size+H:, pad_size:pad_size+W] = img[-1:, :]
        else:
            padded[:pad_size, pad_size:pad_size+W] = img[0:1, :, :]
            padded[pad_size+H:, pad_size:pad_size+W] = img[-1:, :, :]
        padded[:, :pad_size] = padded[:, pad_size:pad_size+1]
        padded[:, pad_size+W:] = padded[:, pad_size+W-1:pad_size+W]

    elif mode == 'reflect':
        if img.ndim == 2:
            padded[:pad_size, pad_size:pad_size+W] = img[1:pad_size+1][::-1]
            padded[pad_size+H:, pad_size:pad_size+W] = img[-2:-pad_size-2:-1]
        else:
            padded[:pad_size, pad_size:pad_size+W] = img[1:pad_size+1][::-1, :]
            padded[pad_size+H:, pad_size:pad_size+W] = img[-2:-pad_size-2:-1, :]
        padded[:, :pad_size] = padded[:, pad_size+1:2*pad_size+1][:, ::-1]
        padded[:, pad_size+W:] = padded[:, pad_size+W-pad_size-1:pad_size+W-1][:, ::-1]

    return padded

if __name__ == '__main__':

    img = cv2.imread('tupian.jpg')
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    pad_sz = 60

    copy_pad = pad_image(img_rgb, pad_sz, mode='copy')
    reflect_pad = pad_image(img_rgb, pad_sz, mode='reflect')

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    axes[0].imshow(img_rgb)
    axes[0].set_title('Original')
    axes[0].axis('off')

    axes[1].imshow(copy_pad)
    axes[1].set_title('Copy Edge Padding')
    axes[1].axis('off')

    axes[2].imshow(reflect_pad)
    axes[2].set_title('Reflect Across Edge Padding')
    axes[2].axis('off')

    for ax in [axes[1], axes[2]]:
        rect = patches.Rectangle(
            (pad_sz, pad_sz),
            img_rgb.shape[1],
            img_rgb.shape[0],
            fill=False, edgecolor='orange', linewidth=2
        )
        ax.add_patch(rect)

    plt.tight_layout()
    plt.savefig('task4_padding_compare.png', dpi=150)
    plt.show()