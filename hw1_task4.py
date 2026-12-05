import numpy
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

def gaussian_kernel(size , sigma):
    ax = numpy.linspace(-(size // 2) , size // 2 , size)
    xx, yy = numpy.meshgrid(ax , ax)
    k = numpy.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
    return k / k.sum()

def manual_conv2d(img , kernel , padding='zero'):
    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2
    if padding == 'reflect':
        pad = numpy.pad(img , ((ph , ph) , (pw , pw)) , mode='reflect')
    elif padding == 'zero':
        pad = numpy.pad(img , ((ph , ph) , (pw , pw)) , mode='constant' , constant_values=0)
    else:
        raise ValueError('padding only zero or reflect')
    h, w = img.shape
    out = numpy.zeros_like(img, dtype=float)
    for i in range(h):
        for j in range(w):
            region = pad[i:i + kh, j:j + kw]
            out[i, j] = numpy.sum(region * kernel)
    return numpy.clip(out , 0, 255).astype(numpy.uint8)

img = numpy.array(Image.open('task.jpeg').convert('L') , dtype=float)

k = gaussian_kernel(21 , 6.0)
res_zero = manual_conv2d(img , k , padding='zero')
res_reflect = manual_conv2d(img , k , padding='reflect')
results = [img.astype(numpy.uint8) , res_zero , res_reflect]
titles = ['Original' , 'Zero Padding' , 'Reflect Padding']
    
fig, axes = plt.subplots(1 , 3 , figsize=(12 , 4))
for ax, res, title in zip(axes , results , titles):
    ax.imshow(res , cmap='gray')
    ax.axis('off')
    ax.set_title(title)

plt.savefig('task4.png')