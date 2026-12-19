import math
import pathlib
import numpy
import PIL
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def gaussian_kernel(size,sigma):
    radius=size//2
    kernel=numpy.zeros((size,size),dtype=numpy.float64)
    for row in range(size):
        y=(row-radius)/sigma
        for col in range(size):
            x=(col-radius)/sigma
            kernel[row,col]=math.exp(-0.5*(x*x+y*y))
    return kernel/kernel.sum()

def guassian_blur(gray,kernel):
    height,width = gray.shape
    size=kernel.shape[0]
    radius=size//2
    padded=numpy.pad(gray,radius,mode='edge')
    result=numpy.zeros((height,width),dtype=numpy.float64)
    for row in range(height):
        for col in range(width):
            region=padded[row:row+size,col:col+size]
            result[row,col]=numpy.sum(region*kernel)
    return numpy.clip(numpy.rint(result),0,255).astype(numpy.uint8)

FOLDER=pathlib.Path(__file__).resolve().parent
PHOTO=FOLDER/'input.jpg'
cases=[(3,0.8),(5,1.5),(7,2.0)]
with PIL.Image.open(PHOTO) as photo:
    image=PIL.ImageOps.exif_transpose(photo).convert('L')
gray=numpy.asarray(image)
image.save(FOLDER/'original_version.png')
pictures=[('origin',gray)]
for size,sigma in cases:
    kernel=gaussian_kernel(size,sigma)
    blur=guassian_blur(gray,kernel)
    PIL.Image.fromarray(blur).save(FOLDER/f'blur_{size}_sigma_{sigma}.png')
    pictures.append((f'{size}*{size} sigma={sigma}',blur))
fig,axes=plt.subplots(2,2,figsize=(8,8),layout='constrained')
for ax,(title,picture) in zip(axes.flat,pictures):
    ax.imshow(picture,cmap='gray',vmin=0,vmax=255,interpolation='nearest')
    ax.set_title(title)
output=FOLDER/'comparison_blur.png'
fig.savefig(output, dpi=160)
plt.close(fig)
print('对比图已保存:', output)
