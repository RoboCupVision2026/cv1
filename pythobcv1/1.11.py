import numpy as np
import cv2
import matplotlib.pyplot as plt
def my_gaussian_kernel(size,sigma):
    if size%2==0:
        raise ValueError("Size must be odd.")
    ax = np.linspace(-(size-1)/2.,(size-1)/2.,size)
    xx,yy=np.meshgrid(ax,ax)
    kernel=np.exp(-(xx**2+yy**2)/(2.*sigma**2))
    return kernel/np.sum(kernel)
params=[(3,0.5),(5,1.0),(7,2.0)]
plt.figure(figsize=(10,4))
for i, (size,sigma) in enumerate(params):
    my_k=my_gaussian_kernel(size,sigma)
    cv_k=cv2.getGaussianKernel(size,sigma)
    cv_k_2d=np.outer(cv_k,cv_k)
    plt.subplot(2,3,i+1)
    plt.imshow(my_k,cmap='gray')
    plt.title(f'My Kernel {size}x{size},sigma={sigma}')   
    plt.subplot(2,3,i+4)
    plt.imshow(cv_k_2d,cmap='gray')
    plt.title(f'OpenCV {size}x{size},sigma={sigma}')
img=cv2.imread('test.jpg',cv2.IMREAD_GRAYSCALE)
if img.shape[0]>300 or img.shape[1]>300:
    img=cv2.resize(img,(300,int(300*img.shape[0]/img.shape[1])))
def my_padding(img,pad_size,mode='zero'):
    h,w=img.shape
    padded_img=np.zeros((h+2*pad_size,w+2*pad_size),dtype=img.dtype)
    padded_img[pad_size:-pad_size,pad_size:-pad_size]=img
    if mode=='edge':
        padded_img[:pad_size, pad_size:-pad_size] = img[:1, :]
        padded_img[-pad_size:, pad_size:-pad_size] = img[-1:, :]
        padded_img[:, :pad_size] = padded_img[:, pad_size:pad_size+1]
        padded_img[:, -pad_size:] = padded_img[:, -pad_size-1:-pad_size]
        
    return padded_img
def my_filter2D(img,kernel):
    k_size=kernel.shape[0]
    pad=k_size//2
    padded_img=my_padding(img, pad, mode='zero') 
    h, w = img.shape
    output=np.zeros((h,w),dtype=np.float32)
    for i in range(h):
        for j in range(w):
            window=padded_img[i:i+k_size,j:j+k_size]
            output[i,j]=np.sum(window*kernel)
    output = np.clip(output, 0, 255).astype(np.uint8)
    return output
my_kernel_5 = my_gaussian_kernel(5, 1.0)
blurred_img = my_filter2D(img, my_kernel_5)
print("滤波完成")
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(img, cmap='gray')
plt.title('Original Image')

plt.subplot(1, 2, 2)
plt.imshow(blurred_img, cmap='gray')
plt.title('My Handmade Blur')

plt.tight_layout()
plt.show()
