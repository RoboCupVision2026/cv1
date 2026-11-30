
import cv2
import numpy as np
import matplotlib.pyplot as plt


#零填充
def zero_padding(image,pad):
    h,w=image.shape[:2]
    if image.ndim==2:
        padded=np.zeros(
            (h+2*pad,w+2*pad),
            dtype=image.dtype
        )

        padded[pad:pad+h,pad:pad+w]=image
    else:
        channels=image.shape[2]

        padded=np.zeros(
            (h+2*pad,w+2*pad,channels),
            dtype=image.dtype
        )
        padded[pad:pad+h,pad:pad+w,:]=image
    return padded


#边界复制填充
def replicate_padding(image,pad):
    h, w = image.shape[:2]
    if image.ndim==2:
        padded=np.zeros(
            (h+2*pad,w+2*pad),
            dtype=image.dtype
        )
    else:
        channels=image.shape[2]
        padded=np.zeros(
            (h+2*pad,w+2*pad,channels),
            dtype=image.dtype
        )

    for y in range(h+2*pad):
        for x in range(w+2*pad):
            src_y=min(max(y-pad,0),h-1)
            src_x=min(max(x-pad,0),w-1)
            padded[y,x]=image[src_y,src_x]
    return padded


#读图片
image=cv2.imread("test.jpg")
if image is None:
    raise FileNotFoundError("找不到 test.jpg")

#转为灰度图，好观察
image=cv2.cvtColor(
    image, cv2.COLOR_BGR2GRAY
)

#取一块较小区域
image=image[50:130,50:130]
pad=20

zero_result=zero_padding(image,pad)
replicate_result=replicate_padding(
    image,pad
)

fig,axes=plt.subplots(
    1,3,figsize=(15,5)
)

axes[0].imshow(image,cmap="gray")
axes[0].set_title("Original Image")

axes[1].imshow(zero_result,cmap="gray")
axes[1].set_title("Zero Padding")

axes[2].imshow(replicate_result,cmap="gray")
axes[2].set_title("Replication Padding")

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.subplots_adjust(top=0.85)
plt.savefig("padding_comparison.png",dpi=200)
plt.show()
