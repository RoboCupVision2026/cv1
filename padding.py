import pathlib
import numpy
import PIL
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

FOLDER=pathlib.Path(__file__).resolve().parent

def zero_padding(gray,p):
    h,w=gray.shape
    result=numpy.zeros((h+2*p,w+2*p),dtype=gray.dtype)
    result[p:p+h,p:p+w]=gray
    return result

def edge_padding(gray,p):
    h,w=gray.shape
    result=numpy.zeros((h+2*p,w+2*p),dtype=gray.dtype)
    for row in range(h+2*p):
        new_row=min(max(row-p,0),h-1)
        for col in range(w+2*p):
            new_col=min(max(col-p,0),w-1)
            result[row,col]=gray[new_row,new_col]
    return result

PHOTO=FOLDER/"input.jpg"
p=50
with PIL.Image.open(PHOTO) as photo:
    gray=numpy.asarray(PIL.ImageOps.exif_transpose(photo).convert('L'))
    zero=zero_padding(gray,p)
    edge=edge_padding(gray,p)
    PIL.Image.fromarray(zero).save(FOLDER/'zero.png')
    PIL.Image.fromarray(edge).save(FOLDER/'edge.png')
h,w=gray.shape
fig,axes=plt.subplots(1,3,figsize=(12,5),layout='constrained')
pictures = [('Original',gray,p),('Zero',zero,0),('Edge',edge,0)]
for ax,(title,picture,offset)in zip(axes,pictures):
    rows,cols=picture.shape
    ax.imshow(picture,cmap='gray',vmin=0,vmax=255,interpolation='nearest',extent=(offset,offset+cols,offset+rows,offset))
    ax.set_xlim(0,w+2*p)
    ax.set_ylim(h+2*p,0)
    ax.set_title(f'{title} | {cols}*{rows}')
    fig.savefig(FOLDER/'comparison_padding.png',dpi=160)
    print('对比图已保存：',FOLDER/'comparison_padding.png')
