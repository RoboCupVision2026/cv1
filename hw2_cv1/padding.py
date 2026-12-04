from pathlib import Path
from PIL import Image,ImageDraw,ImageFont

def zero_pad(image:Image.Image,padding:int)->Image.Image:
    width,height=image.size
    result=Image.new("RGB",(width+2*padding,height+2*padding),(0,0,0))
    source,target=image.load(),result.load()
    for y in range(height):
        for x in range(width):
            target[x+padding,y+padding]=source[x,y]
    return result

def reflect_index(index:int,length:int)->int:
    period=2*(length-1)
    index%=period
    if index>=length:
        return period-index
    return index

def reflect_pad(image:Image.Image,padding:int)->Image.Image:
    width,height=image.size
    result=Image.new("RGB",(width+2*padding,height+2*padding))
    source,target=image.load(),result.load()
    x_indices=[reflect_index(x-padding,width) for x in range(result.width)]
    for y in range(result.height):
        source_y=reflect_index(y-padding,height)
        for x,source_x in enumerate(x_indices):
            target[x,y]=source[source_x,source_y]
    return result

def save_comparison(original:Image.Image,zero:Image.Image,reflected:Image.Image,output:Path)->None:
    images=(original,zero,reflected)
    font_path="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    label_font=ImageFont.truetype(font_path,size=16,index=2)
    labels=("原图","零填充","镜像填充")
    spacing=16
    column_width=zero.width
    label_height=max(label_font.getbbox(label,anchor="mt")[3] for label in labels)
    image_top=2*spacing+label_height
    canvas_width=len(images)*column_width+(len(images)+1)*spacing
    canvas_height=image_top+zero.height+spacing
    canvas=Image.new("RGB",(canvas_width,canvas_height),"white")
    draw=ImageDraw.Draw(canvas)
    for i,(image,label) in enumerate(zip(images,labels)):
        left=spacing+i*(column_width+spacing)
        center=left+column_width//2
        draw.text((center,spacing),label,font=label_font,fill="black",anchor="mt")
        x=left+(column_width-image.width)//2
        y=image_top+(zero.height-image.height)//2
        canvas.paste(image,(x,y))
    canvas.save(output)

def main()->None:
    padding=40
    output=Path(__file__).resolve().with_name("padding.png")
    with Image.open("/home/tianyi/下载/lena.jpg") as source:
        original=source.convert("RGB")
    zero=zero_pad(original,padding)
    reflected=reflect_pad(original,padding)
    save_comparison(original,zero,reflected,output)

if __name__=="__main__":
    main()