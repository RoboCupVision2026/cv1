"""生成一张自己画的测试图，省得从网上下图片。"""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

BASE_DIR = Path(__file__).resolve().parent
IMAGE_PATH = BASE_DIR / "test_image.png"


def make_test_image(path=IMAGE_PATH):
    width, height = 640, 480
    horizon = 300

    # 先铺一层天空和草地的渐变
    yy = np.arange(height, dtype=np.float32)[:, None, None]
    sky_t = np.clip(yy[:horizon] / horizon, 0, 1)
    sky_top = np.array([28, 40, 105], dtype=np.float32)
    sky_bottom = np.array([248, 160, 105], dtype=np.float32)
    sky = (1 - sky_t) * sky_top + sky_t * sky_bottom

    xx = np.linspace(0, 1, width, dtype=np.float32)[None, :, None]
    sky = sky + (xx - 0.5) * np.array([25, 15, -15], dtype=np.float32)

    ground_t = np.clip((yy[horizon:] - horizon) / (height - horizon), 0, 1)
    ground_near = np.array([95, 130, 55], dtype=np.float32)
    ground_far = np.array([25, 48, 28], dtype=np.float32)
    ground = (1 - ground_t) * ground_near + ground_t * ground_far
    ground = ground + (xx - 0.5) * np.array([15, 20, 5], dtype=np.float32)

    canvas = np.empty((height, width, 3), dtype=np.float32)
    canvas[:horizon] = sky
    canvas[horizon:] = ground
    image = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(image)

    # 太阳和两座山
    draw.ellipse((468, 62, 562, 156), fill=(255, 232, 170))
    draw.ellipse((448, 42, 582, 176), outline=(255, 205, 145), width=2)
    draw.polygon([(0, horizon), (110, 168), (225, horizon)], fill=(67, 72, 120))
    draw.polygon([(82, 200), (110, 168), (135, 200), (120, 207),
                  (110, 193), (98, 209)], fill=(238, 239, 246))
    draw.polygon([(150, horizon), (320, 115), (485, horizon)], fill=(49, 54, 98))
    draw.polygon([(273, 160), (320, 115), (367, 160), (345, 170),
                  (321, 151), (300, 171)], fill=(242, 242, 248))

    # 小房子
    draw.rectangle((252, 338, 356, 398), fill=(222, 202, 169))
    draw.polygon([(236, 338), (304, 294), (372, 338)], fill=(145, 51, 48))
    draw.rectangle((279, 360, 311, 398), fill=(82, 49, 38))
    draw.rectangle((258, 350, 274, 366), fill=(255, 224, 130))
    draw.rectangle((334, 350, 350, 366), fill=(255, 224, 130))
    draw.line((252, 375, 356, 375), fill=(170, 143, 113), width=2)

    # 两棵树
    draw.rectangle((63, 335, 76, 400), fill=(79, 52, 38))
    draw.ellipse((32, 272, 106, 347), fill=(38, 92, 48))
    draw.ellipse((52, 246, 120, 320), fill=(47, 112, 55))
    draw.rectangle((568, 328, 581, 402), fill=(79, 52, 38))
    draw.ellipse((536, 258, 610, 335), fill=(38, 92, 48))
    draw.ellipse((557, 231, 629, 306), fill=(47, 112, 55))

    # 篱笆和草地上的细线，让图里有一些高频细节
    draw.line((0, 430, width, 430), fill=(235, 229, 207), width=2)
    for x in range(10, width, 34):
        draw.line((x, 412, x, 457), fill=(235, 229, 207), width=3)

    rng = np.random.default_rng(7)
    for _ in range(320):
        x = int(rng.integers(0, width))
        y = int(rng.integers(405, height))
        length = int(rng.integers(4, 14))
        color = (int(rng.integers(35, 95)), int(rng.integers(70, 135)),
                 int(rng.integers(25, 70)))
        draw.line((x, y, x + int(rng.integers(-3, 4)), y - length),
                  fill=color, width=1)

    # 加一点噪声，不要看起来像纯色块
    array = np.asarray(image).astype(np.int16)
    noise = rng.normal(0, 4, size=array.shape)
    array = np.clip(array + noise, 0, 255).astype(np.uint8)
    Image.fromarray(array).save(path)
    print(f"测试图已生成: {path}")


if __name__ == "__main__":
    make_test_image()
