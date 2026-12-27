from PIL import Image, ImageDraw, ImageFont

# ✅ 你只要改這裡：6 個 bay 的固定框座標（left, top, right, bottom）
# 座標是以「原始 traffic frame」像素為準
BAYS = {
    1: ( 60,  30, 260, 300),  # top-left
    2: (330,  30, 530, 300),  # top-middle
    3: (600,  30, 800, 300),  # top-right
    4: ( 60, 370, 260, 645),  # bottom-left
    5: (330, 370, 530, 645),  # bottom-middle
    6: (600, 370, 800, 645),  # bottom-right
}

def annotate(frame_path: str, out_path: str):
    img = Image.open(frame_path).convert("RGB")
    draw = ImageDraw.Draw(img)

    # 字體：Windows 通常有 Arial；沒有就用預設
    try:
        font = ImageFont.truetype("arial.ttf", 28)
    except:
        font = ImageFont.load_default()

    for bay_id, (l, t, r, b) in BAYS.items():
        # 綠框（加粗）
        for w in range(3):
            draw.rectangle([l-w, t-w, r+w, b+w], outline=(0, 255, 0))

        # 標號（放左上角）
        label = f"{bay_id}"
        draw.rectangle([l, t, l+40, t+40], fill=(0, 255, 0))
        draw.text((l+12, t+6), label, fill=(0, 0, 0), font=font)

    img.save(out_path)
    return out_path

if __name__ == "__main__":
    annotate(
        frame_path="oht_experiments/images/frame_0004.png",
        out_path="oht_experiments/images/frame_0004_bays.png",
    )
