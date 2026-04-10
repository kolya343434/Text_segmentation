from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


def create_monochrome_quote(output_path: Path) -> Path:
    text_lines = [
        "Слова, что остаются",
        "в каждом прикосновении",
        "переписывают судьбу."
    ]

    font_path = Path(r"C:\Windows\Fonts\Arial.ttf")
    font = ImageFont.truetype(str(font_path), 64)

    line_height = font.getbbox("например")[3] - font.getbbox("например")[1]
    canvas_width = 900
    canvas_height = (line_height + 20) * len(text_lines) + 40
    image = Image.new("L", (canvas_width, canvas_height), color=255)
    draw = ImageDraw.Draw(image)

    y_offset = 20
    for line in text_lines:
        bbox_line = font.getbbox(line)
        line_width = bbox_line[2] - bbox_line[0]
        x = (canvas_width - line_width) // 2
        draw.text((x, y_offset), line, fill=0, font=font)
        y_offset += line_height + 20

    threshold = image.point(lambda p: 0 if p < 128 else 255)
    bbox = threshold.getbbox()
    cropped = threshold.crop(bbox).convert("1")
    cropped.save(output_path, format="BMP")
    return output_path


if (__name__ == "__main__"):
    output = Path(__file__).resolve().parents[1] / "assets" / "sample_text.bmp"
    output.parent.mkdir(parents=True, exist_ok=True)
    created = create_monochrome_quote(output)
    print(f"Sample image saved to {created}")
