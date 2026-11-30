"""Print sheets for the demo tags (US Letter, print at 100% / "Actual size").

  python -m glasses_memory.make_tags        -> anchors_150mm_id0-7.pdf, objects_100mm_id10-15.pdf

Size = outer edge of the black square. Leave the white margin around each tag when cutting
(>= 1.5 cm for object tags).
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

HERE = Path(__file__).resolve().parent
DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)


def tag_png(tag_id):
    img = cv2.aruco.generateImageMarker(DICT, tag_id, 800)
    ok, buf = cv2.imencode(".png", img)
    from io import BytesIO
    return ImageReader(BytesIO(buf.tobytes()))


def sheet(path, items, size_mm, per_page):
    W, H = letter
    c = canvas.Canvas(str(path), pagesize=letter)
    s = size_mm * mm
    for p in range(0, len(items), per_page):
        page = items[p:p + per_page]
        slot = H / len(page)
        for k, (tag_id, label) in enumerate(page):
            x = (W - s) / 2
            y = H - slot * (k + 1) + (slot - s) / 2
            c.drawImage(tag_png(tag_id), x, y, s, s)
            c.setFont("Helvetica", 9)
            c.drawCentredString(W / 2, y - 7 * mm, f"tag36h11 ID {tag_id}  |  {label}  |  black square = {size_mm} mm")
            c.setDash(2, 3); c.setLineWidth(0.3)
            m = 15 * mm
            c.rect(x - m, y - m, s + 2 * m, s + 2 * m)       # cut line, keeps a 15 mm white margin
            c.setDash()
        c.setFont("Helvetica", 7)
        c.drawString(10 * mm, 6 * mm, "Print at 100% (Actual size). Check the black square with a ruler. Cut on the dashed line.")
        c.showPage()
    c.save()
    print(f"wrote {path}")


def main(out_dir=HERE / "print"):
    out_dir = Path(out_dir); out_dir.mkdir(exist_ok=True)
    with open(HERE / "tag_map.json") as f:
        tm = json.load(f)
    anchors = [(int(k), f"anchor {v['place_id']} {'left' if int(k) % 2 == 0 else 'right'}") for k, v in sorted(tm["anchors"].items(), key=lambda x: int(x[0]))]
    objects = [(int(k), f"object {v}") for k, v in sorted(tm["objects"].items(), key=lambda x: int(x[0]))]
    sheet(out_dir / "anchors_150mm_id0-7.pdf", anchors, 150, 1)
    sheet(out_dir / "objects_100mm_id10-15.pdf", objects, 100, 1)


if __name__ == "__main__":
    main(*sys.argv[1:])
