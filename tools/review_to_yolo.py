"""
Convert reviewed boxes (after human validation) into YOLO detection labels.
Expected JSON:
[
  {"image_rel": "data/synth/episode_00000/images/000123.jpg",
   "img_w": 1280, "img_h": 720,
   "boxes": [{"bbox":[x,y,w,h], "class_id":0}]}
]
"""

import json, os
from pathlib import Path

def write_yolo(txt_path, boxes, img_w, img_h):
    with open(txt_path, "w") as f:
        for b in boxes:
            x,y,w,h = b["bbox"]
            cls = b.get("class_id", 0)
            xc = (x + w/2) / img_w
            yc = (y + h/2) / img_h
            wn = w / img_w
            hn = h / img_h
            f.write(f"{cls} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}\n")

def convert(review_json, labels_root):
    os.makedirs(labels_root, exist_ok=True)
    data = json.load(open(review_json))
    for item in data:
        stem = Path(item["image_rel"]).stem
        out_txt = Path(labels_root) / f"{stem}.txt"
        write_yolo(out_txt, item["boxes"], item["img_w"], item["img_h"])
    print(f"[ok] wrote labels to {labels_root}")

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--review_json", required=True)
    ap.add_argument("--labels_root", required=True)
    args = ap.parse_args()
    convert(args.review_json, args.labels_root)