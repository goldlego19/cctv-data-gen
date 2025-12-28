"""
Generate accident candidate frames & union boxes using YOLO + DeepSORT.
Use this to semi-automate labeling before human review.

pip install ultralytics deep-sort-realtime opencv-python numpy
"""

import os, json
from pathlib import Path
import cv2
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

def iou(b1, b2):
    x1,y1,w1,h1 = b1
    x2,y2,w2,h2 = b2
    xa = max(x1,x2); ya = max(y1,y2)
    xb = min(x1+w1,x2+w1); yb = min(y1+h1,y2+h1)
    inter = max(0, xb-xa) * max(0, yb-ya)
    union = w1*h1 + w2*h2 - inter
    return inter/union if union>0 else 0.0

def union_box(b1,b2):
    x1,y1,w1,h1=b1; x2,y2,w2,h2=b2
    xa=min(x1,x2); ya=min(y1,y2)
    xb=max(x1+w1,x2+w2); yb=max(y1+h1,y2+h1)
    return [xa,ya,xb-xa,yb-ya]

def detect_candidates(frames_dir, out_json, yolo_model="yolov8n.pt", iou_thr=0.35, min_frames_contact=3):
    model = YOLO(yolo_model)
    tracker = DeepSort(max_age=10)
    img_paths = sorted(list(Path(frames_dir).glob("*.jpg")))
    tracks_history = {}
    candidates = []
    prev_centers = {}
    for i, ip in enumerate(img_paths):
        img = cv2.imread(str(ip))
        res = model.predict(img, imgsz=640, conf=0.25, verbose=False)[0]
        dets = []
        for b in res.boxes:
            cls = int(b.cls.item())
            if cls in (1,2,3,5,7):  # bicycle, car, motorcycle, bus, truck
                x1,y1,x2,y2 = b.xyxy[0].tolist()
                dets.append(([x1,y1,x2-x1,y2-y1], b.conf.item(), cls))
        outputs = tracker.update_tracks([(d[0], d[1], None) for d in dets], frame=img)
        frame_tracks = []
        for t in outputs:
            if not t.is_confirmed(): continue
            tid = t.track_id
            x1,y1,x2,y2 = t.to_ltrb()
            bbox=[x1,y1,x2-x1,y2-y1]
            frame_tracks.append((tid,bbox))
            tracks_history.setdefault(tid, []).append((i,bbox))
        for a in range(len(frame_tracks)):
            for b in range(a+1,len(frame_tracks)):
                _, bb1 = frame_tracks[a]
                _, bb2 = frame_tracks[b]
                if iou(bb1,bb2) >= iou_thr:
                    recent1 = [f for f,_ in tracks_history.get(frame_tracks[a][0], [])[-min_frames_contact:]]
                    recent2 = [f for f,_ in tracks_history.get(frame_tracks[b][0], [])[-min_frames_contact:]]
                    if len(recent1)==min_frames_contact and len(recent2)==min_frames_contact and recent1[-1]==i and recent2[-1]==i:
                        candidates.append({"frame": i, "union_bbox": union_box(bb1,bb2)})
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    json.dump({"frames_dir": str(frames_dir), "candidates": candidates}, open(out_json, "w"), indent=2)
    print(f"[ok] candidates: {len(candidates)} → {out_json}")

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames_dir", required=True)
    ap.add_argument("--out_json", default="annotations/candidates.json")
    ap.add_argument("--yolo_model", default="yolov8n.pt")
    args = ap.parse_args()
    detect_candidates(args.frames_dir, args.out_json, args.yolo_model)