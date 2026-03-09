import supervision as sv
import cv2
from roboflow import Roboflow
import numpy as np
import os

os.makedirs("detected_frames", exist_ok=True)

rf = Roboflow(api_key="cl3sdxRmaoryrOYvgK8z")
project = rf.workspace("prakritis-workspace").project("poledetection-fy24y")
model = project.version(3).model

tracker = sv.ByteTrack()
box_annotator = sv.BoxAnnotator()
label_annotator = sv.LabelAnnotator()
mask_annotator = sv.MaskAnnotator()  # for segmentation masks

cap = cv2.VideoCapture("drone_data/drone_10/inputs/DJI_20251113095503_0070_D.mp4")

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
out = cv2.VideoWriter("output.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

frame_idx = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    if frame_idx % 1000 != 0:
        out.write(frame)
        frame_idx += 1
        continue

    temp_path = "/tmp/temp_frame.jpg"
    cv2.imwrite(temp_path, frame)

    results = model.predict(temp_path, confidence=40).json()

    xyxy, confidences, class_ids, masks = [], [], [], []

    for pred in results["predictions"]:
        x, y, w, h = pred["x"], pred["y"], pred["width"], pred["height"]
        xyxy.append([x - w/2, y - h/2, x + w/2, y + h/2])
        confidences.append(pred["confidence"])
        class_ids.append(pred["class_id"])

        # Convert polygon points to binary mask
        if "points" in pred:
            pts = np.array([[p["x"], p["y"]] for p in pred["points"]], dtype=np.int32)
            mask = np.zeros((height, width), dtype=bool)
            cv2.fillPoly(mask.view(np.uint8), [pts], 1)
            masks.append(mask)

    if xyxy:
        detections = sv.Detections(
            xyxy=np.array(xyxy),
            confidence=np.array(confidences),
            class_id=np.array(class_ids),
            mask=np.array(masks) if masks else None
        )
    else:
        detections = sv.Detections.empty()

    detections = tracker.update_with_detections(detections)

    labels = [
        f"pole #{tid} ({conf:.2f})"
        for tid, conf in zip(detections.tracker_id, detections.confidence)
    ] if detections.tracker_id is not None else []

    # Draw mask first, then box on top
    annotated = mask_annotator.annotate(scene=frame.copy(), detections=detections)
    annotated = box_annotator.annotate(scene=annotated, detections=detections)
    annotated = label_annotator.annotate(scene=annotated, detections=detections, labels=labels)

    cv2.imwrite(f"detected_frames/frame_{frame_idx:06d}.jpg", annotated)
    out.write(annotated)

    print(f"Frame {frame_idx}/{total_frames}: {len(detections)} poles detected")
    for bbox, tid, cid in zip(detections.xyxy, 
                               detections.tracker_id if detections.tracker_id is not None else [],
                               detections.class_id if detections.class_id is not None else []):
        print(f"  Pole #{tid} | class_id: {cid} | bbox: {bbox.astype(int)}")

    frame_idx += 1

cap.release()
out.release()
print("Done!")