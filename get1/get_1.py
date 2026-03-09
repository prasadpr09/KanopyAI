import supervision as sv
import cv2
from roboflow import Roboflow
import numpy as np
import os

os.makedirs("detected_frames", exist_ok=True)

# Load model
rf = Roboflow(api_key="cl3sdxRmaoryrOYvgK8z")
project = rf.workspace("prakritis-workspace").project("poledetection-fy24y")
model = project.version(3).model

cap = cv2.VideoCapture("drone_data/drone_10/inputs/DJI_20251113095503_0070_D.mp4")
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
height_frame = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
width_frame = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

temp_path = "/tmp/temp_frame.jpg"
INTERVAL = 500  # process every 100th frame

# Tilt functions
def get_mask_midline(mask, bbox):
    x1, y1, x2, y2 = bbox.astype(int)
    points = []
    for row in range(y1, y2, 5):
        cols = np.where(mask[row, x1:x2])[0]
        if len(cols) > 0:
            mid_col = int(np.mean(cols)) + x1
            points.append((mid_col, row))
    return np.array(points)

def fit_line(points):
    if len(points) < 2:
        return None
    [vx, vy, x0, y0] = cv2.fitLine(points.astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01)
    return float(vx), float(vy), float(x0), float(y0)

def get_angle_between_lines(vx1, vy1, vx2, vy2):
    cos_angle = abs(vx1*vx2 + vy1*vy2)
    cos_angle = np.clip(cos_angle, -1, 1)
    return np.degrees(np.arccos(cos_angle))

def compute_tilt(mask, bbox, frame):
    x1, y1, x2, y2 = bbox.astype(int)
    bbox_vx, bbox_vy = 0, 1

    mask_points = get_mask_midline(mask, bbox)
    if len(mask_points) < 2:
        return None, frame

    result = fit_line(mask_points)
    if result is None:
        return None, frame
    vx, vy, x0, y0 = result

    tilt_angle = get_angle_between_lines(vx, vy, bbox_vx, bbox_vy)

    # Draw bbox midline (green)
    cv2.line(frame, ((x1+x2)//2, y1), ((x1+x2)//2, y2), (0, 255, 0), 2)

    # Draw mask midline (red)
    scale = (y2 - y1) // 2
    pt1 = (int(x0 - vx * scale), int(y0 - vy * scale))
    pt2 = (int(x0 + vx * scale), int(y0 + vy * scale))
    cv2.line(frame, pt1, pt2, (0, 0, 255), 2)

    cv2.putText(frame, f"Tilt: {tilt_angle:.1f} deg",
                (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (255, 255, 0), 2)

    return tilt_angle, frame

mask_annotator = sv.MaskAnnotator()
box_annotator = sv.BoxAnnotator()
label_annotator = sv.LabelAnnotator()

for frame_idx in range(0, total_frames, INTERVAL):
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    if not ret:
        continue

    cv2.imwrite(temp_path, frame)
    results = model.predict(temp_path, confidence=40).json()

    if len(results["predictions"]) == 0:
        print(f"Frame {frame_idx}/{total_frames}: no detections")
        continue

    xyxy, confidences, class_ids, masks = [], [], [], []

    for pred in results["predictions"]:
        x, y, w, h = pred["x"], pred["y"], pred["width"], pred["height"]
        xyxy.append([x - w/2, y - h/2, x + w/2, y + h/2])
        confidences.append(pred["confidence"])
        class_ids.append(pred["class_id"])

        if "points" in pred:
            pts = np.array([[p["x"], p["y"]] for p in pred["points"]], dtype=np.int32)
            mask = np.zeros((height_frame, width_frame), dtype=bool)
            cv2.fillPoly(mask.view(np.uint8), [pts], 1)
            masks.append(mask)

    detections = sv.Detections(
        xyxy=np.array(xyxy),
        confidence=np.array(confidences),
        class_id=np.array(class_ids),
        mask=np.array(masks) if masks else None
    )

    annotated = mask_annotator.annotate(scene=frame.copy(), detections=detections)
    annotated = box_annotator.annotate(scene=annotated, detections=detections)

    print(f"Frame {frame_idx}/{total_frames}: {len(detections)} poles detected")

    for i, (bbox, mask) in enumerate(zip(detections.xyxy, detections.mask)):
        tilt, annotated = compute_tilt(mask, bbox, annotated)
        pixel_height = int(bbox[3] - bbox[1])
        rel_height = round(pixel_height / height_frame, 3)
        print(f"  Detection {i} | class_id: {class_ids[i]} | tilt: {tilt:.1f} deg | pixel_height: {pixel_height} | rel_height: {rel_height}")

    cv2.imwrite(f"detected_frames/frame_{frame_idx:06d}.jpg", annotated)

cap.release()
print("Done!")