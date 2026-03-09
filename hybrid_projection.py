import numpy as np
import cv2
from roboflow import Roboflow
import open3d as o3d
import glob
import os
import supervision as sv

os.makedirs("detected_frames", exist_ok=True)

# Load camera params
poses      = np.load('/home/praks/drone/mast3r_outputs_drone10/camera_poses.npy')
focals     = np.load('/home/praks/drone/mast3r_outputs_drone10/focals.npy')
pp         = np.load('/home/praks/drone/mast3r_outputs_drone10/principal_points.npy')
depth_maps = np.load('/home/praks/drone/mast3r_outputs_drone10/depth_maps.npy')  # (10, 288, 512)

print(f"Depth maps shape: {depth_maps.shape}")
print(f"Depth range: {depth_maps.min():.3f} - {depth_maps.max():.3f}")

# Load keyframes — same order as fed to MASt3R
keyframe_paths = sorted(glob.glob('/home/praks/drone/keyframes_small/*.jpg'))
keyframe_paths = keyframe_paths[:len(poses)]

print(f"Frames: {len(keyframe_paths)}")
print(f"Poses:  {poses.shape}")

# Load detection model
rf = Roboflow(api_key="cl3sdxRmaoryrOYvgK8z")
project = rf.workspace("prakritis-workspace").project("poledetection-fy24y")
det_model = project.version(3).model

# Annotators
box_annotator   = sv.BoxAnnotator()
mask_annotator  = sv.MaskAnnotator()
label_annotator = sv.LabelAnnotator()

def build_intrinsic(focal, cx, cy):
    return np.array([
        [focal, 0,     cx],
        [0,     focal, cy],
        [0,     0,     1 ]
    ], dtype=np.float64)

def get_depth_at_pixel(depth_map, u, v, depth_h, depth_w, frame_w, frame_h):
    """Sample depth map at pixel (u,v) — frame and depth map are same resolution now"""
    u_d = np.clip(int(u), 0, depth_w - 1)
    v_d = np.clip(int(v), 0, depth_h - 1)
    return float(depth_map[v_d, u_d])

def unproject_point(u, v, depth, K, pose):
    """Unproject 2D pixel (u,v) with real depth into 3D world coordinates"""
    fx, fy = K[0,0], K[1,1]
    cx, cy = K[0,2], K[1,2]
    x_cam = (u - cx) / fx
    y_cam = (v - cy) / fy
    p_cam = np.array([x_cam * depth, y_cam * depth, depth, 1.0])
    p_world = pose @ p_cam
    return p_world[:3]


def estimate_world_up(poses):
    """
    In MASt3R's world frame, the camera Y axis points downward in image space.
    The world 'up' direction = negative Y column of the rotation matrix,
    averaged across all frames for stability.
    """
    up_vectors = []
    for pose in poses:
        R = pose[:3, :3]          # rotation part of 4x4 pose matrix
        # Camera Y axis in world coords = second column of R
        # Image Y goes downward, so world up = -R[:,1]
        cam_y_world = R[:, 1]
        up_vectors.append(-cam_y_world)
    world_up = np.mean(up_vectors, axis=0)
    return world_up / np.linalg.norm(world_up)

world_up = estimate_world_up(poses)  # call this ONCE before the loop

# Collect 3D pole points
all_pole_points_3d = []
pole_top_bot_pairs = []
pole_measurements  = []

temp_path = "/tmp/temp_frame.jpg"
depth_h, depth_w = depth_maps.shape[1], depth_maps.shape[2]

for i, (frame_path, pose, focal, ppoint, depth_map) in enumerate(
        zip(keyframe_paths, poses, focals, pp, depth_maps)):

    print(f"\nProcessing frame {i}: {os.path.basename(frame_path)}")

    frame = cv2.imread(frame_path)
    if frame is None:
        print(f"  Could not read frame")
        continue

    # Resize to match MASt3R depth map resolution (512x288)
    TARGET_W, TARGET_H = 512, 288
    frame_resized = cv2.resize(frame, (TARGET_W, TARGET_H))
    h, w = TARGET_H, TARGET_W
    K = build_intrinsic(focal[0], ppoint[0], ppoint[1])

    # Run detection on resized frame — matches depth map coords exactly
    cv2.imwrite(temp_path, frame_resized)
    results = det_model.predict(temp_path, confidence=40).json()

    if not results["predictions"]:
        print(f"  No detections")
        cv2.putText(frame_resized, "No detections", (30, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0,0,255), 3)
        cv2.imwrite(f"detected_frames/frame_{i:03d}.jpg", frame_resized)
        continue

    # Parse detections for supervision
    xyxy, confidences, class_ids, masks = [], [], [], []
    for pred in results["predictions"]:
        x, y, pw, ph = pred["x"], pred["y"], pred["width"], pred["height"]
        xyxy.append([x - pw/2, y - ph/2, x + pw/2, y + ph/2])
        confidences.append(pred["confidence"])
        class_ids.append(pred["class_id"])
        if "points" in pred and len(pred["points"]) > 5:
            pts = np.array([[p["x"], p["y"]] for p in pred["points"]], dtype=np.int32)
            mask = np.zeros((h, w), dtype=bool)
            cv2.fillPoly(mask.view(np.uint8), [pts], 1)
            masks.append(mask)

    detections = sv.Detections(
        xyxy=np.array(xyxy),
        confidence=np.array(confidences),
        class_id=np.array(class_ids),
        mask=np.array(masks) if masks else None
    )

    annotated = frame_resized.copy()
    if detections.mask is not None:
        annotated = mask_annotator.annotate(scene=annotated, detections=detections)
    annotated = box_annotator.annotate(scene=annotated, detections=detections)

    # Process each detection
    for pred in results["predictions"]:
        x, y, pw, ph = pred["x"], pred["y"], pred["width"], pred["height"]
        x1, y1 = int(x - pw/2), int(y - ph/2)
        x2, y2 = int(x + pw/2), int(y + ph/2)
        class_name = pred["class"]

        # Get mask points
        if "points" in pred and len(pred["points"]) > 5:
            mask_pts = np.array([[p["x"], p["y"]] for p in pred["points"]])
        else:
            mask_pts = np.array(
                [[x1, yy] for yy in range(y1, y2, 5)] +
                [[x2, yy] for yy in range(y1, y2, 5)]
            )

        # Top and bottom pixel of pole
        top_u = int(np.mean(mask_pts[mask_pts[:,1] == mask_pts[:,1].min(), 0]))
        top_v = int(mask_pts[:,1].min())
        bot_u = int(np.mean(mask_pts[mask_pts[:,1] == mask_pts[:,1].max(), 0]))
        bot_v = int(mask_pts[:,1].max())

        # Get REAL depth from MASt3R depth map at top and bottom pixels
        # Frame is now same resolution as depth map — no rescaling needed
        top_depth = get_depth_at_pixel(depth_map, top_u, top_v, depth_h, depth_w, w, h)
        bot_depth = get_depth_at_pixel(depth_map, bot_u, bot_v, depth_h, depth_w, w, h)

        print(f"  {class_name} | top_depth={top_depth:.2f} | bot_depth={bot_depth:.2f}")

        # Unproject to 3D using real depth
        top_3d = unproject_point(top_u, top_v, top_depth, K, pose)
        bot_3d = unproject_point(bot_u, bot_v, bot_depth, K, pose)

        # Relative height
        rel_height = np.linalg.norm(top_3d - bot_3d)

        # Tilt from vertical
        pole_axis      = top_3d - bot_3d
        pole_axis_norm = pole_axis / (np.linalg.norm(pole_axis) + 1e-8)
        cos_angle      = np.dot(pole_axis_norm, world_up)
        tilt_deg       = float(np.degrees(np.arccos(np.clip(abs(cos_angle), 0, 1))))
        # tilt_dir       = "left" if pole_axis[0] < 0 else "right"

        #Project pole axis onto the horizontal plane (perpendicular to world_up)
        pole_horiz = pole_axis_norm - np.dot(pole_axis_norm, world_up) * world_up
        lean_mag   = np.linalg.norm(pole_horiz)

        if lean_mag > 0.01:                        # pole is actually leaning
            lean_dir = pole_horiz / lean_mag
            # Get camera right vector from first pose for left/right labelling
            cam_right = poses[0][:3, 0]
            tilt_dir  = "right" if np.dot(lean_dir, cam_right) > 0 else "left"
        else:
            tilt_dir = "vertical"


        print(f"    Top 3D:     {top_3d.round(3)}")
        print(f"    Bottom 3D:  {bot_3d.round(3)}")
        print(f"    Height:     {rel_height:.3f} units")
        print(f"    Tilt:       {tilt_deg:.2f}° {tilt_dir}")

        # Annotate frame
        cv2.putText(annotated, f"H:{rel_height:.2f} T:{tilt_deg:.1f}deg {tilt_dir}",
                    (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        mid_x = (x1 + x2) // 2
        cv2.line(annotated, (mid_x, y1), (mid_x, y2), (0, 255, 0), 2)
        cv2.line(annotated, (top_u, top_v), (bot_u, bot_v), (0, 0, 255), 2)

        # Sample 20 points along pole axis with interpolated depth
        for t in np.linspace(0, 1, 20):
            pu = int(top_u + t*(bot_u - top_u))
            pv = int(top_v + t*(bot_v - top_v))
            pd = top_depth + t*(bot_depth - top_depth)
            p3d = unproject_point(pu, pv, pd, K, pose)
            all_pole_points_3d.append(p3d)

        pole_top_bot_pairs.append((top_3d, bot_3d))
        pole_measurements.append({
            "frame": i,
            "class": class_name,
            "top_3d": top_3d,
            "bot_3d": bot_3d,
            "rel_height": rel_height,
            "tilt_deg": tilt_deg,
            "tilt_dir": tilt_dir
        })

    out_path = f"detected_frames/frame_{i:03d}.jpg"
    cv2.imwrite(out_path, annotated)
    print(f"  Saved {out_path}")

# Summary
print("\n===== SUMMARY =====")
for m in pole_measurements:
    print(f"Frame {m['frame']} | {m['class']} | height: {m['rel_height']:.3f} | tilt: {m['tilt_deg']:.2f}° {m['tilt_dir']}")

# Aggregate tilt per class (average across frames to reduce view-angle bias)
from collections import defaultdict
class_tilts   = defaultdict(list)
class_heights = defaultdict(list)
for m in pole_measurements:
    class_tilts[m['class']].append(m['tilt_deg'])
    class_heights[m['class']].append(m['rel_height'])

print("\n===== AGGREGATED (avg across frames) =====")
for cls in class_tilts:
    print(f"{cls}:")
    print(f"  Avg height: {np.mean(class_heights[cls]):.3f} units")
    print(f"  Avg tilt:   {np.mean(class_tilts[cls]):.2f}° (std: {np.std(class_tilts[cls]):.2f}°)")

# 3D Visualization
scene_pcd = o3d.io.read_point_cloud('/home/praks/drone/mast3r_outputs_3/reconstruction.ply')
geometries = [scene_pcd]

if all_pole_points_3d:
    pole_pcd = o3d.geometry.PointCloud()
    pole_pcd.points = o3d.utility.Vector3dVector(np.array(all_pole_points_3d))
    pole_pcd.paint_uniform_color([1, 0, 0])
    geometries.append(pole_pcd)

    for top_3d, bot_3d in pole_top_bot_pairs:
        margin = 0.1
        min_pt = np.minimum(top_3d, bot_3d) - margin
        max_pt = np.maximum(top_3d, bot_3d) + margin
        bbox_3d = o3d.geometry.AxisAlignedBoundingBox(min_bound=min_pt, max_bound=max_pt)
        bbox_3d.color = (1, 0, 0)
        geometries.append(bbox_3d)

        line_set = o3d.geometry.LineSet()
        line_set.points = o3d.utility.Vector3dVector([top_3d, bot_3d])
        line_set.lines  = o3d.utility.Vector2iVector([[0, 1]])
        line_set.colors = o3d.utility.Vector3dVector([[1, 0, 0]])
        geometries.append(line_set)

print(f"\nVisualizing {len(pole_top_bot_pairs)} pole detections in 3D scene...")
o3d.visualization.draw_geometries(
    geometries,
    window_name="Hybrid MASt3R + Detection",
    width=1280,
    height=720
)