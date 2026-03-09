import numpy as np
import cv2
from roboflow import Roboflow
import glob
import os
from collections import defaultdict

os.makedirs("detected_frames", exist_ok=True)

# ── Load MASt3R outputs ───────────────────────────────────────────────────────
poses      = np.load('/home/praks/drone/mast3r_outputs_3/camera_poses.npy')
focals     = np.load('/home/praks/drone/mast3r_outputs_3/focals.npy')
pp         = np.load('/home/praks/drone/mast3r_outputs_3/principal_points.npy')

keyframe_paths = sorted(glob.glob('/home/praks/drone/keyframes_small/*.jpg'))
keyframe_paths = keyframe_paths[:len(poses)]

# ── Load detection model ──────────────────────────────────────────────────────
rf = Roboflow(api_key="cl3sdxRmaoryrOYvgK8z")
project = rf.workspace("prakritis-workspace").project("poledetection-fy24y")
det_model = project.version(3).model

TARGET_W, TARGET_H = 512, 288
temp_path = "/tmp/temp_frame.jpg"

# ── Estimate world up from poses ──────────────────────────────────────────────
def estimate_world_up(poses):
    up_vectors = []
    for pose in poses:
        R = pose[:3, :3]
        up_vectors.append(-R[:, 1])   # negative camera Y = world up
    world_up = np.mean(up_vectors, axis=0)
    return world_up / np.linalg.norm(world_up)

world_up = estimate_world_up(poses)
print(f"Estimated world up: {world_up.round(3)}")

# ── Camera helpers ────────────────────────────────────────────────────────────
def build_K(focal, cx, cy):
    return np.array([
        [focal, 0,     cx],
        [0,     focal, cy],
        [0,     0,     1 ]
    ], dtype=np.float64)

def pixel_to_ray(u, v, K, pose):
    """
    Back-project pixel (u,v) into a unit ray in world space.
    Returns (origin C, direction ray_dir) both in world coords.
    """
    K_inv = np.linalg.inv(K)
    p_hom = np.array([u, v, 1.0])
    # Camera-space direction
    cam_dir = K_inv @ p_hom
    # Rotate to world space using R = pose[:3,:3]
    R = pose[:3, :3]
    ray_dir = R @ cam_dir
    ray_dir = ray_dir / np.linalg.norm(ray_dir)
    # Camera centre in world space = translation column of pose
    C = pose[:3, 3]
    return C, ray_dir

# ── Core triangulation ────────────────────────────────────────────────────────
def triangulate_rays(origins, directions):
    """
    Given N rays (each defined by origin + direction), find the single 3D point
    that minimises the sum of squared distances to all rays.

    Each ray contributes two equations from:
        minimise ||P - (C + t*d)||^2 perpendicular to d
    which expands to:
        (I - d*d^T) P = (I - d*d^T) C

    Stack all equations → solve with least squares.
    """
    A = []
    b = []
    for C, d in zip(origins, directions):
        # Projection matrix onto plane perpendicular to ray
        d = d / np.linalg.norm(d)
        proj = np.eye(3) - np.outer(d, d)   # (I - d*dT)
        A.append(proj)
        b.append(proj @ C)

    A = np.vstack(A)   # (3N, 3)
    b = np.hstack(b)   # (3N,)

    # Least squares solve: A @ P = b
    P, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    return P

# ── Per-pole residual (how well rays agree on the point) ─────────────────────
def reprojection_residual(P, origins, directions):
    """
    Average distance from point P to each ray.
    Low residual = rays agree well = reliable triangulation.
    """
    dists = []
    for C, d in zip(origins, directions):
        # Closest point on ray to P
        t = np.dot(P - C, d)
        closest = C + t * d
        dists.append(np.linalg.norm(P - closest))
    return float(np.mean(dists))

# ════════════════════════════════════════════════════════════════════════════
# PASS 1 — collect rays per pole across all frames
# ════════════════════════════════════════════════════════════════════════════
# pole_rays[pole_id] = {
#     'top_rays':  [(C, dir), ...],
#     'bot_rays':  [(C, dir), ...],
#     'class':     str
# }
#
# Pole identity: cluster detections by image-space bounding box centre.
# Two detections in different frames map to the same pole if their
# projected centres are within CLUSTER_PX pixels in the first frame
# they appear. Simple but works for linear corridor flights.

pole_rays   = defaultdict(lambda: {'top_rays': [], 'bot_rays': [], 'class': ''})
pole_pixels = {}   # pole_id -> (cx, cy) in normalised [0,1] coords for clustering

CLUSTER_DIST = 0.12   # normalised image distance threshold for same-pole matching

def find_or_create_pole(cx_norm, cy_norm, class_name):
    for pid, (px, py) in pole_pixels.items():
        if abs(cx_norm - px) < CLUSTER_DIST and abs(cy_norm - py) < CLUSTER_DIST:
            return pid
    new_id = len(pole_pixels)
    pole_pixels[new_id] = (cx_norm, cy_norm)
    pole_rays[new_id]['class'] = class_name
    return new_id

print("\n=== PASS 1: Collecting rays across frames ===")

for i, (frame_path, pose, focal, ppoint) in enumerate(
        zip(keyframe_paths, poses, focals, pp)):

    frame = cv2.imread(frame_path)
    if frame is None:
        continue

    frame_resized = cv2.resize(frame, (TARGET_W, TARGET_H))
    K = build_K(focal[0], ppoint[0], ppoint[1])

    cv2.imwrite(temp_path, frame_resized)
    results = det_model.predict(temp_path, confidence=40).json()

    if not results["predictions"]:
        print(f"  Frame {i}: no detections")
        continue

    for pred in results["predictions"]:
        x, y, pw, ph = pred["x"], pred["y"], pred["width"], pred["height"]
        x1 = int(x - pw/2); y1 = int(y - ph/2)
        x2 = int(x + pw/2); y2 = int(y + ph/2)
        class_name = pred["class"]

        # Normalised centre for clustering
        cx_norm = x / TARGET_W
        cy_norm = y / TARGET_H
        pole_id = find_or_create_pole(cx_norm, cy_norm, class_name)

        # Get mask points
        if "points" in pred and len(pred["points"]) > 5:
            mask_pts = np.array([[p["x"], p["y"]] for p in pred["points"]])
        else:
            mask_pts = np.array(
                [[x1, yy] for yy in range(y1, y2, 5)] +
                [[x2, yy] for yy in range(y1, y2, 5)]
            )

        # Top and bottom pixels
        top_u = float(np.mean(mask_pts[mask_pts[:,1] == mask_pts[:,1].min(), 0]))
        top_v = float(mask_pts[:,1].min())
        bot_u = float(np.mean(mask_pts[mask_pts[:,1] == mask_pts[:,1].max(), 0]))
        bot_v = float(mask_pts[:,1].max())

        # Build rays — no depth used here
        C_top, dir_top = pixel_to_ray(top_u, top_v, K, pose)
        C_bot, dir_bot = pixel_to_ray(bot_u, bot_v, K, pose)

        pole_rays[pole_id]['top_rays'].append((C_top, dir_top))
        pole_rays[pole_id]['bot_rays'].append((C_bot, dir_bot))

        print(f"  Frame {i} | pole {pole_id} ({class_name}) | "
              f"top=({top_u:.0f},{top_v:.0f}) bot=({bot_u:.0f},{bot_v:.0f})")

# ════════════════════════════════════════════════════════════════════════════
# PASS 2 — triangulate each pole's top and bottom
# ════════════════════════════════════════════════════════════════════════════
print("\n=== PASS 2: Triangulating poles ===")

results_final = []

for pole_id, data in pole_rays.items():
    top_rays = data['top_rays']
    bot_rays = data['bot_rays']
    class_name = data['class']

    # Need at least 2 rays to triangulate
    if len(top_rays) < 2 or len(bot_rays) < 2:
        print(f"  Pole {pole_id}: not enough rays ({len(top_rays)} top, "
              f"{len(bot_rays)} bot) — skipping")
        continue

    # Triangulate
    top_origins = [r[0] for r in top_rays]
    top_dirs    = [r[1] for r in top_rays]
    bot_origins = [r[0] for r in bot_rays]
    bot_dirs    = [r[1] for r in bot_rays]

    top_3d = triangulate_rays(top_origins, top_dirs)
    bot_3d = triangulate_rays(bot_origins, bot_dirs)

    # Residuals — quality indicator
    top_residual = reprojection_residual(top_3d, top_origins, top_dirs)
    bot_residual = reprojection_residual(bot_3d, bot_origins, bot_dirs)

    # Height
    rel_height = np.linalg.norm(top_3d - bot_3d)

    # Tilt using estimated world up — view-invariant
    pole_axis      = top_3d - bot_3d
    pole_axis_norm = pole_axis / (np.linalg.norm(pole_axis) + 1e-8)
    cos_angle      = np.dot(pole_axis_norm, world_up)
    tilt_deg       = float(np.degrees(np.arccos(np.clip(abs(cos_angle), 0, 1))))

    # Lean direction
    pole_horiz = pole_axis_norm - np.dot(pole_axis_norm, world_up) * world_up
    lean_mag   = np.linalg.norm(pole_horiz)
    if lean_mag > 0.01:
        lean_dir   = pole_horiz / lean_mag
        cam_right  = poses[0][:3, 0]
        tilt_dir   = "right" if np.dot(lean_dir, cam_right) > 0 else "left"
    else:
        tilt_dir = "vertical"

    results_final.append({
        'pole_id':       pole_id,
        'class':         class_name,
        'top_3d':        top_3d,
        'bot_3d':        bot_3d,
        'height':        rel_height,
        'tilt_deg':      tilt_deg,
        'tilt_dir':      tilt_dir,
        'top_residual':  top_residual,
        'bot_residual':  bot_residual,
        'n_frames':      len(top_rays),
    })

    print(f"\n  Pole {pole_id} ({class_name}) — {len(top_rays)} frames")
    print(f"    Top 3D:        {top_3d.round(3)}")
    print(f"    Bottom 3D:     {bot_3d.round(3)}")
    print(f"    Height:        {rel_height:.3f} units")
    print(f"    Tilt:          {tilt_deg:.2f} deg {tilt_dir}")
    print(f"    Top residual:  {top_residual:.4f}  "
          f"Bot residual: {bot_residual:.4f}  "
          f"(lower = more reliable)")

# ════════════════════════════════════════════════════════════════════════════
# PASS 3 — annotate frames using triangulated 3D points
# ════════════════════════════════════════════════════════════════════════════
print("\n=== PASS 3: Annotating frames ===")

def project_3d_to_2d(P_world, K, pose):
    """Project a 3D world point back to 2D pixel coordinates."""
    # World -> camera
    R   = pose[:3, :3]
    t   = pose[:3, 3]
    P_cam = R.T @ (P_world - t)   # R.T = R inverse for rotation matrix
    if P_cam[2] <= 0:
        return None   # behind camera
    # Camera -> image
    u = K[0,0] * P_cam[0] / P_cam[2] + K[0,2]
    v = K[1,1] * P_cam[1] / P_cam[2] + K[1,2]
    return int(u), int(v)

for i, (frame_path, pose, focal, ppoint) in enumerate(
        zip(keyframe_paths, poses, focals, pp)):

    frame = cv2.imread(frame_path)
    if frame is None:
        continue
    annotated = cv2.resize(frame, (TARGET_W, TARGET_H))
    K = build_K(focal[0], ppoint[0], ppoint[1])

    for res in results_final:
        top_px = project_3d_to_2d(res['top_3d'], K, pose)
        bot_px = project_3d_to_2d(res['bot_3d'], K, pose)

        if top_px is None or bot_px is None:
            continue

        # Draw triangulated pole axis (blue = triangulated, not from mask)
        cv2.line(annotated, top_px, bot_px, (255, 100, 0), 2)
        cv2.circle(annotated, top_px, 4, (0, 255, 255), -1)
        cv2.circle(annotated, bot_px, 4, (0, 255, 0),   -1)

        # Label
        label = (f"H:{res['height']:.2f} "
                 f"T:{res['tilt_deg']:.1f}deg {res['tilt_dir']} "
                 f"[{res['n_frames']}fr]")
        cv2.putText(annotated, label,
                    (top_px[0] - 10, top_px[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

    cv2.imwrite(f"detected_frames_triangulated/frame_{i:03d}.jpg", annotated)

# ════════════════════════════════════════════════════════════════════════════
# FINAL SUMMARY
# ════════════════════════════════════════════════════════════════════════════
print("\n===== FINAL RESULTS (triangulated — view-invariant) =====")
for res in results_final:
    quality = "GOOD" if (res['top_residual'] + res['bot_residual']) < 0.5 else "POOR"
    print(f"Pole {res['pole_id']} | {res['class']} | "
          f"height: {res['height']:.3f} | "
          f"tilt: {res['tilt_deg']:.2f} deg {res['tilt_dir']} | "
          f"frames: {res['n_frames']} | quality: {quality}")