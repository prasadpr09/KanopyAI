# import cv2
# import os

# os.makedirs("keyframes", exist_ok=True)

# cap = cv2.VideoCapture("drone_data/drone_10/inputs/DJI_20251113095503_0070_D.mp4")
# total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

# frame_idx = 0
# saved = 0

# while cap.isOpened():
#     ret, frame = cap.read()
#     if not ret:
#         break
    
#     if frame_idx % 50 == 0:
#         cv2.imwrite(f"keyframes/frame_{frame_idx:06d}.jpg", frame)
#         saved += 1
    
#     frame_idx += 1

# cap.release()
# print(f"Saved {saved} frames out of {total_frames} to keyframes/")


# import os, shutil

# frames = sorted(os.listdir('/home/praks/drone/keyframes'))
# selected = frames[::len(frames)//10][:10]

# for f in selected:
#     shutil.copy(f'/home/praks/drone/keyframes/{f}', f'/home/praks/drone/keyframes_10/{f}')
# print(f"Copied {len(selected)} frames")

import cv2
import os

os.makedirs('/home/praks/drone/keyframes_small', exist_ok=True)

for f in sorted(os.listdir('/home/praks/drone/keyframes_10')):
    img = cv2.imread(f'/home/praks/drone/keyframes_10/{f}')
    img = cv2.resize(img, (960, 540))
    cv2.imwrite(f'/home/praks/drone/keyframes_small/{f}', img)

print("Done")