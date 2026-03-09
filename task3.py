import cv2
import base64
import json
import os
import glob
import numpy as np
from openai import OpenAI
from roboflow import Roboflow

os.makedirs("health_assessments", exist_ok=True)
os.makedirs("pole_crops", exist_ok=True)

# OpenAI client
#client = OpenAI(api_key="")

# Roboflow detection model
rf = Roboflow(api_key="cl3sdxRmaoryrOYvgK8z")
project = rf.workspace("prakritis-workspace").project("poledetection-fy24y")
det_model = project.version(3).model

def encode_image_to_base64(image):
    """Convert OpenCV image to base64 string for GPT-4o"""
    _, buffer = cv2.imencode('.jpg', image)
    return base64.b64encode(buffer).decode('utf-8')

def assess_pole_health(crop_image, pole_class, pole_id):
    """Send pole crop to GPT-4o for health assessment"""
    b64_image = encode_image_to_base64(crop_image)

    prompt = f"""You are an expert utility pole inspector analyzing drone imagery.
    
Analyze this image of a {pole_class} and provide a detailed health assessment.
Return ONLY a JSON object with NO markdown, NO backticks, NO preamble. Just raw JSON.

The JSON must have exactly this structure:
{{
  "pole_id": "{pole_id}",
  "pole_class": "{pole_class}",
  "overall_condition": "Good/Fair/Poor/Critical",
  "overall_score": <integer 1-10>,
  "structural": {{
    "condition": "Good/Fair/Poor",
    "observations": "<what you see about cracks, rot, damage, lean>"
  }},
  "corrosion": {{
    "condition": "None/Mild/Moderate/Severe",
    "observations": "<rust, corrosion, weathering observations>"
  }},
  "attachments": {{
    "condition": "Good/Fair/Poor",
    "observations": "<insulators, cross-arms, clamps, wires>"
  }},
  "transformer": {{
    "present": <true/false>,
    "condition": "Good/Fair/Poor/N/A",
    "observations": "<transformer observations if present>"
  }},
  "vegetation": {{
    "encroachment": "None/Low/Medium/High",
    "observations": "<nearby vegetation that could be a hazard>"
  }},
  "anomalies": "<any other notable observations>",
  "recommended_action": "Monitor/Inspect/Repair/Replace"
}}"""

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{b64_image}",
                            "detail": "high"
                        }
                    },
                    {
                        "type": "text",
                        "text": prompt
                    }
                ]
            }
        ],
        max_tokens=1000
    )

    raw = response.choices[0].message.content.strip()

    # Parse JSON
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        # Strip any accidental markdown
        clean = raw.replace("```json", "").replace("```", "").strip()
        return json.loads(clean)

# ── Main pipeline ─────────────────────────────────────────────────────────────

# Load keyframes
keyframe_paths = sorted(glob.glob('/home/praks/drone/keyframes_small/*.jpg'))
INTERVAL = 1  # process every frame in keyframes_small

temp_path = "/tmp/temp_frame.jpg"
all_results = []

# Track best crop per pole class (largest bbox area = closest/clearest view)
best_crops = {}  # pole_class -> (area, frame_idx, crop, bbox)

print("=== Pass 1: Find best crop per pole ===")
for i, frame_path in enumerate(keyframe_paths):
    frame = cv2.imread(frame_path)
    if frame is None:
        continue

    h, w = frame.shape[:2]

    cv2.imwrite(temp_path, frame)
    results = det_model.predict(temp_path, confidence=40).json()

    if not results["predictions"]:
        continue

    for pred in results["predictions"]:
        x, y, pw, ph = pred["x"], pred["y"], pred["width"], pred["height"]
        x1, y1 = max(0, int(x - pw/2))  , max(0, int(y - ph/2))
        x2, y2 = min(w, int(x + pw/2)), min(h, int(y + ph/2))
        area = (x2 - x1) * (y2 - y1)
        class_name = pred["class"]
        confidence = pred["confidence"]

        # Keep the largest/clearest detection per class
        if class_name not in best_crops or area > best_crops[class_name]["area"]:
            # Add padding around crop for context
            pad = 30
            cx1 = max(0, x1 - pad)
            cy1 = max(0, y1 - pad)
            cx2 = min(w, x2 + pad)
            cy2 = min(h, y2 + pad)
            crop = frame[cy1:cy2, cx1:cx2]

            best_crops[class_name] = {
                "area": area,
                "frame_idx": i,
                "crop": crop,
                "bbox": [x1, y1, x2, y2],
                "confidence": confidence
            }
            print(f"  Frame {i}: new best crop for {class_name} | area={area} conf={confidence:.2f}")

print(f"\nFound {len(best_crops)} unique pole classes: {list(best_crops.keys())}")

print("\n=== Pass 2: GPT-4o Health Assessment ===")
for pole_class, data in best_crops.items():
    crop = data["crop"]
    frame_idx = data["frame_idx"]
    pole_id = f"{pole_class.replace(' ', '_')}_frame{frame_idx}"

    print(f"\nAssessing: {pole_class} (frame {frame_idx})...")

    # Save crop
    crop_path = f"pole_crops/{pole_id}.jpg"
    cv2.imwrite(crop_path, crop)

    # Get health assessment from GPT-4o
    try:
        assessment = assess_pole_health(crop, pole_class, pole_id)
        all_results.append(assessment)

        print(f"  Overall: {assessment['overall_condition']} (score: {assessment['overall_score']}/10)")
        print(f"  Structural: {assessment['structural']['condition']}")
        print(f"  Corrosion: {assessment['corrosion']['condition']}")
        print(f"  Transformer: {'Yes' if assessment['transformer']['present'] else 'No'}")
        print(f"  Vegetation: {assessment['vegetation']['encroachment']}")
        print(f"  Action: {assessment['recommended_action']}")

        # Save individual assessment
        with open(f"health_assessments/{pole_id}.json", 'w') as f:
            json.dump(assessment, f, indent=2)

    except Exception as e:
        print(f"  Error assessing {pole_class}: {e}")

# Save all results
with open("health_assessments/all_assessments.json", 'w') as f:
    json.dump(all_results, f, indent=2)

print(f"\n=== DONE ===")
print(f"Assessed {len(all_results)} poles")
print(f"Results saved to health_assessments/")
print(f"Crops saved to pole_crops/")

# Print full summary
print("\n===== HEALTH SUMMARY =====")
for r in all_results:
    print(f"\n{r['pole_class']} ({r['pole_id']})")
    print(f"  Condition:  {r['overall_condition']} ({r['overall_score']}/10)")
    print(f"  Action:     {r['recommended_action']}")
    print(f"  Structural: {r['structural']['observations']}")
    print(f"  Corrosion:  {r['corrosion']['observations']}")
    print(f"  Anomalies:  {r['anomalies']}")
