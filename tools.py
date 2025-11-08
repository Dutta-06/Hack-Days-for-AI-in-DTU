import cv2
import time
import numpy as np
from datetime import datetime

# --- Tool 1: Time Check (No Change) ---
def time_check():
    current_hour = datetime.now().hour
    return {"current_hour": current_hour}

# --- Tool 2: Uniform Check (UPDATED) ---
# We create a dictionary of all the colors our tool can "see"
HSV_RANGES = {
    "red": [
        (np.array([0, 70, 50]), np.array([10, 255, 255])),
        (np.array([170, 70, 50]), np.array([180, 255, 255]))
    ],
    "blue": [
        (np.array([100, 50, 50]), np.array([140, 255, 255]))
    ],
    "black": [
        (np.array([0, 0, 0]), np.array([180, 255, 30]))
    ],
    # --- NEW COLORS ADDED ---
    "green": [
        (np.array([36, 50, 50]), np.array([89, 255, 255]))
    ],
    "white": [
        (np.array([0, 0, 200]), np.array([180, 50, 255]))
    ]
    # --- END OF NEW COLORS ---
}

def check_uniform(frame, bbox, color_name="blue"):
    """
    Checks if a specific color ("color_name") is dominant on the uniform.
    """
    if color_name not in HSV_RANGES:
        return {"uniform_check_failed": f"color '{color_name}' not supported"}

    try:
        x1, y1, x2, y2 = bbox
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return {"uniform_color_match": False}

        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        
        # Create a total mask for the requested color
        total_mask = np.zeros(crop.shape[:2], dtype=np.uint8)
        
        for (lower, upper) in HSV_RANGES[color_name]:
            mask_part = cv2.inRange(hsv, lower, upper)
            total_mask = cv2.bitwise_or(total_mask, mask_part)

        pixels = hsv.shape[0] * hsv.shape[1]
        if pixels == 0:
            return {"uniform_color_match": False}

        percentage = (cv2.countNonZero(total_mask) / pixels) * 100

        # Check if the requested color is dominant
        if percentage > 30:
            return {"uniform_color_match": True, "checked_color": color_name}
        else:
            return {"uniform_color_match": False, "checked_color": color_name}

    except Exception as e:
        return {"uniform_check_failed": str(e)}

# --- Tool 3 & 4 (No Change) ---
def enhance_frame(frame):
    blurred = cv2.GaussianBlur(frame, (0,0), 3)
    enhanced = cv2.addWeighted(frame, 1.5, blurred, -0.5, 0)
    return {"status":"enhanced", "new_frame": enhanced} 

def check_posture(bbox):
    x1, y1, x2, y2 = bbox
    width = x2-x1
    height = y2-y1
    if width > height:
        return {"posture":"fallen"}
    else:
        return {"posture":"upright"}