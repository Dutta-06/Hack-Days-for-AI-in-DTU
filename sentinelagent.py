import cv2
import time
from ultralytics import YOLO

def sentinel(camera, model, vid_path, output):
    cap = cv2.VideoCapture(vid_path)
    final = 0
    
    while True:
        ret, frame = cap.read() # Correct: read from the cap object
        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0) # Correct: set to frame 0
            continue
    
        # Run detection on persons only
        result = model(frame, verbose=False, classes=[0]) 
        
        bbox = None
        for i in result:
            if len(i.boxes) > 0:
                # Corrected: .xyxy, added .cpu()
                bbox = i.boxes.xyxy[0].cpu().numpy().astype(int)
                break
            
        current = time.time()
        # Only trigger event every 10 seconds
        if bbox is not None and (current - final > 10):
            event = {"cam_id": camera, "bbox": bbox.tolist()}
            output.put(event) # Corrected: .put()
            final = current
        
        time.sleep(0.1) # Corrected: prevent 100% CPU