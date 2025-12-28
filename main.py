import cv2
from deepface import DeepFace
import os
import numpy as np
import time

# --- CONFIGURATION ---
MODEL_NAME = "ArcFace"
DISTANCE_METRIC = "cosine"
AI_BACKEND = "opencv" 

# FIX 2: Increased Threshold for Glasses
# 0.40 was too strict. 0.50 allows for glasses/no-glasses changes
# while still blocking strangers.
STRICT_THRESHOLD = 0.50

# Load Aiming System
haar_xml = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
face_cascade = cv2.CascadeClassifier(haar_xml)

# Global variable to store detected faces
last_faces = []

def verify_crop(face_crop):
    """
    Analyzes a SINGLE face crop and returns (Name, Color)
    """
    if face_crop is None or face_crop.size == 0: return "Error", (0, 0, 255)
    h, w, _ = face_crop.shape
    if h < 50 or w < 50: return "Too Small", (0, 165, 255)

    # Save crop temporarily (DeepFace requires a file path usually, or numpy array)
    # We pass the numpy array directly to avoid file IO bottlenecks in a loop
    
    try:
        dfs = DeepFace.find(img_path=face_crop, 
                            db_path="employees", 
                            model_name=MODEL_NAME, 
                            distance_metric=DISTANCE_METRIC,
                            detector_backend=AI_BACKEND,
                            enforce_detection=False, 
                            silent=True)
        
        if len(dfs) > 0 and not dfs[0].empty:
            match = dfs[0].iloc[0]
            score = match['distance']
            
            if score < STRICT_THRESHOLD:
                full_path = match['identity']
                # Clean Name
                clean_name = os.path.basename(full_path).split('_')[0].split('-')[0].split('.')[0]
                return clean_name, (0, 255, 0) # Green (Verified)
            else:
                return "Unknown", (0, 0, 255) # Red (Denied)
        else:
            return "Unknown", (0, 0, 255)

    except Exception as e:
        print(f"Error: {e}")
        return "Error", (0, 0, 255)

def run_group_scan():
    global last_faces
    
    if not os.path.exists('employees'):
        print("Error: 'employees' folder missing!")
        return

    # Clear cache
    for f in os.listdir("employees"):
        if f.endswith(".pkl"): os.remove(os.path.join("employees", f))

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print("--- GROUP SCANNER ACTIVE ---")
    print("Green Boxes = Aiming. Press SPACE to Identify everyone.")

    while True:
        ret, frame = cap.read()
        if not ret: break
        
        display_frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(display_frame, cv2.COLOR_BGR2GRAY)
        
        # 1. FIND ALL FACES
        faces = face_cascade.detectMultiScale(gray, 1.1, 5)
        last_faces = faces # Store for the trigger event
        
        # Draw Aiming Boxes
        box_color = (0, 255, 0) if len(faces) > 0 else (0, 0, 255)
        status_msg = f"FACES FOUND: {len(faces)}"

        for (x, y, w, h) in faces:
            cv2.rectangle(display_frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

        cv2.putText(display_frame, status_msg, (50, 50), cv2.FONT_HERSHEY_DUPLEX, 1.0, box_color, 2)
        cv2.putText(display_frame, "PRESS SPACE TO SCAN", (50, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
        
        cv2.imshow("Security Scanner", display_frame)
        key = cv2.waitKey(1) & 0xFF

        # 2. TRIGGER SCAN (Process ALL faces)
        if key == 32: # Space Bar
            if len(last_faces) == 0:
                print("⚠️ No faces to scan!")
                continue

            # Flash
            cv2.imshow("Security Scanner", np.full_like(display_frame, 255))
            cv2.waitKey(50)
            
            # Show "Analyzing"
            loading_screen = display_frame.copy()
            cv2.putText(loading_screen, "PROCESSING GROUP...", (50, 150), cv2.FONT_HERSHEY_DUPLEX, 1.5, (0, 255, 255), 2)
            cv2.imshow("Security Scanner", loading_screen)
            cv2.waitKey(1)
            
            # --- BATCH PROCESSING LOOP ---
            results_frame = display_frame.copy()
            
            for (x, y, w, h) in last_faces:
                # Crop with margin
                margin = 30
                y1 = max(0, y - margin)
                y2 = min(display_frame.shape[0], y + h + margin)
                x1 = max(0, x - margin)
                x2 = min(display_frame.shape[1], x + w + margin)
                
                face_crop = display_frame[y1:y2, x1:x2]
                
                # Run AI on this specific person
                name, color = verify_crop(face_crop)
                
                # Draw Result on the frozen frame
                cv2.rectangle(results_frame, (x, y), (x+w, y+h), color, 3)
                cv2.putText(results_frame, name, (x, y-10), cv2.FONT_HERSHEY_DUPLEX, 0.8, color, 2)

            # Show Final Group Result
            cv2.imshow("Security Scanner", results_frame)
            cv2.waitKey(4000) # Hold for 4 seconds

        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_group_scan()