import cv2
import os
import time
from mtcnn import MTCNN
import numpy as np

def register_faceid_mtcnn():
    # 1. Setup
    if not os.path.exists('employees'):
        os.makedirs('employees')
    
    # We initialize MTCNN detector (Slow but Accurate)
    detector = MTCNN()
    cap = cv2.VideoCapture(0)
    
    # 2. Get User Info
    name = input("Enter Name : ").strip()
    emp_id = input("Enter ID : ").strip()
    
    if not name or not emp_id:
        print("Name and ID are required!")
        return

    # The 5 "FaceID" Angles
    angles = [
        "LOOK_FRONT",
        "LOOK_LEFT",
        "LOOK_RIGHT",
        "LOOK_UP", 
        "LOOK_DOWN"
    ]
    
    print(f"\n--- STARTING FACEID REGISTRATION FOR {name} ---")
    print("We will capture 5 angles. Please move slowly.")
    
    for angle in angles:
        print(f"\n>>> STEP: {angle} <<<")
        print("Press 'SPACE' when ready to capture...")
        
        while True:
            ret, frame = cap.read()
            if not ret: break
            frame = cv2.flip(frame, 1) # Mirror

            # Show instructions
            cv2.putText(frame, f"POSE: {angle}", (30, 50), 
                        cv2.FONT_HERSHEY_DUPLEX, 1.0, (255, 0, 0), 2)
            cv2.putText(frame, "Press SPACE to Capture", (30, 90), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)

            cv2.imshow('FaceID Setup', frame)
            
            key = cv2.waitKey(1) & 0xFF
            
            # When user presses SPACE, we try to use MTCNN
            if key == 32:
                cv2.putText(frame, "Analyzing...", (30, 200), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
                cv2.imshow('FaceID Setup', frame)
                cv2.waitKey(1) # Force UI update
                
                # Convert to RGB for MTCNN
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                faces = detector.detect_faces(rgb_frame)
                
                if len(faces) == 1:
                    # VALID FACE FOUND
                    # We save the WHOLE frame (DeepFace handles cropping later)
                    # Use a clean filename: Wasi-101_LOOK_FRONT.jpg
                    filename = f"employees/{name}-{emp_id}_{angle}.jpg"
                    cv2.imwrite(filename, frame)
                    
                    # Success feedback
                    print(f"Captured {angle} successfully.")
                    cv2.rectangle(frame, (0,0), (frame.shape[1], frame.shape[0]), (0,255,0), 20)
                    cv2.imshow('FaceID Setup', frame)
                    cv2.waitKey(500)
                    break
                
                elif len(faces) == 0:
                    print("No face detected! Try adding light.")
                else:
                    print("Multiple faces detected! Only one person allowed.")

            elif key == ord('q'):
                return

    print("\nRegistration Complete! 'Golden' database created.")
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    register_faceid_mtcnn()