import cv2
import numpy as np
import os
import time
import pickle
import pandas as pd
from deepface import DeepFace
import smtplib
import ssl
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import config  # Assumed to contain EMAIL_SENDER and EMAIL_PASSWORD

# --- Configuration ---
EMBEDDINGS_DIR = 'embeddings_db'
STUDENT_DATA_CSV = 'student_data.csv'
OUTPUT_REPORT_DIR = 'attendance_reports'
OUTPUT_VIDEO_DIR = 'session_recordings'

# --- NEW: Session Duration ---
CAM_INDEX = 1                     # Default webcam index
SESSION_DURATION_SECONDS = 1*60 # 300 seconds = 5 minutes. Set to your desired time.

REQUIRED_RECOGNITION_DURATION = 20 # seconds a student must be visible to be marked 'Present'
RECOGNITION_THRESHOLD = 0.50     # Cosine distance threshold (0.0-1.0, lower is stricter)
DISTANCE_METRIC = 'cosine'       # 'cosine', 'euclidean', 'euclidean_l2'
RECOGNITION_MODEL = 'VGG-Face'   # Must match the model used in enrollment!
FACE_DETECTOR_BACKEND = 'yolov8' # 'opencv', 'ssd', 'dlib', 'mtcnn', 'retinaface', 'mediapipe', 'yolov8'

# --- Email Configuration (UPDATE WITH YOUR DETAILS) ---
EMAIL_SENDER_ADDRESS = config.EMAIL_SENDER
EMAIL_SENDER_PASSWORD = config.EMAIL_PASSWORD # Use app password for Gmail
SMTP_SERVER = "smtp.gmail.com"
SMTP_PORT = 465 # For SSL

# --- Initialize Directories ---
os.makedirs(EMBEDDINGS_DIR, exist_ok=True)
os.makedirs(OUTPUT_REPORT_DIR, exist_ok=True)
os.makedirs(OUTPUT_VIDEO_DIR, exist_ok=True)

# --- Load YOLOv8 Model (if selected) ---
USE_YOLOV8_DETECTOR = False
if FACE_DETECTOR_BACKEND == 'yolov8':
    try:
        from ultralytics import YOLO
        yolov8_face_detector = YOLO('model.pt') # Your YOLOv8 model path
        print("YOLOv8 model loaded successfully.")
        USE_YOLOV8_DETECTOR = True
    except Exception as e:
        print(f"Warning: Could not load YOLOv8 model ('best.pt'): {e}. Falling back to 'retinaface'.")
        FACE_DETECTOR_BACKEND = 'retinaface' # Fallback detector

# --- Dynamic Database Loading ---
def load_student_database():
    """Loads student information and embeddings dynamically from CSV and individual PKL files."""
    known_embeddings_data = [] # List of dicts: {"embedding": ..., "name": ..., "student_id": ...}
    student_details_db = {} # Dict: {student_id: {'Name': ..., 'Email': ..., 'ParentEmail': ...}}

    if not os.path.exists(STUDENT_DATA_CSV):
        print(f"Error: {STUDENT_DATA_CSV} not found. Please run enroll_auto.py first.")
        return [], {}, []

    df = pd.read_csv(STUDENT_DATA_CSV)

    for index, row in df.iterrows():
        student_id = str(row['StudentID']).strip().upper()
        name = str(row['Name']).strip()
        embedding_file_path = str(row['EmbeddingFilePath']).strip()

        if os.path.exists(embedding_file_path):
            try:
                with open(embedding_file_path, 'rb') as f:
                    embedding = pickle.load(f)
                
                known_embeddings_data.append({
                    "embedding": embedding,
                    "name": name,
                    "student_id": student_id
                })
                student_details_db[student_id] = {
                    'Name': name,
                    'StudentEmail': str(row['StudentEmail']).strip(),
                    'ParentEmail': str(row['ParentEmail']).strip()
                }
            except Exception as e:
                 print(f"Error loading embedding file {embedding_file_path}: {e}")
        else:
            print(f"Warning: Embedding file not found for {name} ({student_id}) at {embedding_file_path}. Skipping.")
    
    return known_embeddings_data, student_details_db, list(student_details_db.keys())

# --- Email Sending Function ---
def send_email(receiver_email, subject, body):
    """Sends an email notification."""
    if not receiver_email or not pd.notna(receiver_email):
        print("Email failed: No receiver email address.")
        return
        
    message = MIMEMultipart()
    message["From"] = EMAIL_SENDER_ADDRESS
    message["To"] = receiver_email
    message["Subject"] = subject
    message.attach(MIMEText(body, "plain"))
    text = message.as_string()

    try:
        context = ssl.create_default_context()
        with smtplib.SMTP_SSL(SMTP_SERVER, SMTP_PORT, context=context) as server:
            server.login(EMAIL_SENDER_ADDRESS, EMAIL_SENDER_PASSWORD)
            server.sendmail(EMAIL_SENDER_ADDRESS, receiver_email, text)
        print(f"Email sent successfully to {receiver_email}")
    except Exception as e:
        print(f"Failed to send email to {receiver_email}: {e}")

# --- Find Best Match (Corrected Logic) ---
def find_best_match(live_embedding, known_embeddings_data, threshold, metric):
    """Manually finds the best match for a live embedding from the loaded database."""
    best_match_name = "Unknown"
    best_match_sid = None
    min_distance = threshold # Start with the max allowed distance

    for data in known_embeddings_data:
        known_emb = data['embedding']
        distance = 1.0 # Default to max distance

        try:
            if metric == 'cosine':
                dot = np.dot(live_embedding, known_emb)
                norm = np.linalg.norm(live_embedding) * np.linalg.norm(known_emb)
                distance = 1 - (dot / norm)
            elif metric == 'euclidean':
                distance = np.linalg.norm(live_embedding - known_emb)
            elif metric == 'euclidean_l2':
                distance = np.linalg.norm(live_embedding - known_emb) ** 2
            
            if distance < min_distance:
                min_distance = distance
                best_match_name = data['name']
                best_match_sid = data['student_id']
                
        except Exception as e:
            print(f"Error calculating distance: {e}")
            continue

    return best_match_name, best_match_sid

# --- Main Attendance Application Logic ---
def run_attendance_system():
    known_embeddings_data, student_details_db, all_student_ids = load_student_database()

    if not known_embeddings_data:
        print("No student embeddings loaded. Cannot run attendance system. Please run enroll_auto.py.")
        return

    # Prepare current session tracking
    student_presence_duration = {sid: 0.0 for sid in all_student_ids}
    student_attendance_status = {sid: "Absent" for sid in all_student_ids}

    cap = cv2.VideoCapture(CAM_INDEX)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0: fps = 20 # Set a default FPS if camera doesn't provide it

    session_start_time_str = time.strftime("%Y%m%d-%H%M%S")
    numeric_start_time = time.time() # For session duration timer
    
    output_video_path = os.path.join(OUTPUT_VIDEO_DIR, f"attendance_session_{session_start_time_str}.avi")
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (frame_width, frame_height))

    last_frame_time = time.time()

    print("\n--- Attendance System Started ---")
    print(f"Session will run for {SESSION_DURATION_SECONDS} seconds.")
    print("Press 'q' to quit early.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame.")
            break

        current_frame_time = time.time()
        time_elapsed_since_last_frame = current_frame_time - last_frame_time
        last_frame_time = current_frame_time

        display_frame = frame.copy()
        
        # --- Face Detection ---
        detected_faces_coords = [] # Store (x,y,w,h)
        try:
            if USE_YOLOV8_DETECTOR:
                results = yolov8_face_detector(frame, verbose=False)[0] 
                for r in results.boxes.data.tolist():
                    x1, y1, x2, y2, score, class_id = r
                    if score > 0.5: 
                        detected_faces_coords.append([int(x1), int(y1), int(x2-x1), int(y2-y1)])
            else: # Fallback to DeepFace's internal detector
                face_objs = DeepFace.extract_faces(frame, detector_backend=FACE_DETECTOR_BACKEND, enforce_detection=False)
                for face_obj in face_objs:
                    if face_obj['confidence'] > 0.5:
                        x, y, w, h = face_obj['facial_area']['x'], face_obj['facial_area']['y'], face_obj['facial_area']['w'], face_obj['facial_area']['h']
                        detected_faces_coords.append([x, y, w, h])
        except Exception as e:
            pass # Ignore detection errors on a frame
        
        faces_in_frame_for_display = [] # To store (x,y,w,h, name)

        for (x, y, w, h) in detected_faces_coords:
            face_img = frame[y:y+h, x:x+w]
            if face_img.size == 0: continue

            try:
                # --- Face Recognition (Corrected) ---
                # 1. Get embedding for the live face
                live_embedding = DeepFace.represent(
                    img_path=face_img,
                    model_name=RECOGNITION_MODEL,
                    detector_backend='skip', # Already detected
                    enforce_detection=False
                )[0]['embedding']
                
                # 2. Find best match from our loaded .pkl database
                identified_name, identified_student_id = find_best_match(
                    live_embedding, 
                    known_embeddings_data, 
                    RECOGNITION_THRESHOLD, 
                    DISTANCE_METRIC
                )
                
                # 3. Update duration and status
                if identified_student_id: # i.e., not "Unknown"
                    student_presence_duration[identified_student_id] += time_elapsed_since_last_frame
                    
                    if student_attendance_status[identified_student_id] == "Absent" and \
                       student_presence_duration[identified_student_id] >= REQUIRED_RECOGNITION_DURATION:
                        
                        student_attendance_status[identified_student_id] = "Present"
                        print(f"*** {identified_name} ({identified_student_id}) marked PRESENT! ***")

                faces_in_frame_for_display.append((x, y, w, h, identified_name))

            except Exception as e:
                # print(f"Recognition error on face: {e}") # Too verbose
                faces_in_frame_for_display.append((x, y, w, h, "Processing..."))

        # --- Display Annotations (FIXED) ---
        for (x, y, w, h, name) in faces_in_frame_for_display:
            color = (0, 0, 255) # Default: Red for "Unknown" or "Processing"
            sid_for_display = None

            if name != "Unknown" and name != "Processing...":
                # Find the student ID from the recognized name
                sid_for_display = next((sid for sid, details in student_details_db.items() if details['Name'] == name), None)

            if sid_for_display:
                # Student is known, check their status
                if student_attendance_status.get(sid_for_display) == "Present":
                    color = (0, 255, 0) # Green for "Present"
                else:
                    color = (0, 165, 255) # Orange for "Recognized but Absent"
            
            cv2.rectangle(display_frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(display_frame, name, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
            # Show duration if recognized and still "Absent"
            if sid_for_display and student_attendance_status.get(sid_for_display) == "Absent":
                cv2.putText(display_frame, f"{student_presence_duration.get(sid_for_display, 0):.1f}s",
                            (x, y + h + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        # --- Display Session Timer Info ---
        elapsed_session_time = time.time() - numeric_start_time
        remaining_time = max(0, SESSION_DURATION_SECONDS - elapsed_session_time)
        
        cv2.putText(display_frame, f"FPS: {1/(time.time() - current_frame_time):.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(display_frame, f"Session Time: {elapsed_session_time:.0f}s / {SESSION_DURATION_SECONDS}s", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(display_frame, f"Time Left: {remaining_time:.0f}s", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        cv2.imshow('Attendance System', display_frame)
        out.write(frame) 

        # --- Check Exit Conditions ---
        if remaining_time <= 0:
            print(f"\nSession duration of {SESSION_DURATION_SECONDS} seconds reached. Finalizing...")
            break
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("\nManual quit detected. Finalizing...")
            break

    # --- Finalize Session ---
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print("\n--- Session Ended ---")
    print(f"Recording saved to: {output_video_path}")

    # Generate Report
    attendance_data = []
    for sid in all_student_ids:
        details = student_details_db[sid]
        attendance_data.append({
            'StudentID': sid,
            'Name': details['Name'],
            'Status': student_attendance_status[sid],
            'DurationSeen_sec': round(student_presence_duration[sid], 2)
        })
    
    attendance_df = pd.DataFrame(attendance_data)
    report_filename = os.path.join(OUTPUT_REPORT_DIR, f"attendance_report_{session_start_time_str}.xlsx")
    attendance_df.to_excel(report_filename, index=False)
    print(f"Attendance report saved to: {report_filename}")
    print(attendance_df)

    # Send Absence Notifications
    print("\n--- Sending Absence Notifications ---")
    absent_students = attendance_df[attendance_df['Status'] == 'Absent']
    if absent_students.empty:
        print("No absent students to notify.")
    else:
        for index, row in absent_students.iterrows():
            sid = row['StudentID']
            details = student_details_db[sid]
            subject = f"Absence Notification: {details['Name']} ({sid})"
            body = (f"Dear Parent/Guardian of {details['Name']} (Student ID: {sid}),\n\n"
                    f"This is to inform you that {details['Name']} was marked absent "
                    f"during the attendance session that concluded at {time.ctime()}.\n\n"
                    "Please contact the school if you have any concerns.\n\n"
                    "Sincerely,\nGCEM")
            
            send_email(details['ParentEmail'], subject, body)
            send_email(details['StudentEmail'], subject, body)

if __name__ == "__main__":
    run_attendance_system()