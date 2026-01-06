import os
import cv2
import numpy as np
import pickle
import pandas as pd
from deepface import DeepFace
from glob import glob # For finding files based on patterns

# --- Configuration ---
EMBEDDINGS_DIR = 'embeddings_db'
STUDENT_DATA_CSV = 'student_data.csv'
# This is the directory where you unzipped your student folders
RAW_PHOTOS_BASE_DIR = 'dataset/' 
FACE_DETECTOR_BACKEND = 'yolov8' # 'opencv', 'ssd', 'dlib', 'mtcnn', 'retinaface', 'mediapipe'
RECOGNITION_MODEL = 'VGG-Face' # 'VGG-Face', 'Facenet', 'Facenet512', 'OpenFace', 'DeepFace', 'DeepID', 'ArcFace', 'Dlib'

# Ensure the embeddings directory exists
os.makedirs(EMBEDDINGS_DIR, exist_ok=True)

# --- YOLOv8 Detector Setup (Optional) ---
# Set to True if you have 'model.pt' and prefer YOLOv8 for detection
USE_YOLOV8_DETECTOR_FOR_ENROLLMENT = False 
try:
    from ultralytics import YOLO
    # Make sure 'model.pt' is in the same local directory
    if os.path.exists('model.pt'):
        yolov8_face_detector = YOLO('model.pt') 
        print("YOLOv8 model loaded successfully for detection during enrollment.")
        USE_YOLOV8_DETECTOR_FOR_ENROLLMENT = True
    else:
        print("YOLOv8 'model.pt' not found. Falling back to DeepFace's internal detector.")
except Exception as e:
    print(f"Warning: Could not load YOLOv8 model for enrollment: {e}. Falling back to DeepFace's internal detector.")
    USE_YOLOV8_DETECTOR_FOR_ENROLLMENT = False

# --- Helper Functions ---
def get_face_embedding(image_path):
    """Detects a face in an image and returns its DeepFace embedding."""
    try:
        # --- Option 1: Use YOLOv8 for detection ---
        if USE_YOLOV8_DETECTOR_FOR_ENROLLMENT:
            img_array = cv2.imread(image_path)
            if img_array is None:
                print(f"Could not read image: {image_path}")
                return None

            results = yolov8_face_detector(img_array, verbose=False)[0]
            if len(results.boxes.data.tolist()) == 0:
                 print(f"No face detected by YOLOv8 in {image_path}. Trying DeepFace's detector.")
                 pass # Will fall through to the DeepFace.represent call below
            else:
                # If YOLOv8 detects, crop and pass to DeepFace
                x1, y1, x2, y2, score, class_id = results.boxes.data.tolist()[0]
                x, y, w, h = int(x1), int(y1), int(x2-x1), int(y2-y1)
                
                h_img, w_img = img_array.shape[:2]
                x = max(0, x); y = max(0, y)
                w = min(w, w_img - x); h = min(h, h_img - y)
                
                cropped_face = img_array[y:y+h, x:x+w]
                if cropped_face.size == 0:
                    print(f"YOLOv8 detected an invalid face crop in {image_path}. Skipping.")
                    return None

                embeddings = DeepFace.represent(
                    img_path=cropped_face, # Pass cropped image
                    model_name=RECOGNITION_MODEL,
                    detector_backend='skip', # Skip internal detection
                    enforce_detection=False 
                )
                if embeddings:
                    return embeddings[0]['embedding']
                else:
                    print(f"DeepFace failed to represent YOLOv8-cropped face in {image_path}. Skipping.")
                    return None
        
        # --- Option 2: Use DeepFace's internal detector (Fallback or Primary) ---
        embeddings = DeepFace.represent(
            img_path=image_path,
            model_name=RECOGNITION_MODEL,
            detector_backend=FACE_DETECTOR_BACKEND,
            enforce_detection=True # Make sure a face is found
        )
        if embeddings:
            # DeepFace.represent returns a list, get the first face's embedding
            return embeddings[0]['embedding'] 
        else:
            print(f"No face detected by DeepFace detector in {image_path}. Skipping.")
            return None
    except Exception as e:
        if "Face could not be detected" in str(e):
             print(f"No face detected in {image_path}. Skipping.")
        else:
             print(f"Error generating embedding for {image_path}: {e}")
        return None

def initialize_csv():
    """Creates the student_data.csv if it doesn't exist."""
    if not os.path.exists(STUDENT_DATA_CSV):
        df = pd.DataFrame(columns=['StudentID', 'Name', 'StudentEmail', 'ParentEmail', 'EmbeddingFilePath'])
        df.to_csv(STUDENT_DATA_CSV, index=False)
        print(f"Created empty {STUDENT_DATA_CSV}")

def load_student_dataframe():
    """Loads student_data.csv into a pandas DataFrame."""
    initialize_csv() # Ensure it exists before loading
    return pd.read_csv(STUDENT_DATA_CSV)

def save_student_dataframe(df):
    """Saves the pandas DataFrame back to student_data.csv."""
    df.to_csv(STUDENT_DATA_CSV, index=False)

# --- Main Automation Function ---
def auto_enroll_students_from_folders():
    """
    Automatically enrolls students by scanning subfolders in RAW_PHOTOS_BASE_DIR.
    Folder names should be in format: StudentID_Name (e.g., S001_Mayur)
    """
    df = load_student_dataframe()
    enrolled_student_ids = set(df['StudentID'].values)
    
    if not os.path.exists(RAW_PHOTOS_BASE_DIR):
        print(f"Error: Raw photos directory not found: '{RAW_PHOTOS_BASE_DIR}'")
        print("Please make sure your 'dataset' folder is in the correct location.")
        return

    student_folders = [d for d in os.listdir(RAW_PHOTOS_BASE_DIR) if os.path.isdir(os.path.join(RAW_PHOTOS_BASE_DIR, d))]
    new_students_data = []

    print(f"\n--- Scanning '{RAW_PHOTOS_BASE_DIR}' for student folders ---")
    if not student_folders:
        print(f"No student folders found inside '{RAW_PHOTOS_BASE_DIR}'.")

    for folder_name in student_folders:
        try:
            parts = folder_name.split('_', 1) 
            if len(parts) < 2:
                print(f"Skipping folder '{folder_name}': Invalid naming format. Expected StudentID_Name.")
                continue
            
            student_id = parts[0].strip().upper()
            name = parts[1].replace('_', ' ').strip() 

            if student_id in enrolled_student_ids:
                print(f"Student {name} ({student_id}) already in CSV. Skipping.")
                continue 

            print(f"\nProcessing new student: {name} ({student_id})")
            student_folder_path = os.path.join(RAW_PHOTOS_BASE_DIR, folder_name)
            image_paths = glob(os.path.join(student_folder_path, '*.jpg')) + \
                          glob(os.path.join(student_folder_path, '*.jpeg')) + \
                          glob(os.path.join(student_folder_path, '*.png'))
            
            if not image_paths:
                print(f"No image files (jpg, jpeg, png) found in '{student_folder_path}'. Skipping student.")
                continue

            embeddings_list = []
            print(f"Found {len(image_paths)} images. Generating embeddings...")
            for img_path in image_paths:
                embedding = get_face_embedding(img_path)
                if embedding is not None:
                    embeddings_list.append(embedding)

            if not embeddings_list:
                print(f"No valid embeddings generated for {name} ({student_id}). Skipping student.")
                continue

            avg_embedding = np.mean(embeddings_list, axis=0)
            print(f"Successfully generated {len(embeddings_list)} embeddings and averaged them.")

            embedding_filename = f"{student_id}_{name.replace(' ', '_')}.pkl"
            embedding_filepath_full = os.path.join(EMBEDDINGS_DIR, embedding_filename)
            with open(embedding_filepath_full, 'wb') as f:
                pickle.dump(avg_embedding, f)

            student_email = f"{student_id.lower()}@gmail.com" 
            parent_email = f"parent_{student_id.lower()}@example.com"

            new_students_data.append({
                'StudentID': student_id,
                'Name': name,
                'StudentEmail': student_email,
                'ParentEmail': parent_email,
                'EmbeddingFilePath': embedding_filepath_full
            })
            print(f"Successfully processed and queued {name} ({student_id}) for enrollment.")

        except Exception as e:
            print(f"Error processing folder '{folder_name}': {e}")
            
    if new_students_data:
        new_df = pd.DataFrame(new_students_data)
        df = pd.concat([df, new_df], ignore_index=True)
        save_student_dataframe(df)
        print(f"\n--- {len(new_students_data)} new students enrolled and saved to {STUDENT_DATA_CSV}. ---")
    else:
        print("\nNo new students were enrolled (they may all be in the CSV already).")

if __name__ == "__main__":
    print("\n--- Automated Student Enrollment System ---")
    print(f"This script will scan '{RAW_PHOTOS_BASE_DIR}' for student folders.")
    print("Each folder should be named 'StudentID_StudentName' (e.g., 1GD22CS051_SUNDAR S).")
    print(f"It will add any new students found to '{STUDENT_DATA_CSV}' and save their embeddings in '{EMBEDDINGS_DIR}'.")
    print("\nWARNING: If your 'embeddings_db' is empty but 'student_data.csv' is not,")
    print("         delete 'student_data.csv' first to force re-enrollment.")
    
    confirm = input("\nPress 'y' to start automated enrollment, or any other key to exit: ").strip().lower()
    if confirm == 'y':
        auto_enroll_students_from_folders()
        print("\nAutomated enrollment complete.")
    else:
        print("Exiting enrollment system.")