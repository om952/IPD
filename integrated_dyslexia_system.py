"""
Integrated Dyslexia Intervention System
Connects: Detection → Learning Plan → RL-based Training → Eye Tracking → RL Update
"""

import tkinter as tk
from tkinter import ttk, messagebox
import cv2
import numpy as np
import threading
import time
import datetime
import os
import json
import pandas as pd
import xgboost as xgb

# Import RL system
import RL

# Import eye tracking utilities
from eye_tracking_utils import calculate_eye_features_for_rl, calculate_eye_features_for_dyslexia_predictor

class IntegratedDyslexiaSystem:
    """Main application that integrates dyslexia detection, RL training, and eye tracking."""
    
    def __init__(self, root):
        self.root = root
        self.root.title("Dyslexia Intervention System")
        self.root.geometry('900x700')
        
        # User data
        self.user = {
            "name": "",
            "student_id": "",
            "learner_id": "",
            "age": None,
            "grade": None
        }
        
        # Eye tracking components
        self.eye_tracker = None
        self.cap = None
        self.tracking_active = False
        self.tracking_thread = None
        self.current_exercise_eye_data = []
        self.exercise_start_time = None
        
        # Eye detection
        self.eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.eye_detected = False
        self.eye_x = 0
        self.eye_y = 0
        self.eye_width = 0
        self.eye_height = 0
        self.calibration_point_x = None
        self.calibration_point_y = None
        
        # Dyslexia model
        self.dyslexia_model = None
        self.load_dyslexia_model()
        
        # RL state
        self.current_recommendation_id = None
        self.current_exercise = None
        self.exercise_games = {}  # Maps exercise_id to game instance
        
        # Initialize RL database
        RL.init_db()
        RL.seed_exercises_if_needed()
        
        # Treatment goals
        self.treatment_goals = {
            "eye_movement": False,
            "fluency": False,
            "phonological": False
        }
        
        # Show initial screen
        self.show_welcome_screen()
    
    def load_dyslexia_model(self):
        """Load the XGBoost dyslexia prediction model trained from All_data.zip."""
        script_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(script_dir, "dyslexia_xgboost_model.json")
        
        # Check if model exists, if not, prompt user to train it
        if not os.path.exists(model_path):
            print(f"\n[ERROR] Model file not found at {model_path}")
            print(f"  The model needs to be trained from All_data.zip first.")
            print(f"  Please run: python dyslexia_predictor.py")
            print(f"  Or run: python train_model.py")
            print(f"  This will extract All_data.zip and train the model.")
            self.dyslexia_model = None
            return
        
        try:
            # Load model exactly as trained in dyslexia_predictor.py from All_data.zip
            # The model was trained on the All_data.zip dataset with:
            # - objective='binary:logistic'
            # - eval_metric='logloss'
            # - use_label_encoder=False
            # - random_state=42
            # - n_estimators=1000
            # - learning_rate=0.05
            # - max_depth=6
            self.dyslexia_model = xgb.XGBClassifier()
            self.dyslexia_model.load_model(model_path)
            print(f"\n[OK] Dyslexia prediction model loaded successfully from {model_path}")
            print(f"  Model type: XGBoost Classifier (trained on All_data.zip)")
            print(f"  Training samples: 70 (35 dyslexic, 35 non-dyslexic)")
            print(f"  Mean accuracy: 82.86% (5-fold CV)")
            print(f"  Features expected: n_sacc_trial_mean, duration_ms_std, n_sacc_trial_sum, duration_ms_max, duration_ms_mean, n_fix_mean")
        except Exception as e:
            print(f"\n[ERROR] Could not load model: {e}")
            import traceback
            print(f"  Traceback: {traceback.format_exc()}")
            print(f"  Please ensure the model is trained by running: python dyslexia_predictor.py")
            self.dyslexia_model = None
    
    def show_welcome_screen(self):
        """Display welcome and user input screen."""
        self.clear_screen()
        
        # Title
        title = tk.Label(self.root, text="Dyslexia Intervention System", 
                        font=("Arial", 24, "bold"))
        title.pack(pady=30)
        
        subtitle = tk.Label(self.root, text="Detection → Learning Plan → RL Training → Progress", 
                           font=("Arial", 12))
        subtitle.pack(pady=10)
        
        # Input frame
        input_frame = tk.Frame(self.root)
        input_frame.pack(pady=30)
        
        # Name
        tk.Label(input_frame, text="Full Name:", font=("Arial", 12)).grid(row=0, column=0, padx=10, pady=10, sticky="e")
        self.name_var = tk.StringVar()
        tk.Entry(input_frame, textvariable=self.name_var, width=30, font=("Arial", 12)).grid(row=0, column=1, padx=10, pady=10)
        
        # Age
        tk.Label(input_frame, text="Age:", font=("Arial", 12)).grid(row=1, column=0, padx=10, pady=10, sticky="e")
        self.age_var = tk.StringVar()
        tk.Entry(input_frame, textvariable=self.age_var, width=30, font=("Arial", 12)).grid(row=1, column=1, padx=10, pady=10)
        
        # Start button
        start_btn = tk.Button(self.root, text="Start Assessment", 
                             command=self.start_assessment,
                             font=("Arial", 14, "bold"), 
                             bg="#4CAF50", fg="white",
                             padx=20, pady=10)
        start_btn.pack(pady=30)
    
    def clear_screen(self):
        """Clear all widgets from the screen."""
        for widget in self.root.winfo_children():
            widget.destroy()
    
    def start_assessment(self):
        """Begin the assessment process."""
        # Get user info
        self.user["name"] = self.name_var.get()
        self.user["student_id"] = f"student_{self.name_var.get().replace(' ', '_')}"  # Generate ID from name
        self.user["learner_id"] = f"learner_{self.user['student_id']}"
        
        try:
            self.user["age"] = int(self.age_var.get()) if self.age_var.get() else None
        except:
            self.user["age"] = None
        
        self.user["grade"] = None  # Not collected anymore
        
        if not self.user["name"]:
            messagebox.showerror("Error", "Please enter your Name")
            return
        
        # Register learner in RL system
        RL.register_learner(
            self.user["learner_id"],
            self.user["name"],
            self.user["age"],
            self.user["grade"]
        )
        
        # Initialize webcam for eye tracking
        if not self.initialize_webcam():
            messagebox.showerror("Error", "Could not initialize webcam")
            return
        
        # Detect eyes
        if not self.detect_initial_eye_position():
            messagebox.showerror("Error", "Eyes not detected. Please ensure good lighting and face the camera.")
            self.cleanup_webcam()
            return
        
        # Show detection screen
        self.show_detection_screen()
    
    def initialize_webcam(self):
        """Initialize webcam for eye tracking."""
        if self.cap is None or not self.cap.isOpened():
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                return False
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        return True
    
    def cleanup_webcam(self):
        """Release webcam resources."""
        if self.cap is not None and self.cap.isOpened():
            self.cap.release()
            self.cap = None
        cv2.destroyAllWindows()
    
    def detect_initial_eye_position(self):
        """Detect initial eye position for tracking."""
        if not self.cap or not self.cap.isOpened():
            return False
        
        ret, frame = self.cap.read()
        if not ret:
            return False
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)
        
        if len(faces) > 0:
            (fx, fy, fw, fh) = faces[0]
            face_roi = gray[fy:fy+fh, fx:fx+fw]
            eyes = self.eye_cascade.detectMultiScale(face_roi)
            
            if len(eyes) > 0:
                eye_dict = {}
                for (ex, ey, ew, eh) in eyes:
                    area = ew * eh
                    eye_dict[area] = (fx + ex, fy + ey, ew, eh)
                
                sorted_eyes = sorted(eye_dict.items(), reverse=True)
                if sorted_eyes:
                    _, (self.eye_x, self.eye_y, self.eye_width, self.eye_height) = sorted_eyes[0]
                    self.eye_detected = True
                    
                    # Set calibration point at center of eye region
                    self.calibration_point_x = self.eye_x + self.eye_width // 2
                    self.calibration_point_y = self.eye_y + self.eye_height // 2
                    
                    return True
        
        return False
    
    def show_detection_screen(self):
        """Show dyslexia detection/assessment screen."""
        self.clear_screen()
        
        tk.Label(self.root, text="Step 1: Dyslexia Detection", 
                font=("Arial", 20, "bold")).pack(pady=20)
        
        tk.Label(self.root, text="Please read all three texts while we track your eye movements", 
                font=("Arial", 12)).pack(pady=10)
        
        # Load text files
        script_dir = os.path.dirname(os.path.abspath(__file__))
        self.detection_texts = []
        self.detection_text_files = ['text_t1.txt', 'text_t2.txt', 'text_t3.txt']
        self.detection_word_counts = {'text_t1.txt': 71, 'text_t2.txt': 85, 'text_t3.txt': 83}
        
        for text_file in self.detection_text_files:
            text_path = os.path.join(script_dir, text_file)
            try:
                with open(text_path, 'r', encoding='utf-8') as f:
                    self.detection_texts.append(f.read())
            except FileNotFoundError:
                self.detection_texts.append(f"Sample text for {text_file}")
        
        # Current text index
        self.current_text_index = 0
        self.all_detection_eye_data = {}  # Store eye data for each text
        
        # Text display
        text_frame = tk.Frame(self.root)
        text_frame.pack(pady=20, padx=20, fill=tk.BOTH, expand=True)
        
        tk.Label(text_frame, text=f"Text {self.current_text_index + 1} of 3", 
                font=("Arial", 14, "bold")).pack(pady=5)
        
        self.detection_text = tk.Text(text_frame, width=70, height=12, 
                                      font=("Arial", 12), wrap=tk.WORD)
        self.detection_text.insert("1.0", self.detection_texts[self.current_text_index])
        self.detection_text.config(state=tk.DISABLED)
        self.detection_text.pack(pady=10)
        
        # Button frame
        button_frame = tk.Frame(self.root)
        button_frame.pack(pady=20)
        
        # Start detection button
        self.detection_start_btn = tk.Button(button_frame, text="Start Reading", 
                                            command=self.start_detection,
                                            font=("Arial", 12, "bold"),
                                            bg="#2196F3", fg="white",
                                            padx=15, pady=8)
        self.detection_start_btn.pack(side=tk.LEFT, padx=10)
        
        # End reading button (initially disabled)
        self.detection_end_btn = tk.Button(button_frame, text="End Reading", 
                                          command=self.end_current_text_reading,
                                          font=("Arial", 12, "bold"),
                                          bg="#FF5722", fg="white",
                                          padx=15, pady=8,
                                          state=tk.DISABLED)
        self.detection_end_btn.pack(side=tk.LEFT, padx=10)
        
        self.detection_status = tk.Label(self.root, text="", font=("Arial", 11))
        self.detection_status.pack(pady=10)
        
        self.detection_tracking_active = False
    
    def start_detection(self):
        """Start the detection process with eye tracking."""
        self.detection_start_btn.config(state=tk.DISABLED)
        self.detection_end_btn.config(state=tk.NORMAL)
        self.detection_status.config(text="Tracking eye movements... Please read the text naturally. Click 'End Reading' when finished.", fg="blue")
        
        # Initialize eye data for current text
        text_file = self.detection_text_files[self.current_text_index]
        self.current_exercise_eye_data = []
        self.exercise_start_time = time.time()
        self.detection_tracking_active = True
        self.tracking_active = True
        
        # Start tracking thread
        self.tracking_thread = threading.Thread(target=self.track_eyes_during_exercise)
        self.tracking_thread.daemon = True
        self.tracking_thread.start()
    
    def end_current_text_reading(self):
        """End reading for current text and move to next or finish."""
        self.detection_tracking_active = False
        self.tracking_active = False
        
        if self.tracking_thread and self.tracking_thread.is_alive():
            self.tracking_thread.join(timeout=2)
        
        # Store eye data for current text
        text_file = self.detection_text_files[self.current_text_index]
        self.all_detection_eye_data[text_file] = list(self.current_exercise_eye_data)
        
        # Move to next text or finish
        self.current_text_index += 1
        
        if self.current_text_index < len(self.detection_texts):
            # Show next text
            self.detection_text.config(state=tk.NORMAL)
            self.detection_text.delete("1.0", tk.END)
            self.detection_text.insert("1.0", self.detection_texts[self.current_text_index])
            self.detection_text.config(state=tk.DISABLED)
            
            # Update label
            for widget in self.root.winfo_children():
                if isinstance(widget, tk.Frame):
                    for child in widget.winfo_children():
                        if isinstance(child, tk.Label) and "Text" in child.cget("text"):
                            child.config(text=f"Text {self.current_text_index + 1} of 3")
                            break
            
            self.detection_start_btn.config(state=tk.NORMAL)
            self.detection_end_btn.config(state=tk.DISABLED)
            self.detection_status.config(text=f"Text {self.current_text_index} completed. Ready for text {self.current_text_index + 1}.", fg="green")
        else:
            # All texts completed - analyze and predict
            self.finish_detection()
    
    def finish_detection(self):
        """Finish detection and analyze all results."""
        # Calculate features for each text separately using eye_tracking.py methods
        all_task_features = {}
        tasks_info = []
        
        print("\n=== Calculating features for each text separately ===")
        for i, text_file in enumerate(self.detection_text_files):
            text_name = f"Text {i+1}"
            word_count = self.detection_word_counts.get(text_file, 71)
            eye_positions = self.all_detection_eye_data.get(text_file, [])
            
            print(f"\n{text_name} ({text_file}):")
            print(f"  - Eye data points: {len(eye_positions)}")
            print(f"  - Word count: {word_count}")
            
            if eye_positions and len(eye_positions) > 1:
                # Calculate task duration
                task_duration_sec = (eye_positions[-1][0] - eye_positions[0][0]) / 1000.0
                
                # Calculate features using eye_tracking.py method
                task_features = self.calculate_task_features_eye_tracking(eye_positions, task_duration_sec, word_count)
                all_task_features[text_name] = task_features
                tasks_info.append({'name': text_name, 'words': word_count})
                
                print(f"  - Number of Saccades: {task_features.get('n_sacc_trial', 0)}")
                print(f"  - Number of Fixations: {task_features.get('n_fix_trial', 0)}")
                print(f"  - Mean Fixation Duration: {task_features.get('mean_fix_dur_trial', 0):.2f} ms")
                print(f"  - Std Fixation Duration: {task_features.get('std_fix_dur_trial', 0):.2f} ms")
                print(f"  - Max Fixation Duration: {task_features.get('max_fix_dur_trial', 0):.2f} ms")
            else:
                print(f"  - WARNING: No valid eye tracking data for {text_name}")
        
        # Aggregate features: Calculate mean of all three texts for each individual feature
        if all_task_features and len(all_task_features) > 0:
            print("\n=== Calculating mean of all three texts for each feature ===")
            final_features = self.aggregate_features_for_prediction_eye_tracking(all_task_features, tasks_info)
            
            print(f"\nFinal aggregated features (mean across all texts):")
            print(f"  - n_sacc_trial_mean: {final_features.get('n_sacc_trial_mean', 0):.4f}")
            print(f"  - duration_ms_std: {final_features.get('duration_ms_std', 0):.4f}")
            print(f"  - n_sacc_trial_sum: {final_features.get('n_sacc_trial_sum', 0):.4f}")
            print(f"  - duration_ms_max: {final_features.get('duration_ms_max', 0):.4f}")
            print(f"  - duration_ms_mean: {final_features.get('duration_ms_mean', 0):.4f}")
            print(f"  - n_fix_mean: {final_features.get('n_fix_mean', 0):.4f}")
            
            # Make dyslexia prediction
            prediction_result = self.predict_dyslexia(final_features)
            
            # Show results with eye tracking measures
            self.show_detection_results(prediction_result, final_features, all_task_features)
        else:
            messagebox.showerror("Error", "No eye tracking data collected. Please try again.")
            self.show_detection_screen()
    
    def calculate_task_features_eye_tracking(self, positions_with_timestamps, reading_duration_seconds, word_count):
        """Calculate task features exactly as in eye_tracking.py."""
        if not positions_with_timestamps or len(positions_with_timestamps) < 2:
            return {
                'n_sacc_trial': 0,
                'mean_fix_dur_trial': 0,
                'std_fix_dur_trial': 0,
                'max_fix_dur_trial': 0,
                'n_fix_trial': 0
            }
        
        # Get raw eye movement data
        data = np.array(positions_with_timestamps)
        timestamps_ms = data[:, 0]
        x_coords = data[:, 1]
        y_coords = data[:, 2]
        
        # Detect events using IVT
        velocity_threshold = 0.005  # px/ms
        min_event_duration = 20  # ms
        
        fixations, saccades = self.detect_events_ivt_for_detection(
            positions_with_timestamps, velocity_threshold, min_event_duration
        )
        
        total_saccades = len(saccades)
        total_fixations = len(fixations)
        
        # Calculate fixation statistics
        fixation_durations_ms = [f['duration'] for f in fixations]
        if fixation_durations_ms:
            mean_fix_dur_ms = np.mean(fixation_durations_ms)
            std_fix_dur_ms = np.std(fixation_durations_ms)
            max_fix_dur_ms = np.max(fixation_durations_ms)
        else:
            mean_fix_dur_ms = 0.0
            std_fix_dur_ms = 0.0
            max_fix_dur_ms = 0.0
        
        return {
            'n_sacc_trial': total_saccades,
            'mean_fix_dur_trial': mean_fix_dur_ms,
            'std_fix_dur_trial': std_fix_dur_ms,
            'max_fix_dur_trial': max_fix_dur_ms,
            'n_fix_trial': total_fixations
        }
    
    def detect_events_ivt_for_detection(self, positions_with_timestamps, velocity_threshold, min_event_duration):
        """Detect fixations and saccades using IVT algorithm."""
        from eye_tracking_utils import detect_events_ivt
        return detect_events_ivt(positions_with_timestamps, velocity_threshold, min_event_duration)
    
    def aggregate_features_for_prediction_eye_tracking(self, all_task_features, tasks_info):
        """Aggregate features: Calculate mean of all three texts for each individual feature."""
        # Collect all features from all three texts
        all_n_sacc = []
        all_mean_fix_dur = []
        all_std_fix_dur = []
        all_max_fix_dur = []
        all_n_fix = []
        
        # Extract features from each text
        for task_name, features in all_task_features.items():
            all_n_sacc.append(features.get('n_sacc_trial', 0))
            all_mean_fix_dur.append(features.get('mean_fix_dur_trial', 0) / 1000.0)  # Convert to seconds
            all_std_fix_dur.append(features.get('std_fix_dur_trial', 0) / 1000.0)    # Convert to seconds
            all_max_fix_dur.append(features.get('max_fix_dur_trial', 0) / 1000.0)    # Convert to seconds
            all_n_fix.append(features.get('n_fix_trial', 0))
        
        # Calculate mean of all three texts for each feature
        mean_n_sacc = np.mean(all_n_sacc) if all_n_sacc else 0.0
        mean_mean_fix_dur = np.mean(all_mean_fix_dur) if all_mean_fix_dur else 0.0
        mean_std_fix_dur = np.mean(all_std_fix_dur) if all_std_fix_dur else 0.0
        mean_max_fix_dur = np.mean(all_max_fix_dur) if all_max_fix_dur else 0.0
        mean_n_fix = np.mean(all_n_fix) if all_n_fix else 0.0
        
        # Calculate sum of saccades across all texts
        sum_n_sacc = sum(all_n_sacc) if all_n_sacc else 0.0
        
        # Get word counts for each text
        text_characteristics = {
            'Text 1': {'words': 71},
            'Text 2': {'words': 85},
            'Text 3': {'words': 83}
        }
        
        # Calculate total words across all texts
        total_words = sum(text_characteristics.get(f'Text {i+1}', {}).get('words', 0) for i in range(len(all_task_features)))
        
        # Calculate n_sacc_trial_mean: mean saccades per word (using mean of saccades / mean of words)
        # Or use: total saccades / total words
        mean_words = total_words / len(all_task_features) if len(all_task_features) > 0 else 1.0
        n_sacc_trial_mean = mean_n_sacc / mean_words if mean_words > 0 else 0.0
        
        # Alternative: use T1 word count as in original (for compatibility)
        n_sacc_trial_mean_t1 = mean_n_sacc / text_characteristics.get('Text 1', {}).get('words', 71) if text_characteristics.get('Text 1', {}).get('words', 71) > 0 else 0.0
        
        # Use the T1-based calculation for compatibility with model
        n_sacc_trial_mean = n_sacc_trial_mean_t1
        
        # Calculate final features using means across all three texts
        final_features = {
            'n_sacc_trial_mean': n_sacc_trial_mean,
            'duration_ms_std': mean_std_fix_dur,      # Mean of std fixation duration across texts
            'n_sacc_trial_sum': sum_n_sacc,          # Sum of saccades across all texts
            'duration_ms_max': mean_max_fix_dur,      # Mean of max fixation duration across texts
            'duration_ms_mean': mean_mean_fix_dur,    # Mean of mean fixation duration across texts
            'n_fix_mean': mean_n_fix,                 # Mean of number of fixations across texts
            # Also return detailed features for display
            'task_features': {
                'mean_n_sacc': mean_n_sacc,
                'mean_mean_fix_dur': mean_mean_fix_dur,
                'mean_std_fix_dur': mean_std_fix_dur,
                'mean_max_fix_dur': mean_max_fix_dur,
                'mean_n_fix': mean_n_fix
            },
            'all_task_features': all_task_features
        }
        
        return final_features
    
    def track_eyes_during_exercise(self):
        """Track eyes during exercise execution."""
        while (self.tracking_active or self.detection_tracking_active) and self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                break
            
            current_time_ms = (time.time() - self.exercise_start_time) * 1000
            
            if self.eye_detected:
                # Draw green rectangle around eye
                cv2.rectangle(frame, (self.eye_x, self.eye_y), 
                             (self.eye_x + self.eye_width, self.eye_y + self.eye_height), 
                             (0, 255, 0), 2)
                
                roi = frame[self.eye_y:self.eye_y + self.eye_height, 
                           self.eye_x:self.eye_x + self.eye_width]
                
                if roi.size > 0:
                    gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                    gray_roi = cv2.GaussianBlur(gray_roi, (7, 7), 0)
                    _, threshold = cv2.threshold(gray_roi, 70, 255, cv2.THRESH_BINARY_INV)
                    contours, _ = cv2.findContours(threshold, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
                    contours = sorted(contours, key=lambda x: cv2.contourArea(x), reverse=True)
                    
                    if contours:
                        cnt = contours[0]
                        (x, y, w, h) = cv2.boundingRect(cnt)
                        pupil_center_x = self.eye_x + x + int(w/2)
                        pupil_center_y = self.eye_y + y + int(h/2)
                        
                        # Draw calibration point (crosshair) at center of eye region instead of red dot
                        if self.calibration_point_x is not None and self.calibration_point_y is not None:
                            # Draw crosshair at calibration point
                            crosshair_size = 10
                            cv2.line(frame, 
                                   (self.calibration_point_x - crosshair_size, self.calibration_point_y),
                                   (self.calibration_point_x + crosshair_size, self.calibration_point_y),
                                   (0, 255, 255), 2)  # Yellow horizontal line
                            cv2.line(frame,
                                   (self.calibration_point_x, self.calibration_point_y - crosshair_size),
                                   (self.calibration_point_x, self.calibration_point_y + crosshair_size),
                                   (0, 255, 255), 2)  # Yellow vertical line
                            # Draw small circle at center
                            cv2.circle(frame, (self.calibration_point_x, self.calibration_point_y), 3, (0, 255, 255), -1)
                        
                        self.current_exercise_eye_data.append((current_time_ms, pupil_center_x, pupil_center_y))
            
            try:
                cv2.imshow('Eye Tracking', frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    self.tracking_active = False
                    self.detection_tracking_active = False
                    break
            except:
                pass
        
        try:
            cv2.destroyAllWindows()
        except:
            pass
    
    def calculate_eye_features_for_rl(self, eye_positions):
        """Calculate eye features in the format expected by RL system and dyslexia predictor."""
        # Calculate features exactly as in dyslexia_predictor.py
        return calculate_eye_features_for_dyslexia_predictor(eye_positions)
    
    def predict_dyslexia(self, eye_features):
        """
        Predict dyslexia using the XGBoost model trained in dyslexia_predictor.py.
        
        Uses the same prediction method as in dyslexia_predictor.py:
        - Threshold: 0.25
        - Features: n_sacc_trial_mean, duration_ms_std, n_sacc_trial_sum, 
                    duration_ms_max, duration_ms_mean, n_fix_mean
        """
        if not self.dyslexia_model:
            print("Warning: Dyslexia model not loaded")
            return {"prediction": "Model Not Available", "confidence": 0.0, "is_dyslexic": False}
        
        try:
            # Use features exactly as calculated for dyslexia_predictor.py
            # These are the 6 features the model was trained on (from dyslexia_predictor.py line 119)
            model_input = {
                'n_sacc_trial_mean': float(eye_features.get('n_sacc_trial_mean', 0.0)),
                'duration_ms_std': float(eye_features.get('duration_ms_std', 0.0)),
                'n_sacc_trial_sum': float(eye_features.get('n_sacc_trial_sum', 0.0)),
                'duration_ms_max': float(eye_features.get('duration_ms_max', 0.0)),
                'duration_ms_mean': float(eye_features.get('duration_ms_mean', 0.0)),
                'n_fix_mean': float(eye_features.get('n_fix_mean', 0.0))
            }
            
            print(f"\n=== Dyslexia Prediction (using trained model) ===")
            print(f"Input features:")
            for key, value in model_input.items():
                print(f"  {key}: {value:.6f}")
            
            # Create DataFrame with features in correct order (same as training)
            # The model expects these features in this exact order (from dyslexia_predictor.py)
            feature_columns = ['n_sacc_trial_mean', 'duration_ms_std', 'n_sacc_trial_sum', 
                             'duration_ms_max', 'duration_ms_mean', 'n_fix_mean']
            input_df = pd.DataFrame([model_input])[feature_columns]
            
            # Get prediction probabilities (same method as in dyslexia_predictor.py line 201)
            proba = self.dyslexia_model.predict_proba(input_df)[0]
            print(f"\nPrediction probabilities: [Non-Dyslexic: {proba[0]:.4f}, Dyslexic: {proba[1]:.4f}]")
            
            # Use same threshold as in dyslexia_predictor.py (line 203)
            threshold = 0.25
            is_dyslexic = proba[1] >= threshold
            
            prediction_label = "Dyslexic" if is_dyslexic else "Non-Dyslexic"
            confidence = proba[1] * 100
            
            print(f"Threshold: {threshold}")
            print(f"Prediction: {prediction_label} (confidence: {confidence:.2f}%)")
            print("=" * 50)
            
            return {
                "prediction": prediction_label,
                "confidence": confidence,
                "is_dyslexic": is_dyslexic,
                "probabilities": {
                    "non_dyslexic": proba[0] * 100,
                    "dyslexic": proba[1] * 100
                }
            }
        except Exception as e:
            import traceback
            print(f"\n✗ Prediction error: {e}")
            print(f"Traceback: {traceback.format_exc()}")
            return {"prediction": f"Error: {str(e)}", "confidence": 0.0, "is_dyslexic": False}
    
    def show_detection_results(self, prediction_result, eye_features, all_task_features=None):
        """Show detection results with eye tracking measures and proceed to learning plan."""
        self.clear_screen()
        
        # Create scrollable frame
        main_frame = tk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)
        
        canvas = tk.Canvas(main_frame)
        scrollbar = ttk.Scrollbar(main_frame, orient="vertical", command=canvas.yview)
        scrollable_frame = ttk.Frame(canvas)
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        # Title
        tk.Label(scrollable_frame, text="Detection Results", 
                font=("Arial", 20, "bold")).pack(pady=20)
        
        # Prediction
        pred_text = f"Prediction: {prediction_result['prediction']}"
        pred_color = "red" if prediction_result['is_dyslexic'] else "green"
        tk.Label(scrollable_frame, text=pred_text, 
                font=("Arial", 16, "bold"), fg=pred_color).pack(pady=10)
        
        tk.Label(scrollable_frame, text=f"Confidence: {prediction_result['confidence']:.1f}%", 
                font=("Arial", 12)).pack(pady=5)
        
        # Eye Tracking Features Display
        features_frame = ttk.LabelFrame(scrollable_frame, text="Eye Tracking Features", padding="10")
        features_frame.pack(pady=20, padx=20, fill=tk.X)
        
        # Display aggregated features
        tk.Label(features_frame, text="Aggregated Features:", 
                font=("Arial", 12, "bold")).pack(anchor=tk.W, pady=5)
        
        feature_labels = {
            'n_sacc_trial_mean': 'Mean Saccades per Word',
            'duration_ms_std': 'Std Dev of Fixation Duration (s)',
            'n_sacc_trial_sum': 'Total Saccades',
            'duration_ms_max': 'Max Fixation Duration (s)',
            'duration_ms_mean': 'Mean Fixation Duration (s)',
            'n_fix_mean': 'Mean Fixations per Word'
        }
        
        for key, label in feature_labels.items():
            value = eye_features.get(key, 0.0)
            tk.Label(features_frame, 
                    text=f"{label}: {value:.4f}", 
                    font=("Arial", 10)).pack(anchor=tk.W, padx=20, pady=2)
        
        # Display per-text features if available
        if all_task_features:
            tk.Label(scrollable_frame, text="\nPer-Text Features:", 
                    font=("Arial", 12, "bold")).pack(pady=(20, 10))
            
            for i, (task_name, features) in enumerate(all_task_features.items(), 1):
                text_frame = ttk.LabelFrame(scrollable_frame, text=f"{task_name}", padding="10")
                text_frame.pack(pady=10, padx=20, fill=tk.X)
                
                tk.Label(text_frame, 
                        text=f"Number of Saccades: {features.get('n_sacc_trial', 0)}", 
                        font=("Arial", 10)).pack(anchor=tk.W, padx=10, pady=2)
                tk.Label(text_frame, 
                        text=f"Mean Fixation Duration: {features.get('mean_fix_dur_trial', 0):.2f} ms", 
                        font=("Arial", 10)).pack(anchor=tk.W, padx=10, pady=2)
                tk.Label(text_frame, 
                        text=f"Std Fixation Duration: {features.get('std_fix_dur_trial', 0):.2f} ms", 
                        font=("Arial", 10)).pack(anchor=tk.W, padx=10, pady=2)
                tk.Label(text_frame, 
                        text=f"Max Fixation Duration: {features.get('max_fix_dur_trial', 0):.2f} ms", 
                        font=("Arial", 10)).pack(anchor=tk.W, padx=10, pady=2)
                tk.Label(text_frame, 
                        text=f"Number of Fixations: {features.get('n_fix_trial', 0)}", 
                        font=("Arial", 10)).pack(anchor=tk.W, padx=10, pady=2)
        
        # Determine treatment goals based on prediction
        if prediction_result['is_dyslexic']:
            self.treatment_goals = {
                "eye_movement": True,
                "fluency": True,
                "phonological": True
            }
            goals_text = "Treatment Goals: Eye Movement, Fluency, and Phonological Training"
        else:
            self.treatment_goals = {
                "eye_movement": True,
                "fluency": False,
                "phonological": False
            }
            goals_text = "Treatment Goals: Eye Movement Training (Preventive)"
        
        tk.Label(scrollable_frame, text=goals_text, 
                font=("Arial", 11), fg="blue").pack(pady=20)
        
        # Pack canvas and scrollbar
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Continue button (outside scrollable area)
        button_frame = tk.Frame(self.root)
        button_frame.pack(pady=20)
        
        continue_btn = tk.Button(button_frame, text="Continue to Learning Plan", 
                               command=self.show_learning_plan,
                               font=("Arial", 12, "bold"),
                               bg="#4CAF50", fg="white",
                               padx=15, pady=8)
        continue_btn.pack()
        
        # Configure canvas scrolling
        canvas.bind_all("<MouseWheel>", 
                       lambda e: canvas.yview_scroll(int(-1*(e.delta/120)), "units"))
    
    def show_learning_plan(self):
        """Show learning plan and get first RL recommendation."""
        self.clear_screen()
        
        tk.Label(self.root, text="Step 2: Learning Plan", 
                font=("Arial", 20, "bold")).pack(pady=20)
        
        tk.Label(self.root, text="Based on your assessment, we'll create a personalized training plan", 
                font=("Arial", 12)).pack(pady=10)
        
        # Get initial behavior (from detection)
        initial_behavior = {
            "reading_speed_wpm": 100.0,  # Default estimate
            "accuracy": 0.8,  # Default
            "latency_seconds": 1.0  # Default
        }
        
        # Get initial eye features (from detection)
        initial_eye = self.calculate_eye_features_for_rl(self.current_exercise_eye_data)
        
        # Get RL recommendation
        try:
            recommendation = RL.get_recommendation(
                self.user["learner_id"],
                initial_behavior,
                initial_eye,
                candidate_filters=None,
                alpha=1.0
            )
            
            self.current_recommendation_id = recommendation["recommendation_id"]
            self.current_exercise = recommendation["exercise"]
            
            # Show recommended exercise
            exercise_frame = tk.Frame(self.root)
            exercise_frame.pack(pady=30, padx=20, fill=tk.BOTH, expand=True)
            
            tk.Label(exercise_frame, text="Recommended Exercise:", 
                    font=("Arial", 14, "bold")).pack(pady=10)
            
            tk.Label(exercise_frame, 
                    text=f"{self.current_exercise['title']}", 
                    font=("Arial", 16, "bold"), fg="blue").pack(pady=5)
            
            tk.Label(exercise_frame, 
                    text=f"Domain: {self.current_exercise['domain']}", 
                    font=("Arial", 12)).pack(pady=2)
            
            tk.Label(exercise_frame, 
                    text=f"Difficulty: {self.current_exercise['difficulty']}/5", 
                    font=("Arial", 12)).pack(pady=2)
            
            tk.Label(exercise_frame, 
                    text=f"Description: {self.current_exercise['description']}", 
                    font=("Arial", 11), wraplength=600).pack(pady=10)
            
            # Start exercise button
            start_exercise_btn = tk.Button(self.root, text="Start Exercise", 
                                          command=self.start_exercise,
                                          font=("Arial", 14, "bold"),
                                          bg="#FF9800", fg="white",
                                          padx=20, pady=10)
            start_exercise_btn.pack(pady=30)
            
        except Exception as e:
            messagebox.showerror("Error", f"Could not get recommendation: {e}")
            self.show_welcome_screen()
    
    def start_exercise(self):
        """Start the recommended exercise with eye tracking."""
        if not self.current_exercise:
            messagebox.showerror("Error", "No exercise selected")
            return
        
        exercise_id = self.current_exercise['exercise_id']
        exercise_domain = self.current_exercise.get('domain', '')
        
        # Determine if eye tracking should be used
        # Use eye tracking for: oculomotor, fluency, comprehension (reading exercises)
        # Don't use eye tracking for: phonological exercises
        use_eye_tracking = exercise_domain in ['oculomotor', 'fluency', 'comprehension']
        
        # Launch appropriate game based on exercise_id
        # Phoneme segmentation exercises
        if "SEGMENT" in exercise_id or "SEGMENT_TILES" in exercise_id:
            self.launch_phoneme_segmentation_game(use_eye_tracking=False)
        # Letter hunt exercises
        elif "LETTER_HUNT" in exercise_id:
            self.launch_letter_hunt_game(use_eye_tracking=False)  # Phonological, no eye tracking
        # Oculomotor exercises
        elif "OCU" in exercise_id:
            self.launch_oculomotor_game(use_eye_tracking=True)
        # Other phonological exercises (blending, manipulation, etc.)
        elif "PHONO" in exercise_id:
            self.launch_phoneme_segmentation_game(use_eye_tracking=False)  # No eye tracking
        # Fluency exercises
        elif "FLU" in exercise_id:
            self.launch_fluency_exercise(use_eye_tracking=True)
        # Comprehension exercises
        elif "COMP" in exercise_id:
            self.launch_comprehension_exercise(use_eye_tracking=True)
        else:
            # Generic exercise interface - check domain
            self.launch_generic_exercise(use_eye_tracking=use_eye_tracking)
    
    def launch_phoneme_segmentation_game(self, use_eye_tracking=False):
        """Launch the phoneme segmentation game."""
        from exercise_games import PhonemeSegmentationGame
        game_window = tk.Toplevel(self.root)
        game = PhonemeSegmentationGame(game_window, self, self.current_exercise, use_eye_tracking)
        self.exercise_games[self.current_exercise['exercise_id']] = game
    
    def launch_letter_hunt_game(self, use_eye_tracking=False):
        """Launch the letter hunt game."""
        from exercise_games import LetterHuntGame
        game_window = tk.Toplevel(self.root)
        game = LetterHuntGame(game_window, self, self.current_exercise, use_eye_tracking)
        self.exercise_games[self.current_exercise['exercise_id']] = game
    
    def launch_oculomotor_game(self, use_eye_tracking=True):
        """Launch the oculomotor visual target game."""
        from exercise_games import OculomotorGame
        game_window = tk.Toplevel(self.root)
        game = OculomotorGame(game_window, self, self.current_exercise, use_eye_tracking)
        self.exercise_games[self.current_exercise['exercise_id']] = game
    
    def launch_fluency_exercise(self, use_eye_tracking=True):
        """Launch a fluency training exercise."""
        from exercise_games import FluencyExercise
        game_window = tk.Toplevel(self.root)
        game = FluencyExercise(game_window, self, self.current_exercise, use_eye_tracking)
        self.exercise_games[self.current_exercise['exercise_id']] = game
    
    def launch_comprehension_exercise(self, use_eye_tracking=True):
        """Launch a comprehension exercise."""
        from exercise_games import ComprehensionExercise
        game_window = tk.Toplevel(self.root)
        game = ComprehensionExercise(game_window, self, self.current_exercise, use_eye_tracking)
        self.exercise_games[self.current_exercise['exercise_id']] = game
    
    def launch_generic_exercise(self, use_eye_tracking=True):
        """Launch a generic exercise interface."""
        from exercise_games import GenericExercise
        game_window = tk.Toplevel(self.root)
        game = GenericExercise(game_window, self, self.current_exercise, use_eye_tracking)
        self.exercise_games[self.current_exercise['exercise_id']] = game
    
    def complete_exercise(self, behavior_data, measurements_data):
        """Called when exercise is completed. Records outcome and updates RL."""
        # Calculate eye features from tracking during exercise
        # If eye tracking was used, calculate features; otherwise use defaults
        if self.current_exercise_eye_data and len(self.current_exercise_eye_data) > 0:
            # Estimate word count from exercise
            estimated_words = measurements_data.get('words_processed', max(1, len(self.current_exercise_eye_data) / 200))
            eye_features = calculate_eye_features_for_dyslexia_predictor(self.current_exercise_eye_data, estimated_words)
            
            # Also calculate RL-compatible features
            eye_features_rl = calculate_eye_features_for_rl(self.current_exercise_eye_data, estimated_words)
            # Merge both feature sets
            eye_features.update(eye_features_rl)
        else:
            # No eye tracking data - use defaults
            eye_features = {
                "duration_ms_mean": 0.0,
                "duration_ms_std": 0.0,
                "n_fix_mean": 0.0,
                "n_sacc_trial_mean": 0.0,
                "regression_rate": 0.0,
                "gaze_stability": 0.5
            }
        
        # Record outcome in RL system
        try:
            result = RL.record_outcome(
                self.current_recommendation_id,
                behavior_data,
                eye_features,
                measurements_data
            )
            
            # Show completion message
            messagebox.showinfo("Exercise Complete", 
                              f"Exercise completed! Reward: {result['reward']:.2f}")
            
            # Get next recommendation
            self.get_next_exercise(behavior_data, eye_features)
            
        except Exception as e:
            messagebox.showerror("Error", f"Could not record outcome: {e}")
    
    def get_next_exercise(self, behavior_data, eye_features):
        """Get next exercise recommendation from RL."""
        try:
            recommendation = RL.get_recommendation(
                self.user["learner_id"],
                behavior_data,
                eye_features,
                candidate_filters=None,
                alpha=1.0
            )
            
            self.current_recommendation_id = recommendation["recommendation_id"]
            self.current_exercise = recommendation["exercise"]
            
            # Ask if user wants to continue
            response = messagebox.askyesno("Next Exercise", 
                                           f"Next recommended: {self.current_exercise['title']}\n\n"
                                           "Would you like to continue?")
            
            if response:
                self.start_exercise()
            else:
                self.show_welcome_screen()
                
        except Exception as e:
            messagebox.showerror("Error", f"Could not get next recommendation: {e}")
            self.show_welcome_screen()
    
    def start_eye_tracking_for_exercise(self):
        """Start eye tracking for current exercise."""
        self.current_exercise_eye_data = []
        self.exercise_start_time = time.time()
        self.tracking_active = True
        
        self.tracking_thread = threading.Thread(target=self.track_eyes_during_exercise)
        self.tracking_thread.daemon = True
        self.tracking_thread.start()
    
    def stop_eye_tracking_for_exercise(self):
        """Stop eye tracking for current exercise."""
        self.tracking_active = False
        if self.tracking_thread and self.tracking_thread.is_alive():
            self.tracking_thread.join(timeout=2)
    
    def on_closing(self):
        """Handle window closing."""
        self.tracking_active = False
        if self.tracking_thread and self.tracking_thread.is_alive():
            self.tracking_thread.join(timeout=1)
        self.cleanup_webcam()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = IntegratedDyslexiaSystem(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()

