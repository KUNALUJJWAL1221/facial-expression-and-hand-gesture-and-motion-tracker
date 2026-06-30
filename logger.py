import csv
import os
from datetime import datetime

class GestureLogger:
    """
    A class to handle logging of recognized hand gestures and facial expressions
    with timestamps to a CSV file.
    It filters duplicate sequential frames to log only when a state transition occurs.
    """
    def __init__(self, filename="gesture_log.csv"):
        """
        Initializes the logger and creates the log file with headers if it does not exist.
        
        Args:
            filename (str): Path to the output CSV file.
        """
        self.filename = filename
        
        # Track the last logged state of the frame to avoid duplicate sequential logs
        self.last_state = {
            "Left": "None",
            "Right": "None",
            "Face": "None"
        }
        
        # Initialize the CSV file with headers if it's new
        if not os.path.exists(self.filename):
            try:
                with open(self.filename, mode='w', newline='', encoding='utf-8') as f:
                    writer = csv.writer(f)
                    writer.writerow(["Timestamp", "Left_Gesture", "Right_Gesture", "Face_Expression"])
                print(f"[INFO] Created log file: {self.filename}")
            except Exception as e:
                print(f"[ERROR] Could not initialize log file: {e}")

    def log_state(self, left_gesture, right_gesture, face_expression):
        """
        Logs the current frame state to the CSV file if it's different from the last logged state.
        
        Args:
            left_gesture (str or None): Left hand gesture name.
            right_gesture (str or None): Right hand gesture name.
            face_expression (str or None): Face expression name.
        """
        # Convert None to string "None" for consistent matching
        left = left_gesture if left_gesture else "None"
        right = right_gesture if right_gesture else "None"
        face = face_expression if face_expression else "None"
        
        # Check if any part of the frame state has changed
        if (left != self.last_state["Left"] or 
            right != self.last_state["Right"] or 
            face != self.last_state["Face"]):
            
            # Update cache
            self.last_state["Left"] = left
            self.last_state["Right"] = right
            self.last_state["Face"] = face
            
            # Calculate timestamp with millisecond precision
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]  # YYYY-MM-DD HH:MM:SS.mmm
            
            try:
                with open(self.filename, mode='a', newline='', encoding='utf-8') as f:
                    writer = csv.writer(f)
                    writer.writerow([timestamp, left, right, face])
                print(f"[LOG] {timestamp} | Left Hand: {left:12s} | Right Hand: {right:12s} | Face: {face}")
            except Exception as e:
                print(f"[ERROR] Failed to log state to CSV: {e}")

    def reset_state(self):
        """
        Resets the last logged state cache.
        Useful when tracking is paused, resumed, or when hands/faces leave the camera viewport.
        """
        self.last_state = {
            "Left": "None",
            "Right": "None",
            "Face": "None"
        }
