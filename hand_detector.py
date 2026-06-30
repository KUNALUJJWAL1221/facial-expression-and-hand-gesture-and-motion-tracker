import os
import urllib.request
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

class HandDetector:
    """
    A class to encapsulate MediaPipe's Hand tracking functionality
    using the modern Tasks API (HandLandmarker).
    It processes images to find hand landmarks, calculate bounding boxes,
    and determine handedness.
    """
    def __init__(self, mode=False, max_hands=2, detection_con=0.7, track_con=0.7):
        """
        Initializes the MediaPipe Tasks HandLandmarker.
        
        Args:
            mode (bool): Unused in modern Tasks API (always optimized).
            max_hands (int): Maximum number of hands to detect.
            detection_con (float): Minimum confidence value ([0.0, 1.0]) for hand detection.
            track_con (float): Minimum confidence value ([0.0, 1.0]) for hand tracking/presence.
        """
        self.max_hands = max_hands
        self.detection_con = detection_con
        self.track_con = track_con

        # Configure self-healing download of the required model asset
        self.model_path = "hand_landmarker.task"
        self._download_model_if_missing()

        # Initialize the modern HandLandmarker
        base_options = python.BaseOptions(model_asset_path=self.model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=self.max_hands,
            min_hand_detection_confidence=self.detection_con,
            min_hand_presence_confidence=self.track_con
        )
        self.detector = vision.HandLandmarker.create_from_options(options)

    def _download_model_if_missing(self):
        """
        Downloads the official hand_landmarker.task model file if it is not present.
        """
        if not os.path.exists(self.model_path):
            print("[INFO] MediaPipe hand landmarker model file 'hand_landmarker.task' not found.")
            print("[INFO] Downloading model file from Google storage...")
            url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
            try:
                # Open a request stream to fetch the model
                urllib.request.urlretrieve(url, self.model_path)
                print("[INFO] Model downloaded successfully and saved as 'hand_landmarker.task'.")
            except Exception as e:
                print(f"[ERROR] Failed to download model programmatically: {e}")
                print("[ERROR] Please download it manually from: https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")

    def find_hands(self, img, flip_handedness=True):
        """
        Processes the image and extracts hand details (landmarks, handedness, bounding boxes).
        
        Args:
            img (numpy.ndarray): The input BGR image from OpenCV.
            flip_handedness (bool): Swap Left/Right labels to compensate for mirrored camera feed.
            
        Returns:
            list: A list of dictionaries, one for each detected hand.
                  Each dictionary contains:
                    - "landmarks": list of [x, y, z] in pixel coordinates.
                    - "landmarks_norm": list of [x, y, z] in normalized (0-1) coordinates.
                    - "label": "Left" or "Right" hand label.
                    - "bbox": (xmin, ymin, w, h) bounding box coordinates.
        """
        # Convert the frame to RGB format
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Wrap the frame in a MediaPipe Image object
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
        
        # Perform detection
        result = self.detector.detect(mp_image)
        
        detected_hands = []
        
        if result.hand_landmarks:
            h, w, _ = img.shape
            
            for hand_idx, hand_lms in enumerate(result.hand_landmarks):
                # 1. Extract landmarks (both normalized and pixel-level)
                lms_pixel = []
                lms_norm = []
                xs_px = []
                ys_px = []
                
                for lm in hand_lms:
                    # Normalized coordinates
                    lms_norm.append([lm.x, lm.y, lm.z])
                    
                    # Convert to pixel coordinates
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    lms_pixel.append([cx, cy, lm.z])
                    
                    xs_px.append(cx)
                    ys_px.append(cy)
                
                # 2. Extract Bounding Box
                xmin, xmax = min(xs_px), max(xs_px)
                ymin, ymax = min(ys_px), max(ys_px)
                bbox_w, bbox_h = xmax - xmin, ymax - ymin
                bbox = (xmin, ymin, bbox_w, bbox_h)
                
                # 3. Determine Handedness (Left/Right)
                # Modern Tasks API structures handedness as a List[List[Category]].
                # We access the first classification Category object for this hand.
                mp_label = result.handedness[hand_idx][0].category_name
                
                if flip_handedness:
                    label = "Right" if mp_label == "Left" else "Left"
                else:
                    label = mp_label
                
                # Pack hand details
                hand_info = {
                    "landmarks": lms_pixel,
                    "landmarks_norm": lms_norm,
                    "label": label,
                    "bbox": bbox
                }
                detected_hands.append(hand_info)
                
        return detected_hands
