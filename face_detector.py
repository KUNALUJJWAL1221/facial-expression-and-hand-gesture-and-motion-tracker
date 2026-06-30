import os
import urllib.request
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

class FaceDetector:
    """
    A class to encapsulate MediaPipe's Face Mesh functionality
    using the modern Tasks API (FaceLandmarker).
    It processes images to find face landmarks, selects the most prominent face,
    and returns its landmarks and bounding box.
    """
    def __init__(self, max_faces=4, detection_con=0.5, track_con=0.5):
        """
        Initializes the MediaPipe Tasks FaceLandmarker.
        
        Args:
            max_faces (int): Maximum number of faces to detect before selecting the prominent one.
            detection_con (float): Minimum confidence value ([0.0, 1.0]) for face detection.
            track_con (float): Minimum confidence value ([0.0, 1.0]) for face presence.
        """
        self.max_faces = max_faces
        self.detection_con = detection_con
        self.track_con = track_con

        # Configure self-healing download of the required model asset
        self.model_path = "face_landmarker.task"
        self._download_model_if_missing()

        # Initialize the modern FaceLandmarker
        base_options = python.BaseOptions(model_asset_path=self.model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_faces=self.max_faces,
            min_face_detection_confidence=self.detection_con,
            min_face_presence_confidence=self.track_con,
            output_face_blendshapes=False, # We don't need blendshapes as we do rule-based geometry
            output_facial_transformation_matrixes=False
        )
        self.detector = vision.FaceLandmarker.create_from_options(options)

    def _download_model_if_missing(self):
        """
        Downloads the official face_landmarker.task model file if it is not present.
        """
        if not os.path.exists(self.model_path):
            print("[INFO] MediaPipe face landmarker model file 'face_landmarker.task' not found.")
            print("[INFO] Downloading face model file from Google storage (approx. 28MB)...")
            url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
            try:
                # Open a request stream to fetch the model
                urllib.request.urlretrieve(url, self.model_path)
                print("[INFO] Face model downloaded successfully and saved as 'face_landmarker.task'.")
            except Exception as e:
                print(f"[ERROR] Failed to download face model programmatically: {e}")
                print("[ERROR] Please download it manually from: https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task")

    def find_prominent_face(self, img):
        """
        Processes the image and extracts landmarks for the most prominent face.
        
        Args:
            img (numpy.ndarray): The input BGR image from OpenCV.
            
        Returns:
            dict or None: A dictionary containing details of the prominent face:
                          - "landmarks": list of [x, y, z] in normalized (0-1) coordinates.
                          - "landmarks_px": list of [x, y, z] in pixel coordinates.
                          - "bbox": (xmin, ymin, w, h) bounding box coordinates.
                          Returns None if no face is detected.
        """
        # Convert the frame to RGB format
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Wrap the frame in a MediaPipe Image object
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
        
        # Perform detection
        result = self.detector.detect(mp_image)
        
        if not result.face_landmarks:
            return None
            
        h, w, _ = img.shape
        prominent_face = None
        max_area = -1
        
        # 1. Process all detected faces and find the most prominent one (largest bounding box area)
        for face_lms in result.face_landmarks:
            xs_px = []
            ys_px = []
            lms_pixel = []
            lms_norm = []
            
            for lm in face_lms:
                # Normalized coordinates
                lms_norm.append([lm.x, lm.y, lm.z])
                
                # Convert to pixel coordinates
                cx, cy = int(lm.x * w), int(lm.y * h)
                lms_pixel.append([cx, cy, lm.z])
                
                xs_px.append(cx)
                ys_px.append(cy)
            
            # Calculate Bounding Box
            xmin, xmax = min(xs_px), max(xs_px)
            ymin, ymax = min(ys_px), max(ys_px)
            bbox_w, bbox_h = xmax - xmin, ymax - ymin
            area = bbox_w * bbox_h
            
            face_info = {
                "landmarks": lms_norm,
                "landmarks_px": lms_pixel,
                "bbox": (xmin, ymin, bbox_w, bbox_h),
                "area": area
            }
            
            if area > max_area:
                max_area = area
                prominent_face = face_info
                
        return prominent_face
