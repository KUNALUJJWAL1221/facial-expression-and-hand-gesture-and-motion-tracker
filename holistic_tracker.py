from face_detector import FaceDetector
from hand_detector import HandDetector
from expression_recognition import FaceExpressionRecognizer

class HolisticTracker:
    """
    A facade class that wraps FaceDetector, HandDetector, and FaceExpressionRecognizer
    to emulate a unified holistic tracking pipeline.
    It processes BGR images in one call and returns structured face and hand details.
    """
    def __init__(self, max_hands=2, detection_con=0.6, track_con=0.6):
        """
        Initializes the unified Holistic tracker.
        
        Args:
            max_hands (int): Maximum number of hands to detect.
            detection_con (float): Minimum confidence threshold for models.
            track_con (float): Minimum presence/tracking confidence.
        """
        # Instantiate model detector modules
        self.face_detector = FaceDetector(max_faces=2, detection_con=detection_con, track_con=track_con)
        self.hand_detector = HandDetector(max_hands=max_hands, detection_con=detection_con, track_con=track_con)
        
        # Instantiate rule-based facial expression recognizer
        self.expression_recognizer = FaceExpressionRecognizer()

    def process(self, img):
        """
        Runs both face mesh and hand tracking models on the input image.
        
        Args:
            img (numpy.ndarray): The BGR frame from OpenCV camera.
            
        Returns:
            dict: A combined tracking result structured as:
                  {
                      "face": {
                          "bbox": (xmin, ymin, w, h),
                          "landmarks_px": [[x, y, z], ...],
                          "landmarks": [[x_norm, y_norm, z_norm], ...],
                          "expression": str
                      } or None,
                      "hands": [
                          {
                              "landmarks": [[x, y, z], ...],
                              "landmarks_norm": [[x_n, y_n, z_n], ...],
                              "label": "Left" or "Right",
                              "bbox": (xmin, ymin, w, h)
                          },
                          ...
                      ]
                  }
        """
        # 1. Run Face tracking
        face_result = self.face_detector.find_prominent_face(img)
        face_info = None
        
        if face_result:
            # Classify facial expression
            expression = self.expression_recognizer.recognize_expression(face_result)
            face_info = {
                "bbox": face_result["bbox"],
                "landmarks_px": face_result["landmarks_px"],
                "landmarks": face_result["landmarks"],
                "expression": expression
            }
            
        # 2. Run Hand tracking (flip_handedness=True is standard for mirrored webcam view)
        hands_result = self.hand_detector.find_hands(img, flip_handedness=True)
        
        return {
            "face": face_info,
            "hands": hands_result
        }
