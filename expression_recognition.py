import numpy as np

class FaceExpressionRecognizer:
    """
    A rule-based classifier that recognizes facial expressions using geometric features
    extracted from Face Mesh landmarks.
    It calculates relative ratios of mouth, eye, and eyebrow positions to classify
    expressions into: angry, happy, sad, surprise, shocked, or normal.
    """
    
    # Key MediaPipe Face Mesh landmark indices
    # Left/Right anatomical references (mirrored or non-mirrored coordinate systems)
    L_EYE_TOP = 386
    L_EYE_BOTTOM = 374
    L_EYE_INNER = 362
    L_EYE_OUTER = 263

    R_EYE_TOP = 159
    R_EYE_BOTTOM = 145
    R_EYE_INNER = 133
    R_EYE_OUTER = 33

    L_BROW_TOP = 282
    L_BROW_INNER = 285
    R_BROW_TOP = 52
    R_BROW_INNER = 55

    MOUTH_L_CORNER = 291
    MOUTH_R_CORNER = 61
    MOUTH_TOP_LIP = 13
    MOUTH_BOTTOM_LIP = 14
    
    NOSE_TIP = 1

    def __init__(self):
        pass

    def _dist(self, p1, p2):
        """Calculates 2D Euclidean distance between two landmark points."""
        return np.linalg.norm(np.array(p1[:2]) - np.array(p2[:2]))

    def recognize_expression(self, face_info):
        """
        Extracts ratios and classifies the primary face's expression.
        
        Args:
            face_info (dict): Prominent face details containing 'landmarks_px'.
            
        Returns:
            str: The classified expression ('happy', 'sad', 'angry', 'surprise', 'shocked', 'normal').
        """
        if not face_info or "landmarks_px" not in face_info:
            return "normal"
            
        lms = face_info["landmarks_px"]
        
        # 1. Mouth Opening Ratio (MOR)
        # Vertical inner lip distance / horizontal mouth width.
        # High value indicates wide-open mouth (shocked or surprise).
        mouth_w = self._dist(lms[self.MOUTH_L_CORNER], lms[self.MOUTH_R_CORNER])
        mouth_h = self._dist(lms[self.MOUTH_TOP_LIP], lms[self.MOUTH_BOTTOM_LIP])
        mor = mouth_h / max(1.0, mouth_w)

        # 2. Eye Aspect Ratio (EAR)
        # Average of vertical opening / horizontal width for both eyes.
        # Squinting/angry eyes have a low EAR; surprised/shocked eyes have a high EAR.
        eye_l_w = self._dist(lms[self.L_EYE_INNER], lms[self.L_EYE_OUTER])
        eye_l_h = self._dist(lms[self.L_EYE_TOP], lms[self.L_EYE_BOTTOM])
        ear_l = eye_l_h / max(1.0, eye_l_w)

        eye_r_w = self._dist(lms[self.R_EYE_INNER], lms[self.R_EYE_OUTER])
        eye_r_h = self._dist(lms[self.R_EYE_TOP], lms[self.R_EYE_BOTTOM])
        ear_r = eye_r_h / max(1.0, eye_r_w)

        ear = (ear_l + ear_r) / 2.0

        # 3. Eyebrow Raise Ratio (ER)
        # Average distance from eyebrow top to eye top, normalized by eye width.
        # High values indicate raised eyebrows (surprise/shock).
        er_l = self._dist(lms[self.L_BROW_TOP], lms[self.L_EYE_TOP]) / max(1.0, eye_l_w)
        er_r = self._dist(lms[self.R_BROW_TOP], lms[self.R_EYE_TOP]) / max(1.0, eye_r_w)
        er = (er_l + er_r) / 2.0

        # 4. Eyebrow Frown / Inner Brow Distance (IBD)
        # Distance between inner eyebrows, normalized by distance between eye outer corners.
        # Lower values indicate eyebrows pulled together (anger or sadness).
        eye_dist = self._dist(lms[self.L_EYE_OUTER], lms[self.R_EYE_OUTER])
        ib_dist = self._dist(lms[self.L_BROW_INNER], lms[self.R_BROW_INNER])
        ibd = ib_dist / max(1.0, eye_dist)

        # 5. Smile Ratio (SR)
        # Vertical offset of mouth corners relative to lip center, normalized by mouth width.
        # In image coordinates, Y points down. So center_y - corners_y is POSITIVE for raised corners (smile).
        # Negative values indicate pulled down corners (frown).
        mouth_center_y = (lms[self.MOUTH_TOP_LIP][1] + lms[self.MOUTH_BOTTOM_LIP][1]) / 2.0
        mouth_corners_y = (lms[self.MOUTH_L_CORNER][1] + lms[self.MOUTH_R_CORNER][1]) / 2.0
        sr = (mouth_center_y - mouth_corners_y) / max(1.0, mouth_w)

        # 6. Cascading Rule-Based Classification logic
        # Thresholds are calibrated based on face geometry aspect-ratio standard deviations.
        
        # A. Shocked: extremely open mouth and wide-open eyes.
        if mor > 0.45 and ear > 0.28:
            return "shocked"
            
        # B. Surprise: open mouth and raised eyebrows.
        elif mor > 0.24 and er > 0.98:
            return "surprise"
            
        # C. Happy: mouth corners curved upward.
        elif sr > 0.038:
            return "happy"
            
        # D. Sad: mouth corners curved downward (frown).
        elif sr < -0.038:
            return "sad"
            
        # E. Angry: eyebrows pulled closely together and lowered (frown).
        elif ibd < 0.16 and er < 0.65:
            return "angry"
            
        # F. Normal: Default resting state.
        else:
            return "normal"
            
    def get_metrics_debug(self, face_info):
        """Helper function to print values for calibration/debugging."""
        if not face_info or "landmarks_px" not in face_info:
            return {}
        lms = face_info["landmarks_px"]
        mouth_w = self._dist(lms[self.MOUTH_L_CORNER], lms[self.MOUTH_R_CORNER])
        mouth_h = self._dist(lms[self.MOUTH_TOP_LIP], lms[self.MOUTH_BOTTOM_LIP])
        mor = mouth_h / max(1.0, mouth_w)
        eye_l_w = self._dist(lms[self.L_EYE_INNER], lms[self.L_EYE_OUTER])
        eye_l_h = self._dist(lms[self.L_EYE_TOP], lms[self.L_EYE_BOTTOM])
        eye_r_w = self._dist(lms[self.R_EYE_INNER], lms[self.R_EYE_OUTER])
        eye_r_h = self._dist(lms[self.R_EYE_TOP], lms[self.R_EYE_BOTTOM])
        ear = ((eye_l_h / max(1.0, eye_l_w)) + (eye_r_h / max(1.0, eye_r_w))) / 2.0
        er_l = self._dist(lms[self.L_BROW_TOP], lms[self.L_EYE_TOP]) / max(1.0, eye_l_w)
        er_r = self._dist(lms[self.R_BROW_TOP], lms[self.R_EYE_TOP]) / max(1.0, eye_r_w)
        er = (er_l + er_r) / 2.0
        eye_dist = self._dist(lms[self.L_EYE_OUTER], lms[self.R_EYE_OUTER])
        ib_dist = self._dist(lms[self.L_BROW_INNER], lms[self.R_BROW_INNER])
        ibd = ib_dist / max(1.0, eye_dist)
        mouth_center_y = (lms[self.MOUTH_TOP_LIP][1] + lms[self.MOUTH_BOTTOM_LIP][1]) / 2.0
        mouth_corners_y = (lms[self.MOUTH_L_CORNER][1] + lms[self.MOUTH_R_CORNER][1]) / 2.0
        sr = (mouth_center_y - mouth_corners_y) / max(1.0, mouth_w)
        
        return {"MOR": mor, "EAR": ear, "ER": er, "IBD": ibd, "SR": sr}
