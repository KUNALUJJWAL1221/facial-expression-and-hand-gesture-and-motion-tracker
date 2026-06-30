import numpy as np
import time
from collections import deque

class GestureClassifier:
    """
    A class to classify static and dynamic hand gestures using MediaPipe landmarks.
    It implements mathematical checks (angles, distances) for static gestures,
    and a sliding window history for dynamic gestures.
    """
    def __init__(self, history_len=30, swipe_threshold=0.25, wave_dir_changes=3):
        """
        Initializes the classifier.
        
        Args:
            history_len (int): Length of the history buffer for tracking dynamic gestures.
            swipe_threshold (float): Horizontal displacement threshold for a swipe (normalized width).
            wave_dir_changes (int): Minimum horizontal direction changes to classify a wave.
        """
        self.history_len = history_len
        self.swipe_threshold = swipe_threshold
        self.wave_dir_changes = wave_dir_changes
        
        # History buffers for dynamic gestures, separate for Left and Right hands
        # Stores tuples of (x, y, timestamp) where x, y are normalized coordinates
        self.histories = {
            "Left": deque(maxlen=self.history_len),
            "Right": deque(maxlen=self.history_len)
        }
        
        # Keep track of active dynamic gestures to show them for a short duration (cooldown/hold)
        self.active_dynamic_gesture = {
            "Left": {"gesture": None, "end_time": 0.0},
            "Right": {"gesture": None, "end_time": 0.0}
        }
        
        # Duration (seconds) to display a dynamic gesture after detection
        self.display_duration = 0.8

    @staticmethod
    def _calculate_angle(p1, p2, p3):
        """
        Calculates the angle (in degrees) at joint p2 between vectors p2->p1 and p2->p3.
        """
        v1 = np.array(p1) - np.array(p2)
        v2 = np.array(p3) - np.array(p2)
        
        dot_product = np.dot(v1, v2)
        norm_v1 = np.linalg.norm(v1)
        norm_v2 = np.linalg.norm(v2)
        
        if norm_v1 == 0 or norm_v2 == 0:
            return 0.0
            
        cos_angle = dot_product / (norm_v1 * norm_v2)
        # Avoid floating point representation errors outside [-1, 1]
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        
        angle = np.arccos(cos_angle)
        return np.degrees(angle)

    @staticmethod
    def _calculate_distance(p1, p2):
        """Calculates Euclidean distance between two points in 3D space."""
        return np.linalg.norm(np.array(p1) - np.array(p2))

    def _get_finger_states(self, lms):
        """
        Determines whether each finger is open or folded.
        
        Returns:
            list of bool: [thumb_open, index_open, middle_open, ring_open, pinky_open]
        """
        # Define a hand scale based on a stable skeleton distance (Wrist 0 to Middle MCP 9)
        hand_scale = self._calculate_distance(lms[0], lms[9])
        if hand_scale == 0:
            hand_scale = 1.0

        # Calculate joint angles for the 4 fingers (Index, Middle, Ring, Pinky)
        # We check both the PIP joint and DIP joint.
        # Index: 5 (MCP), 6 (PIP), 7 (DIP), 8 (TIP)
        index_pip_ang = self._calculate_angle(lms[5], lms[6], lms[7])
        index_dip_ang = self._calculate_angle(lms[6], lms[7], lms[8])
        
        # Middle: 9 (MCP), 10 (PIP), 11 (DIP), 12 (TIP)
        middle_pip_ang = self._calculate_angle(lms[9], lms[10], lms[11])
        middle_dip_ang = self._calculate_angle(lms[10], lms[11], lms[12])
        
        # Ring: 13 (MCP), 14 (PIP), 15 (DIP), 16 (TIP)
        ring_pip_ang = self._calculate_angle(lms[13], lms[14], lms[15])
        ring_dip_ang = self._calculate_angle(lms[14], lms[15], lms[16])
        
        # Pinky: 17 (MCP), 18 (PIP), 19 (DIP), 20 (TIP)
        pinky_pip_ang = self._calculate_angle(lms[17], lms[18], lms[19])
        pinky_dip_ang = self._calculate_angle(lms[18], lms[19], lms[20])

        # Finger is open if PIP and DIP are relatively straight (>130 degrees)
        # AND its tip is further from the wrist than the PIP joint.
        index_open = (index_pip_ang > 130 and index_dip_ang > 130) and (self._calculate_distance(lms[0], lms[8]) > self._calculate_distance(lms[0], lms[6]))
        middle_open = (middle_pip_ang > 130 and middle_dip_ang > 130) and (self._calculate_distance(lms[0], lms[12]) > self._calculate_distance(lms[0], lms[10]))
        ring_open = (ring_pip_ang > 130 and ring_dip_ang > 130) and (self._calculate_distance(lms[0], lms[16]) > self._calculate_distance(lms[0], lms[14]))
        pinky_open = (pinky_pip_ang > 130 and pinky_dip_ang > 130) and (self._calculate_distance(lms[0], lms[20]) > self._calculate_distance(lms[0], lms[18]))

        # Thumb: 1 (CMC), 2 (MCP), 3 (IP), 4 (TIP)
        # Check angle at IP joint (2-3-4) and distance from Thumb Tip (4) to Index MCP (5)
        thumb_ip_ang = self._calculate_angle(lms[2], lms[3], lms[4])
        thumb_index_dist = self._calculate_distance(lms[4], lms[5]) / hand_scale
        
        # The thumb is open if its joint is straight and it's extended laterally (far from Index MCP)
        thumb_open = (thumb_ip_ang > 135) and (thumb_index_dist > 0.38)

        return [thumb_open, index_open, middle_open, ring_open, pinky_open]

    def _detect_dynamic_gestures(self, label):
        """
        Analyzes the motion history of a hand to detect Swipe Left, Swipe Right, or Wave.
        """
        history = self.histories[label]
        if len(history) < 5:
            return None

        # Extract coordinates and times
        xs = [pt[0] for pt in history]
        ys = [pt[1] for pt in history]
        ts = [pt[2] for pt in history]

        total_time = ts[-1] - ts[0]
        if total_time < 0.05 or total_time > 1.0:
            return None

        # 1. Check for Wave (Multiple rapid direction changes along X-axis)
        # Compute horizontal changes
        dxs = np.diff(xs)
        # Keep track of direction signs, filtering out tiny noise changes
        directions = []
        for dx in dxs:
            if abs(dx) > 0.005:
                directions.append(1 if dx > 0 else -1)
                
        # Count sign changes
        dir_changes = 0
        for i in range(1, len(directions)):
            if directions[i] != directions[i-1]:
                dir_changes += 1
                
        if dir_changes >= self.wave_dir_changes:
            # Check that vertical movement is not dominating
            total_y_range = max(ys) - min(ys)
            total_x_range = max(xs) - min(xs)
            if total_x_range > 0.08 and total_x_range > total_y_range * 0.8:
                return "Wave"

        # 2. Check for Swipes (Rapid movement in one direction)
        delta_x = xs[-1] - xs[0]
        delta_y = ys[-1] - ys[0]
        
        # Swipe should be predominantly horizontal
        if abs(delta_x) > self.swipe_threshold and abs(delta_y) < abs(delta_x) * 0.6:
            # In mirrored view:
            # - Moving physical hand to the right means x-value increases (Swipe Right)
            # - Moving physical hand to the left means x-value decreases (Swipe Left)
            if delta_x > 0:
                return "Swipe Right"
            else:
                return "Swipe Left"

        return None

    def classify(self, hand_info):
        """
        Classifies the gesture for a given hand.
        
        Args:
            hand_info (dict): Hand details containing 'landmarks' and 'landmarks_norm'.
            
        Returns:
            str: Classified gesture name.
        """
        lms_norm = hand_info["landmarks_norm"]
        label = hand_info["label"]
        current_time = time.time()
        
        # 1. Update motion history using the hand center (Middle finger MCP, landmark 9)
        # Normalized coordinates are used to make dynamic detection size-independent
        center_x = lms_norm[9][0]
        center_y = lms_norm[9][1]
        self.histories[label].append((center_x, center_y, current_time))

        # Prune points older than 0.5 seconds to maintain responsiveness
        while len(self.histories[label]) > 0 and current_time - self.histories[label][0][2] > 0.5:
            self.histories[label].popleft()

        # 2. Check if a dynamic gesture is currently locked in display cooldown
        active_dyn = self.active_dynamic_gesture[label]
        if active_dyn["gesture"] is not None:
            if current_time < active_dyn["end_time"]:
                return active_dyn["gesture"]
            else:
                # Cooldown expired, clear active dynamic gesture
                active_dyn["gesture"] = None

        # 3. Check for new dynamic gestures
        detected_dyn = self.detect_dynamic_gestures_safely(label)
        if detected_dyn:
            active_dyn["gesture"] = detected_dyn
            active_dyn["end_time"] = current_time + self.display_duration
            # Clear history after detection to prevent repeated triggers
            self.histories[label].clear()
            return detected_dyn

        # 4. Classify Static Gestures
        # Get open/closed state of each finger
        states = self._get_finger_states(lms_norm)
        thumb, index, middle, ring, pinky = states
        
        hand_scale = self._calculate_distance(lms_norm[0], lms_norm[9])
        if hand_scale == 0:
            hand_scale = 1.0

        # Pinch Check: Distance between Thumb Tip (4) and Index Tip (8)
        # Normalizing by hand scale ensures distance threshold works for any hand-to-camera distance
        thumb_index_dist = self._calculate_distance(lms_norm[4], lms_norm[8]) / hand_scale

        # Define specific heuristics for static gestures:
        
        # A. OK Sign
        if thumb_index_dist < 0.15 and middle and ring and pinky:
            return "OK Sign"
            
        # B. Open Palm
        if thumb and index and middle and ring and pinky:
            return "Open Palm"
            
        # C. Thumbs Up
        # Thumb is open, others closed, and thumb points upwards relative to wrist/MCP
        if thumb and not index and not middle and not ring and not pinky:
            # Check vertical orientation: Thumb Tip y (4) should be higher up than Thumb MCP y (2) and Wrist y (0)
            # In image space, higher up means smaller Y coordinate
            if lms_norm[4][1] < lms_norm[2][1] and lms_norm[4][1] < lms_norm[0][1]:
                return "Thumbs Up"
                
        # D. Thumbs Down
        # Thumb is open, others closed, and thumb points downwards relative to wrist/MCP
        if thumb and not index and not middle and not ring and not pinky:
            # Check vertical orientation: Thumb Tip y (4) should be lower down than Thumb MCP y (2) and Wrist y (0)
            # In image space, lower down means larger Y coordinate
            if lms_norm[4][1] > lms_norm[2][1] and lms_norm[4][1] > lms_norm[0][1]:
                return "Thumbs Down"

        # E. L-Sign (Gun Gesture)
        # Thumb and Index are open, others folded
        if thumb and index and not middle and not ring and not pinky:
            return "L-Sign"

        # F. Rock On (Sign of the Horns)
        # Index and Pinky are open, Middle and Ring folded
        if index and pinky and not middle and not ring:
            return "Rock On"
                
        # G. Peace Sign
        if index and middle and not ring and not pinky:
            return "Peace Sign"
            
        # H. Middle Finger
        # Middle finger fully extended, index and ring fingers curled, pinky also curled
        if middle and not index and not ring and not pinky:
            return "Middle Finger"
            
        # I. Fist
        # All fingers folded
        if not index and not middle and not ring and not pinky:
            return "Fist"

        return "Unknown"

    def detect_dynamic_gestures_safely(self, label):
        """Wrapper to safely run dynamic gesture detection."""
        try:
            return self._detect_dynamic_gestures(label)
        except Exception:
            return None

    def clear_history(self, label=None):
        """Clears movement histories."""
        if label:
            if label in self.histories:
                self.histories[label].clear()
                self.active_dynamic_gesture[label] = {"gesture": None, "end_time": 0.0}
        else:
            for lbl in self.histories:
                self.histories[lbl].clear()
                self.active_dynamic_gesture[lbl] = {"gesture": None, "end_time": 0.0}
