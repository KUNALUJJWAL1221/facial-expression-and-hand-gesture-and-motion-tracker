import cv2
import numpy as np

class Visualizer:
    """
    A class to handle all drawing and GUI overlays on the camera frame.
    It builds a glassmorphic HUD, interactive buttons, custom styled hand skeletons,
    facial mesh points, and displays detected face and hand labels, gestures, and expressions.
    """
    # Standard MediaPipe hand connections
    HAND_CONNECTIONS = [
        (0, 1), (1, 2), (2, 3), (3, 4),          # Thumb
        (0, 5), (5, 6), (6, 7), (7, 8),          # Index
        (9, 10), (10, 11), (11, 12),             # Middle
        (13, 14), (14, 15), (15, 16),            # Ring
        (0, 17), (17, 18), (18, 19), (19, 20),   # Pinky
        (5, 9), (9, 13), (13, 17)                # Palm base
    ]

    def __init__(self):
        # Color palette (BGR format)
        self.colors = {
            "bg_dark": (15, 15, 15),
            "text_light": (245, 245, 245),
            "text_muted": (170, 170, 170),
            "green_btn": (76, 175, 80),
            "red_btn": (229, 57, 53),
            "grey_btn": (120, 120, 120),
            "hover_fill": (255, 255, 255),
            # Hand specific colors
            "Left": (240, 240, 60),      # Cyan-ish / Light Blue-Green
            "Right": (240, 60, 240),     # Magenta / Hot Pink
            # Face specific color
            "Face": (0, 215, 255),       # Gold
            "FaceMesh": (0, 255, 100)    # Soft Neon Green
        }
        
        # Button Coordinates (initialized dynamically based on frame width)
        self.btn_start_stop = {"x1": 20, "y1": 15, "x2": 220, "y2": 55}
        self.btn_exit = {"x1": 0, "y1": 15, "x2": 0, "y2": 55} # x coordinates set dynamically

    def draw_hud(self, img, is_tracking, mouse_pos):
        """
        Draws the glassmorphic top header, bottom status bar, and interactive buttons.
        
        Args:
            img (numpy.ndarray): The camera frame.
            is_tracking (bool): Whether the tracking is currently active.
            mouse_pos (tuple): Current (x, y) coordinates of the mouse cursor.
        """
        h, w, _ = img.shape
        mx, my = mouse_pos
        
        # Define dynamic sizes
        header_h = 70
        footer_h = 40
        
        # Update button coordinates dynamically based on frame width
        self.btn_exit["x1"] = w - 140
        self.btn_exit["x2"] = w - 20
        
        # 1. Draw Semi-Transparent Dark Header and Footer (Glassmorphism Effect)
        overlay = img.copy()
        cv2.rectangle(overlay, (0, 0), (w, header_h), self.colors["bg_dark"], -1)
        cv2.rectangle(overlay, (0, h - footer_h), (w, h), self.colors["bg_dark"], -1)
        cv2.addWeighted(overlay, 0.75, img, 0.25, 0, img)

        # 2. Draw Start/Stop Button
        btn_ss = self.btn_start_stop
        # Check hover state
        ss_hover = (btn_ss["x1"] <= mx <= btn_ss["x2"]) and (btn_ss["y1"] <= my <= btn_ss["y2"])
        
        btn_color = self.colors["green_btn"] if is_tracking else self.colors["red_btn"]
        btn_text = "PAUSE SYSTEM" if is_tracking else "START SYSTEM"
        
        # Button background
        if ss_hover:
            # Filled button with lower opacity on hover
            cv2.rectangle(img, (btn_ss["x1"], btn_ss["y1"]), (btn_ss["x2"], btn_ss["y2"]), btn_color, -1)
            text_color = self.colors["bg_dark"]
        else:
            # Outlined button
            cv2.rectangle(img, (btn_ss["x1"], btn_ss["y1"]), (btn_ss["x2"], btn_ss["y2"]), btn_color, 2)
            text_color = btn_color
            
        # Button Text
        cv2.putText(img, btn_text, (btn_ss["x1"] + 15, btn_ss["y1"] + 26), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, text_color, 2, cv2.LINE_AA)
        
        # Status Dot
        dot_color = (0, 255, 0) if is_tracking else (0, 0, 255)
        cv2.circle(img, (btn_ss["x1"] + 10, btn_ss["y1"] - 4), 4, dot_color, -1)

        # 3. Draw Exit Button
        btn_ex = self.btn_exit
        ex_hover = (btn_ex["x1"] <= mx <= btn_ex["x2"]) and (btn_ex["y1"] <= my <= btn_ex["y2"])
        
        if ex_hover:
            cv2.rectangle(img, (btn_ex["x1"], btn_ex["y1"]), (btn_ex["x2"], btn_ex["y2"]), self.colors["red_btn"], -1)
            ex_text_color = self.colors["bg_dark"]
        else:
            cv2.rectangle(img, (btn_ex["x1"], btn_ex["y1"]), (btn_ex["x2"], btn_ex["y2"]), self.colors["grey_btn"], 2)
            ex_text_color = self.colors["text_light"]
            
        cv2.putText(img, "EXIT APP", (btn_ex["x1"] + 25, btn_ex["y1"] + 26), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, ex_text_color, 2, cv2.LINE_AA)

        # 4. App Title & Status
        cv2.putText(img, "ANTIGRAVITY HOLISTIC MOTION TRACKER", (w // 2 - 190, 42), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, self.colors["text_light"], 2, cv2.LINE_AA)
        
        # Footer text
        status_msg = "System: Active - Show face/hands to start" if is_tracking else "System: Paused - Click START to resume"
        cv2.putText(img, status_msg, (20, h - 14), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, self.colors["text_muted"], 1, cv2.LINE_AA)
        
        cv2.putText(img, "Press 'q' or click EXIT to Quit", (w - 240, h - 14), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, self.colors["text_muted"], 1, cv2.LINE_AA)

    def draw_hand(self, img, hand_info, gesture):
        """
        Draws the styled hand skeleton, joints, bounding box, and gesture banner.
        
        Args:
            img (numpy.ndarray): The camera frame.
            hand_info (dict): The hand details dictionary containing coordinates and labels.
            gesture (str): The recognized gesture.
        """
        lms = hand_info["landmarks"]
        label = hand_info["label"]
        bbox = hand_info["bbox"]
        
        color = self.colors[label]
        
        # 1. Draw Bones (Skeleton Connections)
        for connection in self.HAND_CONNECTIONS:
            p1 = lms[connection[0]]
            p2 = lms[connection[1]]
            cv2.line(img, (p1[0], p1[1]), (p2[0], p2[1]), color, 2, cv2.LINE_AA)
            
        # 2. Draw Joints (Landmarks)
        for lm in lms:
            # Outer dark ring for contrast (glow effect)
            cv2.circle(img, (lm[0], lm[1]), 5, (20, 20, 20), -1)
            # Inner colored circle
            cv2.circle(img, (lm[0], lm[1]), 3, color, -1)
            
        # 3. Draw Bounding Box (Sleek corner brackets instead of solid box)
        x, y, w, h = bbox
        bracket_len = min(20, w // 4, h // 4)
        thickness = 2
        
        # Top-Left corner
        cv2.line(img, (x, y), (x + bracket_len, y), color, thickness)
        cv2.line(img, (x, y), (x, y + bracket_len), color, thickness)
        # Top-Right corner
        cv2.line(img, (x + w, y), (x + w - bracket_len, y), color, thickness)
        cv2.line(img, (x + w, y), (x + w, y + bracket_len), color, thickness)
        # Bottom-Left corner
        cv2.line(img, (x, y + h), (x + bracket_len, y + h), color, thickness)
        cv2.line(img, (x, y + h), (x, y + h - bracket_len), color, thickness)
        # Bottom-Right corner
        cv2.line(img, (x + w, y + h), (x + w - bracket_len, y + h), color, thickness)
        cv2.line(img, (x + w, y + h), (x + w, y + h - bracket_len), color, thickness)

        # 4. Draw Gesture Banner / Tag
        # Position banner slightly above the hand's highest point
        banner_y = max(80, y - 20)
        banner_x = x
        
        banner_text = f"{label.upper()} | {gesture.upper()}"
        
        # Calculate text size for backing rectangle
        (text_w, text_h), baseline = cv2.getTextSize(banner_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        
        # Draw tag background
        cv2.rectangle(img, (banner_x, banner_y - text_h - 10), (banner_x + text_w + 20, banner_y + 4), color, -1)
        # Draw tag text
        cv2.putText(img, banner_text, (banner_x + 10, banner_y - 4), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors["bg_dark"], 2, cv2.LINE_AA)
                    
        # Draw a anchor line from banner to the wrist (landmark 0)
        cv2.line(img, (banner_x, banner_y + 4), (lms[0][0], lms[0][1]), color, 1, cv2.LINE_8)

    def draw_face(self, img, face_info):
        """
        Draws the face bounding box, facial expression tag, and the semi-transparent face mesh.
        
        Args:
            img (numpy.ndarray): The camera frame.
            face_info (dict): Face details including bounding box, landmarks, and expression.
        """
        lms_px = face_info["landmarks_px"]
        bbox = face_info["bbox"]
        expression = face_info["expression"]
        
        color = self.colors["Face"]
        mesh_color = self.colors["FaceMesh"]
        
        # 1. Draw Bounding Box Corner Brackets
        x, y, w, h = bbox
        bracket_len = min(20, w // 4, h // 4)
        thickness = 2
        
        # Top-Left corner
        cv2.line(img, (x, y), (x + bracket_len, y), color, thickness)
        cv2.line(img, (x, y), (x, y + bracket_len), color, thickness)
        # Top-Right corner
        cv2.line(img, (x + w, y), (x + w - bracket_len, y), color, thickness)
        cv2.line(img, (x + w, y), (x + w, y + bracket_len), color, thickness)
        # Bottom-Left corner
        cv2.line(img, (x, y + h), (x + bracket_len, y + h), color, thickness)
        cv2.line(img, (x, y + h), (x, y + h - bracket_len), color, thickness)
        # Bottom-Right corner
        cv2.line(img, (x + w, y + h), (x + w - bracket_len, y + h), color, thickness)
        cv2.line(img, (x + w, y + h), (x + w, y + h - bracket_len), color, thickness)

        # 2. Draw Expression Banner
        banner_y = max(80, y - 20)
        banner_x = x
        banner_text = f"FACE | {expression.upper()}"
        
        # Calculate size for banner
        (text_w, text_h), baseline = cv2.getTextSize(banner_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        
        # Draw banner background
        cv2.rectangle(img, (banner_x, banner_y - text_h - 10), (banner_x + text_w + 20, banner_y + 4), color, -1)
        # Draw banner text
        cv2.putText(img, banner_text, (banner_x + 10, banner_y - 4), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors["bg_dark"], 2, cv2.LINE_AA)
        
        # 3. Draw Semi-Transparent Face Mesh (Soft Dot-Cloud)
        overlay = img.copy()
        # Drawing key landmarks to create a detailed but lightweight mesh representation
        # (skipping every 2nd landmark reduces CPU overhead and visually cleans up the mesh density)
        for i, lm in enumerate(lms_px):
            if i % 2 == 0:
                cv2.circle(overlay, (lm[0], lm[1]), 1, mesh_color, -1)
                
        # Blend to make it soft and semi-transparent
        cv2.addWeighted(overlay, 0.4, img, 0.6, 0, img)

    def check_button_click(self, x, y, is_tracking):
        """
        Determines which button was clicked based on mouse coordinates.
        
        Returns:
            str: "toggle", "exit", or None
        """
        # Start/Stop Button
        btn_ss = self.btn_start_stop
        if (btn_ss["x1"] <= x <= btn_ss["x2"]) and (btn_ss["y1"] <= y <= btn_ss["y2"]):
            return "toggle"
            
        # Exit Button
        btn_ex = self.btn_exit
        if (btn_ex["x1"] <= x <= btn_ex["x2"]) and (btn_ex["y1"] <= y <= btn_ex["y2"]):
            return "exit"
            
        return None
