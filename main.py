import cv2
import time
from holistic_tracker import HolisticTracker
from gesture_classifier import GestureClassifier
from visualizer import Visualizer
from logger import GestureLogger

# Global states to track interactive GUI updates
is_tracking = True
running = True
mouse_pos = (0, 0)
visualizer = Visualizer()
classifier = GestureClassifier()
logger = GestureLogger()

def on_mouse_event(event, x, y, flags, param):
    """
    OpenCV mouse callback function.
    Tracks mouse movement for hover states and mouse clicks for GUI buttons.
    """
    global is_tracking, running, mouse_pos, classifier, logger
    
    if event == cv2.EVENT_MOUSEMOVE:
        mouse_pos = (x, y)
        
    elif event == cv2.EVENT_LBUTTONDOWN:
        # Check if any HUD button was clicked
        action = visualizer.check_button_click(x, y, is_tracking)
        
        if action == "toggle":
            is_tracking = not is_tracking
            # Reset gesture histories and logger state cache when pausing/resuming
            classifier.clear_history()
            logger.reset_state()
            print(f"[SYSTEM] System tracking state toggled. Active: {is_tracking}")
            
        elif action == "exit":
            running = False
            print("[SYSTEM] Exit button clicked. Closing application...")

def main():
    global is_tracking, running, mouse_pos
    
    # 1. Initialize Webcam Capture (Device Index 0)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Could not open webcam. Please check your camera connection.")
        return

    # Initialize the Unified Holistic Tracker
    # max_hands=2, confidence thresholds set for reliable real-time tracking
    tracker = HolisticTracker(max_hands=2, detection_con=0.6, track_con=0.6)

    # 2. Set up OpenCV Window and bind mouse callbacks
    window_name = "Holistic Motion Tracker"
    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, on_mouse_event)

    print("[SYSTEM] Starting Holistic Motion Tracker. Press 'q' or click EXIT to quit.")

    # Variables for calculating FPS
    prev_time = 0
    fps = 0

    while running:
        # Read a frame from the webcam
        ret, frame = cap.read()
        if not ret:
            print("[WARNING] Empty frame received from webcam. Skipping frame...")
            time.sleep(0.03) # Prevent CPU spinning if camera is temporarily blocked
            continue

        # 3. Mirror the frame horizontally (intuitive user experience)
        # Mirroring makes the left side of the physical hand map to the left side of the screen.
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        # Keep track of active states in this frame for CSV logging
        left_gesture = None
        right_gesture = None
        face_expression = None
        detected_hand_labels = []

        # 4. Process tracking logic if enabled
        if is_tracking:
            # Process face + hands in a single step using the Holistic tracker wrapper
            tracking_results = tracker.process(frame)
            
            face = tracking_results["face"]
            hands = tracking_results["hands"]
            
            # A. Process hands
            for hand in hands:
                label = hand["label"]
                detected_hand_labels.append(label)
                
                # Classify the static or dynamic gesture
                gesture = classifier.classify(hand)
                
                if label == "Left":
                    left_gesture = gesture
                else:
                    right_gesture = gesture
                
                # Draw the custom skeleton connections and gesture tag
                visualizer.draw_hand(frame, hand, gesture)

            # Reset motion history queues for hands that left the frame
            for lbl in ["Left", "Right"]:
                if lbl not in detected_hand_labels:
                    classifier.clear_history(lbl)

            # B. Process face
            if face:
                face_expression = face["expression"]
                # Draw face bounding box corner brackets, expression banner, and face mesh
                visualizer.draw_face(frame, face)

            # C. Log the unified frame state to CSV (logs only on state transition)
            logger.log_state(left_gesture, right_gesture, face_expression)

        # 5. Render HUD layout (Header/Footer/Buttons)
        visualizer.draw_hud(frame, is_tracking, mouse_pos)

        # 6. Calculate and Display Frame Rate (FPS)
        current_time = time.time()
        time_diff = current_time - prev_time
        if time_diff > 0:
            fps = 1 / time_diff
        prev_time = current_time
        
        # Display FPS in the bottom-right corner of the HUD
        cv2.putText(frame, f"FPS: {int(fps)}", (w - 100, h - 14), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (170, 170, 170), 1, cv2.LINE_AA)

        # 7. Show the rendered frame in the GUI window
        cv2.imshow(window_name, frame)

        # Safety Check: If user closed the window via OS window manager controls (X button), exit loop cleanly
        try:
            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                print("[SYSTEM] OpenCV Window closed by user. Exiting...")
                running = False
        except Exception:
            # Under some configurations, getWindowProperty can raise an error if the window is fully destroyed.
            # In that case, we can safely treat it as closed or ignore the error.
            pass

        # 8. Check keyboard shortcuts
        # cv2.waitKey(1) returns the code of the key pressed. 
        # Checking with 0xFF isolates the ASCII representation. 'q' exits the loop.
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == ord('Q'):
            print("[SYSTEM] 'q' pressed. Closing application...")
            running = False

    # 9. Clean up resources
    cap.release()
    cv2.destroyAllWindows()
    print("[SYSTEM] Resources released. Application terminated successfully.")

if __name__ == "__main__":
    main()
