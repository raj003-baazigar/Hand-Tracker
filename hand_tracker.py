import cv2
import numpy as np
import math
import time
from collections import deque

# Cross-platform sound handling
try:
    import winsound
except ImportError:
    winsound = None  # Setup for Mac/Linux users

class HandTracker:
    def __init__(self):
        # Start video capture
        # using CAP_DSHOW to fix the startup lag on Windows
        self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        
        if not self.cap.isOpened():
            # Fallback for non-Windows systems that don't support DSHOW
            self.cap = cv2.VideoCapture(0)
        
        if not self.cap.isOpened():
            print("Error: Camera didn't open.")
            print("Make sure no other apps are using it!")
            self.cap = None
        
        # This deque helps smooth out the jittery movement of the centroid
        self.pts = deque(maxlen=5)
        
        # App states
        self.SAFE = 0
        self.WARNING = 1
        self.DANGER = 2
        self.curr_state = self.SAFE

        # Virtual Object (The "Danger Zone")
        # We now give it a position AND a velocity for movement
        self.target_center = [300, 300]
        self.target_radius = 40
        self.target_velocity = [5, 5] # [x_speed, y_speed]
        
        # Distances to trigger warnings
        self.warn_dist = 200
        self.danger_dist = 80 

        # Initial skin color range (generic values, calibration will fix this)
        self.lower_color = np.array([0, 20, 70], dtype=np.uint8)
        self.upper_color = np.array([20, 255, 255], dtype=np.uint8)
        
        # Calibration & Background flags
        self.calibrated = False
        self.bg_captured = False
        self.background_model = None
        self.box_size = 60
        
        # For calculating FPS
        self.prev_time = 0

    def calibrate(self, hsv_frame, box):
        """
        Takes the small box from the center and calculates the average skin color
        to create a custom mask.
        """
        x, y, w, h = box
        # crop out the calibration box
        roi = hsv_frame[y:y+h, x:x+w]
        
        # get the median color
        median_col = np.median(roi, axis=(0, 1))
        
        # Offset values to create a range (min/max) around the median
        h_off, s_off, v_off = 20, 60, 80
        
        low = np.array([max(0, median_col[0] - h_off), 
                        max(0, median_col[1] - s_off), 
                        max(0, median_col[2] - v_off)])
                        
        high = np.array([min(179, median_col[0] + h_off), 
                         min(255, median_col[1] + s_off), 
                         min(255, median_col[2] + v_off)])
        
        self.lower_color = low.astype(np.uint8)
        self.upper_color = high.astype(np.uint8)
        self.calibrated = True
        print(f"Calibration done. Range: {self.lower_color} - {self.upper_color}")

    def capture_background(self, frame):
        """
        Saves the current frame (grayscale) as the static background.
        This helps us remove walls/chairs from the detection later.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.background_model = cv2.GaussianBlur(gray, (7, 7), 0)
        self.bg_captured = True
        print("Background captured! Please step back into frame.")

    def count_fingers(self, contour, hull_indices):
        """
        Uses Convexity Defects to count how many fingers are up.
        Logic: The 'deep points' between fingers are defects. 
        We measure the angle of these defects.
        """
        if hull_indices is None or len(hull_indices) < 3:
            return 0
            
        # Get defects (the gaps between fingers)
        defects = cv2.convexityDefects(contour, hull_indices)
        if defects is None:
            return 0
            
        count = 0
        for i in range(defects.shape[0]):
            s, e, f, d = defects[i, 0]
            start = tuple(contour[s][0])
            end = tuple(contour[e][0])
            far = tuple(contour[f][0]) # The point deep between fingers
            
            # Use Cosine Rule to find angle of the defect
            # a, b, c are lengths of the triangle sides
            a = math.sqrt((end[0] - start[0]) ** 2 + (end[1] - start[1]) ** 2)
            b = math.sqrt((far[0] - start[0]) ** 2 + (far[1] - start[1]) ** 2)
            c = math.sqrt((end[0] - far[0]) ** 2 + (end[1] - far[1]) ** 2)
            
            # Avoid division by zero
            if b * c == 0:
                continue

            angle = math.acos((b ** 2 + c ** 2 - a ** 2) / (2 * b * c)) * 57
            
            # If angle is sharp (< 90 degrees), it's likely a finger gap
            if angle <= 90:
                count += 1
                
        # Typically fingers = gaps + 1 (e.g., 1 gap means 2 fingers)
        return count + 1

    def find_hand(self, frame):
        """
        Main vision logic: HSV + Background Subtraction -> Mask -> Contour
        """
        # 1. Color Masking
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        color_mask = cv2.inRange(hsv, self.lower_color, self.upper_color)
        
        # 2. Background Subtraction (If enabled)
        final_mask = color_mask
        if self.bg_captured and self.background_model is not None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (7, 7), 0)
            
            # Find difference between current frame and saved background
            diff = cv2.absdiff(self.background_model, gray)
            _, bg_mask = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
            
            # Combine: Pixel must be skin color AND not part of background
            final_mask = cv2.bitwise_and(color_mask, bg_mask)

        # 3. Clean up noise
        kernel = np.ones((5, 5), np.uint8)
        final_mask = cv2.erode(final_mask, kernel, iterations=1)
        final_mask = cv2.dilate(final_mask, kernel, iterations=2)
        final_mask = cv2.GaussianBlur(final_mask, (5, 5), 0)
        
        # 4. Find Contours
        contours, _ = cv2.findContours(final_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            largest = max(contours, key=cv2.contourArea)
            if cv2.contourArea(largest) > 1000:
                return largest
        return None

    def update_target_position(self, width, height):
        """ Makes the danger zone bounce around the screen """
        x, y = self.target_center
        dx, dy = self.target_velocity
        
        # Update
        x += dx
        y += dy
        
        # Bounce checks
        if x - self.target_radius < 0 or x + self.target_radius > width:
            self.target_velocity[0] = -dx # Reverse X
        if y - self.target_radius < 0 or y + self.target_radius > height:
            self.target_velocity[1] = -dy # Reverse Y
            
        self.target_center = [x, y]

    def run(self):
        if self.cap is None: return

        print("--- Pro Hand Tracker Running ---")
        print("1. 'c' - Calibrate Skin (Hand in box)")
        print("2. 'b' - Capture Background (Step out first!)")
        print("3. 'r' - Reset")
        print("4. 'q' - Quit")
        
        while True:
            ret, frame = self.cap.read()
            if not ret: break
            
            # Flip for mirror effect
            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            
            # FPS Calculation
            curr_time = time.time()
            fps = 1 / (curr_time - self.prev_time) if (curr_time - self.prev_time) > 0 else 0
            self.prev_time = curr_time
            
            # Move the target
            self.update_target_position(w, h)
            
            # Vision Processing
            hand_contour = self.find_hand(frame)
            center_point = None
            fingers = 0
            
            if hand_contour is not None:
                # Get Centroid
                M = cv2.moments(hand_contour)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    
                    self.pts.appendleft((cx, cy))
                    center_point = (int(np.mean([p[0] for p in self.pts])), 
                                    int(np.mean([p[1] for p in self.pts])))
                    
                    # 1. Get Hull for drawing (points)
                    hull_draw = cv2.convexHull(hand_contour, returnPoints=True)
                    # 2. Get Hull for logic (indices)
                    hull_indices = cv2.convexHull(hand_contour, returnPoints=False)
                    
                    # Draw
                    cv2.drawContours(frame, [hull_draw], -1, (0, 255, 255), 2)
                    cv2.circle(frame, center_point, 8, (255, 0, 0), -1)
                    cv2.line(frame, center_point, tuple(self.target_center), (200, 200, 200), 1)
                    
                    # Count Fingers
                    fingers = self.count_fingers(hand_contour, hull_indices)

            # Check Distance
            dist = float('inf')
            if center_point:
                tx, ty = self.target_center
                dist = math.sqrt((center_point[0] - tx)**2 + (center_point[1] - ty)**2)
            
            # Update State
            if dist < self.danger_dist:
                self.curr_state = self.DANGER
                # Sound Alert (Short beep so it doesn't lag the video)
                if winsound:
                    try:
                        winsound.Beep(1000, 50) 
                    except: pass
            elif dist < self.warn_dist:
                self.curr_state = self.WARNING
            else:
                self.curr_state = self.SAFE

            # Draw UI
            self.draw_overlay(frame, fps, fingers)

            cv2.imshow("Hand Tracker Pro", frame)

            # Keyboard Inputs
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('c'):
                # Calibrate Skin
                cx, cy = int(w/2), int(h/2)
                tl = (cx - self.box_size, cy - self.box_size)
                temp_hsv = cv2.cvtColor(self.cap.read()[1], cv2.COLOR_BGR2HSV)
                self.calibrate(temp_hsv, (*tl, self.box_size*2, self.box_size*2))
            elif key == ord('b'):
                # Calibrate Background
                self.capture_background(frame)
            elif key == ord('r'):
                self.calibrated = False
                self.bg_captured = False

        self.cap.release()
        cv2.destroyAllWindows()

    def draw_overlay(self, frame, fps, fingers):
        h, w, _ = frame.shape
        font = cv2.FONT_HERSHEY_SIMPLEX
        
        # Color based on state
        color = (0, 255, 0)
        if self.curr_state == self.WARNING: color = (0, 255, 255)
        elif self.curr_state == self.DANGER: color = (0, 0, 255)
        
        # Draw Target
        center = tuple(self.target_center)
        cv2.circle(frame, center, self.target_radius, color, 3)
        cv2.line(frame, (center[0]-10, center[1]), (center[0]+10, center[1]), color, 2)
        cv2.line(frame, (center[0], center[1]-10), (center[0], center[1]+10), color, 2)

        # Draw Banner
        if self.curr_state == self.SAFE:
            cv2.rectangle(frame, (0,0), (w, 60), (0, 100, 0), -1)
            cv2.putText(frame, "STATUS: SAFE", (20, 40), font, 1, (255, 255, 255), 2)
        elif self.curr_state == self.WARNING:
            cv2.rectangle(frame, (0,0), (w, 60), (0, 200, 200), -1)
            cv2.putText(frame, "STATUS: WARNING", (20, 40), font, 1, (0, 0, 0), 2)
        elif self.curr_state == self.DANGER:
            cv2.rectangle(frame, (0,0), (w, h), (0, 0, 255), 10)
            cv2.rectangle(frame, (0,0), (w, 60), (0, 0, 255), -1)
            cv2.putText(frame, "DANGER DANGER", (20, 40), font, 1.2, (255, 255, 255), 3)

        # Calibration Box
        if not self.calibrated:
            cx, cy = int(w/2), int(h/2)
            cv2.rectangle(frame, (cx-60, cy-60), (cx+60, cy+60), (255, 255, 255), 2)
            cv2.putText(frame, "Hand in box -> 'C'", (cx-140, cy-70), font, 0.7, (255, 255, 255), 2)
        elif not self.bg_captured:
            # Prompt for background
            cv2.putText(frame, "Step out -> Press 'B'", (20, h-30), font, 0.7, (0, 255, 255), 2)

        # Stats
        cv2.putText(frame, f"FPS: {int(fps)}", (w - 120, 40), font, 0.7, (255, 255, 255), 2)
        
        # Finger Count (Only show if we are tracking something)
        if self.calibrated:
            cv2.putText(frame, f"Fingers: {fingers}", (20, h - 30), font, 1, (255, 0, 255), 2)

if __name__ == "__main__":
    tracker = HandTracker()
    tracker.run()