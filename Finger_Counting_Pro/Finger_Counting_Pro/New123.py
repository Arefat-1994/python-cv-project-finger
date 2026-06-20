import sys
import cv2
import mediapipe as mp
import datetime
import time
from PyQt6.QtWidgets import *
from PyQt6.QtGui import QImage, QPixmap, QFont, QPalette, QColor
from PyQt6.QtCore import QTimer, Qt
import numpy as np

# -------------------- GLOBAL VARIABLES --------------------
gesture_action = "NONE"
message = ""
message_time = 0

# -------------------- FIXED FINGER COUNT LOGIC --------------------
def count_fingers(hand_landmarks):
    """
    Fixed and improved finger counting logic
    Returns: finger count (0-5) and finger states list
    """
    finger_states = [False] * 5  # [thumb, index, middle, ring, pinky]
    
    # Define finger tip IDs and corresponding PIP (middle) joint IDs
    finger_tips = [4, 8, 12, 16, 20]  # Thumb, Index, Middle, Ring, Pinky
    finger_pips = [3, 6, 10, 14, 18]  # Corresponding middle joints
    finger_mcps = [2, 5, 9, 13, 17]   # Base joints
    
    # For 4 fingers (index, middle, ring, pinky)
    for i in range(1, 5):  # Skip thumb (index 0)
        tip_id = finger_tips[i]
        pip_id = finger_pips[i]
        mcp_id = finger_mcps[i]
        
        # Get y-coordinates
        tip_y = hand_landmarks.landmark[tip_id].y
        pip_y = hand_landmarks.landmark[pip_id].y
        mcp_y = hand_landmarks.landmark[mcp_id].y
        
        # Finger is raised if tip is above both PIP and MCP joints
        if tip_y < pip_y and tip_y < mcp_y:
            finger_states[i] = True
    
    # Special handling for thumb - check horizontal position relative to index base
    thumb_tip = hand_landmarks.landmark[4]
    thumb_ip = hand_landmarks.landmark[3]
    index_mcp = hand_landmarks.landmark[5]
    
    # For right hand (camera mirrored), thumb is extended if it's to the left of index
    if abs(thumb_tip.x - thumb_ip.x) > 0.05:  # Threshold for thumb extension
        # Check if thumb is to the left of index MCP (for right hand in mirrored view)
        if thumb_tip.x < index_mcp.x:
            finger_states[0] = True
    
    # Count raised fingers
    finger_count = sum(finger_states)
    
    return finger_count, finger_states

# -------------------- GESTURE LOGIC --------------------
def gesture_logic(count, finger_states):
    """Enhanced gesture recognition with pattern matching"""
    if count == 0:
        return "FIST - PAUSED"
    elif count == 1:
        # Check which finger is raised
        if finger_states[1]:  # Index finger
            return "POINTING - VOLUME DOWN"
        elif finger_states[0]:  # Thumb
            return "THUMBS UP - LIKE"
    elif count == 2:
        # Check for peace sign (index and middle)
        if finger_states[1] and finger_states[2]:
            return "PEACE SIGN - VOLUME UP"
    elif count == 3:
        # Check for three fingers (index, middle, ring)
        if finger_states[1] and finger_states[2] and finger_states[3]:
            return "THREE FINGERS - START COUNT"
    elif count == 4:
        return "FOUR FINGERS - MENU"
    elif count == 5:
        return "OPEN HAND - SCREENSHOT"
    else:
        return "NONE"

# -------------------- GUI APPLICATION --------------------
class HandGestureApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("🤖 Advanced Hand Gesture Control System")
        self.setGeometry(100, 100, 1200, 700)
        
        # Initialize MediaPipe
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.mp_draw = mp.solutions.drawing_utils
        
        # Initialize camera
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        # Application state
        self.counting_enabled = True
        self.finger_count = 0
        self.finger_states = [False] * 5
        self.screenshot_count = 0
        
        # Style setup
        self.setup_styles()
        
        # Setup UI
        self.setup_ui()
        
        # Timer for real-time video update
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(30)  # ~33 FPS

    def setup_styles(self):
        """Setup application styles and colors"""
        self.setStyleSheet("""
            QWidget {
                background-color: #2c3e50;
                color: #ecf0f1;
                font-family: 'Segoe UI', Arial;
            }
            QLabel {
                padding: 5px;
                font-size: 14px;
            }
            QPushButton {
                background-color: #3498db;
                color: white;
                border: none;
                padding: 12px;
                border-radius: 6px;
                font-size: 14px;
                font-weight: bold;
                margin: 5px;
            }
            QPushButton:hover {
                background-color: #2980b9;
            }
            QPushButton:pressed {
                background-color: #1c5a7a;
            }
            QPushButton#startBtn {
                background-color: #27ae60;
            }
            QPushButton#startBtn:hover {
                background-color: #229954;
            }
            QPushButton#stopBtn {
                background-color: #e74c3c;
            }
            QPushButton#stopBtn:hover {
                background-color: #c0392b;
            }
            QPushButton#exitBtn {
                background-color: #7f8c8d;
            }
            QPushButton#exitBtn:hover {
                background-color: #5d6d7e;
            }
            QFrame {
                background-color: #34495e;
                border-radius: 8px;
                padding: 10px;
            }
        """)

    def setup_ui(self):
        """Setup the user interface"""
        # Main layout
        main_layout = QHBoxLayout()
        
        # Left panel - Camera view
        left_panel = QFrame()
        left_layout = QVBoxLayout()
        
        # Camera label with border
        self.image_label = QLabel()
        self.image_label.setFixedSize(640, 480)
        self.image_label.setStyleSheet("""
            QLabel {
                border: 3px solid #3498db;
                border-radius: 5px;
                background-color: #000000;
            }
        """)
        
        # Camera info
        camera_info = QLabel("📷 Live Camera Feed (Mirrored)")
        camera_info.setStyleSheet("font-size: 16px; font-weight: bold;")
        
        left_layout.addWidget(camera_info)
        left_layout.addWidget(self.image_label, alignment=Qt.AlignmentFlag.AlignCenter)
        left_panel.setLayout(left_layout)
        
        # Right panel - Controls and info
        right_panel = QFrame()
        right_layout = QVBoxLayout()
        
        # Title
        title = QLabel("🎮 Hand Gesture Control Panel")
        title.setStyleSheet("font-size: 24px; font-weight: bold; color: #3498db;")
        right_layout.addWidget(title, alignment=Qt.AlignmentFlag.AlignCenter)
        
        # Status indicators frame
        status_frame = QFrame()
        status_layout = QGridLayout()
        
        # Status indicators
        self.status_indicator = QLabel("🟢 ACTIVE")
        self.status_indicator.setStyleSheet("font-size: 18px; font-weight: bold; color: #27ae60;")
        
        self.finger_display = QLabel("0")
        self.finger_display.setStyleSheet("""
            QLabel {
                font-size: 48px;
                font-weight: bold;
                color: #e74c3c;
                background-color: #2c3e50;
                border-radius: 10px;
                padding: 20px;
                min-width: 100px;
                text-align: center;
            }
        """)
        
        self.gesture_display = QLabel("NONE")
        self.gesture_display.setStyleSheet("""
            QLabel {
                font-size: 20px;
                font-weight: bold;
                color: #f39c12;
                padding: 15px;
                background-color: #34495e;
                border-radius: 8px;
                text-align: center;
            }
        """)
        
        status_layout.addWidget(QLabel("System Status:"), 0, 0)
        status_layout.addWidget(self.status_indicator, 0, 1)
        status_layout.addWidget(QLabel("Finger Count:"), 1, 0)
        status_layout.addWidget(self.finger_display, 1, 1)
        status_layout.addWidget(QLabel("Gesture Detected:"), 2, 0)
        status_layout.addWidget(self.gesture_display, 2, 1)
        status_frame.setLayout(status_layout)
        
        # Finger states visualization
        fingers_frame = QFrame()
        fingers_layout = QHBoxLayout()
        fingers_layout.addWidget(QLabel("Finger States:"))
        
        self.finger_labels = []
        finger_names = ["THUMB", "INDEX", "MIDDLE", "RING", "PINKY"]
        for i, name in enumerate(finger_names):
            finger_frame = QVBoxLayout()
            label = QLabel(name)
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            
            state_label = QLabel("⬇️")
            state_label.setStyleSheet("font-size: 24px;")
            state_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            
            finger_frame.addWidget(label)
            finger_frame.addWidget(state_label)
            fingers_layout.addLayout(finger_frame)
            
            self.finger_labels.append(state_label)
        
        fingers_frame.setLayout(fingers_layout)
        
        # Message display
        self.message_label = QLabel("")
        self.message_label.setStyleSheet("""
            QLabel {
                font-size: 16px;
                color: #f1c40f;
                padding: 10px;
                background-color: #2c3e50;
                border-radius: 5px;
                text-align: center;
            }
        """)
        
        # Control buttons frame
        control_frame = QFrame()
        control_layout = QVBoxLayout()
        
        # START button
        self.start_btn = QPushButton("▶️ START COUNTING")
        self.start_btn.setObjectName("startBtn")
        self.start_btn.clicked.connect(self.start_counting)
        
        # STOP button
        self.stop_btn = QPushButton("⏸️ STOP COUNTING")
        self.stop_btn.setObjectName("stopBtn")
        self.stop_btn.clicked.connect(self.stop_counting)
        self.stop_btn.setEnabled(False)  # Initially disabled
        
        # Save button
        self.save_btn = QPushButton("💾 SAVE IMAGE")
        self.save_btn.clicked.connect(self.save_image)
        
        # Exit button
        self.exit_btn = QPushButton("🚪 EXIT")
        self.exit_btn.setObjectName("exitBtn")
        self.exit_btn.clicked.connect(self.close_app)
        
        control_layout.addWidget(self.start_btn)
        control_layout.addWidget(self.stop_btn)
        control_layout.addWidget(self.save_btn)
        control_layout.addWidget(self.exit_btn)
        control_frame.setLayout(control_layout)
        
        # Statistics frame
        stats_frame = QFrame()
        stats_layout = QVBoxLayout()
        
        self.stats_label = QLabel("📊 Statistics\nScreenshots: 0")
        self.stats_label.setStyleSheet("font-size: 14px;")
        stats_layout.addWidget(self.stats_label)
        stats_frame.setLayout(stats_layout)
        
        # Add all widgets to right layout
        right_layout.addWidget(status_frame)
        right_layout.addWidget(fingers_frame)
        right_layout.addWidget(self.message_label)
        right_layout.addWidget(control_frame)
        right_layout.addWidget(stats_frame)
        right_layout.addStretch()
        
        right_panel.setLayout(right_layout)
        
        # Add panels to main layout
        main_layout.addWidget(left_panel, 70)  # 70% width
        main_layout.addWidget(right_panel, 30)  # 30% width
        
        self.setLayout(main_layout)

    # -------------------- BUTTON FUNCTIONS --------------------
    def start_counting(self):
        """Enable finger counting"""
        self.counting_enabled = True
        self.status_indicator.setText("🟢 ACTIVE")
        self.status_indicator.setStyleSheet("font-size: 18px; font-weight: bold; color: #27ae60;")
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.show_message("Finger counting STARTED", "success")

    def stop_counting(self):
        """Disable finger counting"""
        self.counting_enabled = False
        self.status_indicator.setText("🔴 PAUSED")
        self.status_indicator.setStyleSheet("font-size: 18px; font-weight: bold; color: #e74c3c;")
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.show_message("Finger counting STOPPED", "warning")

    def save_image(self):
        """Save current frame as image"""
        ret, frame = self.cap.read()
        if ret:
            # Flip for natural view
            frame = cv2.flip(frame, 1)
            
            # Add timestamp and info to image
            timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            cv2.putText(frame, f"Fingers: {self.finger_count} | {timestamp}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            filename = f"gesture_capture_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
            cv2.imwrite(filename, frame)
            self.screenshot_count += 1
            self.stats_label.setText(f"📊 Statistics\nScreenshots: {self.screenshot_count}\nLast: {filename}")
            self.show_message(f"Image saved as: {filename}", "success")

    def close_app(self):
        """Cleanup and close application"""
        self.timer.stop()
        self.cap.release()
        cv2.destroyAllWindows()
        self.close()

    def show_message(self, text, msg_type="info"):
        """Show temporary message"""
        colors = {
            "success": "#27ae60",
            "warning": "#f39c12",
            "error": "#e74c3c",
            "info": "#3498db"
        }
        color = colors.get(msg_type, "#3498db")
        
        self.message_label.setText(text)
        self.message_label.setStyleSheet(f"""
            QLabel {{
                font-size: 16px;
                color: {color};
                padding: 10px;
                background-color: #2c3e50;
                border-radius: 5px;
                text-align: center;
                border: 2px solid {color};
            }}
        """)
        
        # Clear message after 3 seconds
        QTimer.singleShot(3000, lambda: self.message_label.setText(""))

    # -------------------- VIDEO PROCESSING --------------------
    def update_frame(self):
        """Process and display video frame"""
        ret, frame = self.cap.read()
        if not ret:
            self.show_message("Camera error!", "error")
            return
            
        # Flip frame horizontally for mirror effect
        frame = cv2.flip(frame, 1)
        
        # Convert to RGB for MediaPipe
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process with MediaPipe
        results = self.hands.process(rgb)
        
        # Reset finger count
        self.finger_count = 0
        gesture_action = "NONE"
        
        # Process hand if counting is enabled
        if self.counting_enabled and results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # Draw hand landmarks
                self.mp_draw.draw_landmarks(
                    frame, 
                    hand_landmarks, 
                    self.mp_hands.HAND_CONNECTIONS,
                    self.mp_draw.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                    self.mp_draw.DrawingSpec(color=(0, 0, 255), thickness=2)
                )
                
                # Count fingers using fixed logic
                self.finger_count, self.finger_states = count_fingers(hand_landmarks)
                
                # Get gesture action
                gesture_action = gesture_logic(self.finger_count, self.finger_states)
                
                # Draw finger count on frame
                cv2.putText(frame, f"Fingers: {self.finger_count}", (10, 60),
                           cv2.FONT_HERSHEY_DUPLEX, 1, (0, 255, 255), 2)
                
                # Draw gesture on frame
                cv2.putText(frame, f"Gesture: {gesture_action}", (10, 100),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 100, 0), 2)
                
                # Auto-screenshot for open hand (5 fingers)
                if self.finger_count == 5:
                    filename = f"auto_screenshot_{datetime.datetime.now().strftime('%H%M%S')}.jpg"
                    cv2.imwrite(filename, frame)
                    self.screenshot_count += 1
                    self.show_message(f"Auto-screenshot: {gesture_action}", "success")
        
        # Convert BGR to RGB for display
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Convert to QImage and display
        h, w, ch = rgb_frame.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_image)
        self.image_label.setPixmap(pixmap.scaled(self.image_label.size(), 
                                                Qt.AspectRatioMode.KeepAspectRatio,
                                                Qt.TransformationMode.SmoothTransformation))
        
        # Update UI elements
        self.finger_display.setText(str(self.finger_count))
        self.gesture_display.setText(gesture_action)
        
        # Update finger state indicators
        finger_icons = ["⬇️", "⬆️"]  # Down, Up
        for i, label in enumerate(self.finger_labels):
            state = self.finger_states[i] if i < len(self.finger_states) else False
            color = "#27ae60" if state else "#e74c3c"
            label.setText("⬆️" if state else "⬇️")
            label.setStyleSheet(f"font-size: 24px; color: {color};")
        
        # Update stats
        self.stats_label.setText(f"📊 Statistics\nScreenshots: {self.screenshot_count}")

# -------------------- RUN APP --------------------
if __name__ == "__main__":
    app = QApplication(sys.argv)
    
    # Set application style
    app.setStyle("Fusion")
    
    # Create and show window
    window = HandGestureApp()
    window.show()
    
    # Cleanup on exit
    app.aboutToQuit.connect(window.close_app)
    
    sys.exit(app.exec())