import sys
import cv2
import mediapipe as mp
import datetime
import time
from PyQt6.QtWidgets import *
from PyQt6.QtGui import QImage, QPixmap, QFont, QPalette, QColor, QAction, QKeySequence
from PyQt6.QtCore import QTimer, Qt, pyqtSignal
import numpy as np

# -------------------- GLOBAL VARIABLES --------------------
gesture_action = "NONE"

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
class HandGestureApp(QMainWindow):
    screenshot_saved = pyqtSignal(str)
    
    def __init__(self):
        super().__init__()
        self.setWindowTitle("🤖 Hand Gesture Control")
        self.setGeometry(100, 100, 1000, 700)  # Adjusted for better layout
        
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
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)  # Smaller for corner
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
        
        # Application state
        self.counting_enabled = True
        self.finger_count = 0
        self.finger_states = [False] * 5
        self.screenshot_count = 0
        self.is_fullscreen = False
        
        # Style setup
        self.setup_styles()
        
        # Setup menu bar
        self.setup_menu()
        
        # Setup UI with camera in upper-left corner
        self.setup_ui_corner_camera()
        
        # Setup keyboard shortcuts
        self.setup_shortcuts()
        
        # Timer for real-time video update
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(30)  # ~33 FPS
        
        # Connect signals
        self.screenshot_saved.connect(self.on_screenshot_saved)

    def setup_styles(self):
        """Setup application styles and colors"""
        self.setStyleSheet("""
            QMainWindow, QWidget {
                background-color: #1e1e2e;
                color: #cdd6f4;
                font-family: 'Segoe UI', Arial;
            }
            QLabel {
                padding: 4px;
            }
            QPushButton {
                background-color: #89b4fa;
                color: #1e1e2e;
                border: none;
                padding: 12px;
                border-radius: 6px;
                font-size: 13px;
                font-weight: bold;
                margin: 4px;
                min-width: 140px;
            }
            QPushButton:hover {
                background-color: #74c7ec;
            }
            QPushButton:pressed {
                background-color: #89dceb;
            }
            QPushButton#startBtn {
                background-color: #a6e3a1;
            }
            QPushButton#startBtn:hover {
                background-color: #94e2d5;
            }
            QPushButton#stopBtn {
                background-color: #f38ba8;
            }
            QPushButton#stopBtn:hover {
                background-color: #eba0ac;
            }
            QPushButton#saveBtn {
                background-color: #f9e2af;
                color: #1e1e2e;
            }
            QPushButton#saveBtn:hover {
                background-color: #fab387;
            }
            QPushButton#exitBtn {
                background-color: #cba6f7;
                color: #1e1e2e;
            }
            QPushButton#exitBtn:hover {
                background-color: #b4befe;
            }
            QPushButton#screenshotBtn {
                background-color: #94e2d5;
                color: #1e1e2e;
            }
            QPushButton#screenshotBtn:hover {
                background-color: #74c7ec;
            }
            QFrame {
                background-color: #313244;
                border-radius: 8px;
                padding: 10px;
            }
            QMenuBar {
                background-color: #1e1e2e;
                color: #cdd6f4;
                padding: 4px;
            }
            QMenuBar::item:selected {
                background-color: #45475a;
                border-radius: 4px;
            }
            QMenu {
                background-color: #313244;
                color: #cdd6f4;
                border: 1px solid #45475a;
            }
            QMenu::item:selected {
                background-color: #45475a;
            }
            QStatusBar {
                background-color: #313244;
                color: #cdd6f4;
                border-top: 1px solid #45475a;
            }
        """)

    def setup_menu(self):
        """Setup menu bar with actions"""
        menubar = self.menuBar()
        
        # File menu
        file_menu = menubar.addMenu("&File")
        
        # Start counting action
        start_action = QAction("▶️ &Start Counting", self)
        start_action.setShortcut("Ctrl+S")
        start_action.triggered.connect(self.start_counting)
        file_menu.addAction(start_action)
        
        # Stop counting action
        stop_action = QAction("⏸️ S&top Counting", self)
        stop_action.setShortcut("Ctrl+T")
        stop_action.triggered.connect(self.stop_counting)
        file_menu.addAction(stop_action)
        
        file_menu.addSeparator()
        
        # Save image action
        save_action = QAction("💾 &Save Image", self)
        save_action.setShortcut("Ctrl+I")
        save_action.triggered.connect(self.save_image)
        file_menu.addAction(save_action)
        
        # Screenshot action
        screenshot_action = QAction("📸 &Take Screenshot", self)
        screenshot_action.setShortcut("Ctrl+P")
        screenshot_action.triggered.connect(self.take_screenshot)
        file_menu.addAction(screenshot_action)
        
        file_menu.addSeparator()
        
        # Fullscreen toggle
        fullscreen_action = QAction("🖥️ &Toggle Fullscreen", self)
        fullscreen_action.setShortcut("F11")
        fullscreen_action.triggered.connect(self.toggle_fullscreen)
        file_menu.addAction(fullscreen_action)
        
        file_menu.addSeparator()
        
        # Exit action
        exit_action = QAction("🚪 E&xit", self)
        exit_action.setShortcut("Ctrl+Q")
        exit_action.triggered.connect(self.close_app)
        file_menu.addAction(exit_action)
        
        # Status bar
        self.statusBar().showMessage("Ready - Camera in upper-left corner")

    def setup_shortcuts(self):
        """Setup keyboard shortcuts"""
        # Create standalone actions for shortcuts that work globally
        self.addAction(QAction(self).setShortcut("Space"))

    def setup_ui_corner_camera(self):
        """Setup UI with camera in upper-left corner"""
        # Create central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Main layout
        main_layout = QVBoxLayout(central_widget)
        main_layout.setSpacing(5)
        main_layout.setContentsMargins(5, 5, 5, 5)
        
        # ========== TOP SECTION - Camera & Controls ==========
        top_section = QFrame()
        top_layout = QHBoxLayout(top_section)
        top_layout.setSpacing(10)
        
        # Left: Camera in upper-left corner
        camera_frame = QFrame()
        camera_layout = QVBoxLayout(camera_frame)
        camera_layout.setContentsMargins(0, 0, 0, 0)
        
        # Camera label with minimal styling
        self.image_label = QLabel()
        self.image_label.setFixedSize(320, 240)
        self.image_label.setStyleSheet("""
            QLabel {
                border: 2px solid #89b4fa;
                border-radius: 4px;
                background-color: #000000;
            }
        """)
        
        # Small camera indicator
        camera_indicator = QLabel("📷 Live Camera")
        camera_indicator.setStyleSheet("font-size: 11px; color: #89b4fa;")
        
        camera_layout.addWidget(camera_indicator)
        camera_layout.addWidget(self.image_label, alignment=Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        
        # Right: Finger count display
        right_frame = QFrame()
        right_layout = QVBoxLayout(right_frame)
        
        # Finger count (large display)
        count_frame = QFrame()
        count_layout = QVBoxLayout(count_frame)
        
        self.finger_display = QLabel("0")
        self.finger_display.setStyleSheet("""
            QLabel {
                font-size: 72px;
                font-weight: bold;
                color: #a6e3a1;
                background-color: #313244;
                border-radius: 10px;
                padding: 20px;
                text-align: center;
                min-width: 120px;
            }
        """)
        self.finger_display.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        count_label = QLabel("FINGER COUNT")
        count_label.setStyleSheet("font-size: 14px; font-weight: bold; color: #89b4fa; text-align: center;")
        
        count_layout.addWidget(count_label)
        count_layout.addWidget(self.finger_display)
        
        # Gesture display
        self.gesture_display = QLabel("WAITING...")
        self.gesture_display.setStyleSheet("""
            QLabel {
                font-size: 16px;
                font-weight: bold;
                color: #f9e2af;
                padding: 10px;
                background-color: #313244;
                border-radius: 6px;
                text-align: center;
            }
        """)
        
        right_layout.addWidget(count_frame)
        right_layout.addWidget(self.gesture_display)
        right_layout.addStretch()
        
        # Add left and right to top section
        top_layout.addWidget(camera_frame, 40)  # 40% for camera
        top_layout.addWidget(right_frame, 60)   # 60% for display
        
        # ========== BOTTOM SECTION - Controls ==========
        bottom_section = QFrame()
        bottom_layout = QVBoxLayout(bottom_section)
        
        # Control buttons grid
        control_frame = QFrame()
        control_layout = QGridLayout(control_frame)
        
        # Row 1: Start/Stop buttons
        self.start_btn = QPushButton("▶️ START COUNTING")
        self.start_btn.setObjectName("startBtn")
        self.start_btn.clicked.connect(self.start_counting)
        self.start_btn.setToolTip("Start finger counting (Ctrl+S)")
        
        self.stop_btn = QPushButton("⏸️ STOP COUNTING")
        self.stop_btn.setObjectName("stopBtn")
        self.stop_btn.clicked.connect(self.stop_counting)
        self.stop_btn.setToolTip("Stop finger counting (Ctrl+T)")
        self.stop_btn.setEnabled(False)
        
        control_layout.addWidget(self.start_btn, 0, 0)
        control_layout.addWidget(self.stop_btn, 0, 1)
        
        # Row 2: Screenshot/Save buttons
        self.screenshot_btn = QPushButton("📸 TAKE SCREENSHOT")
        self.screenshot_btn.setObjectName("screenshotBtn")
        self.screenshot_btn.clicked.connect(self.take_screenshot)
        self.screenshot_btn.setToolTip("Take a screenshot (Ctrl+P)")
        
        self.save_btn = QPushButton("💾 SAVE IMAGE")
        self.save_btn.setObjectName("saveBtn")
        self.save_btn.clicked.connect(self.save_image)
        self.save_btn.setToolTip("Save current image (Ctrl+I)")
        
        control_layout.addWidget(self.screenshot_btn, 1, 0)
        control_layout.addWidget(self.save_btn, 1, 1)
        
        # Row 3: Fullscreen/Exit buttons
        self.fullscreen_btn = QPushButton("🖥️ TOGGLE FULLSCREEN")
        self.fullscreen_btn.clicked.connect(self.toggle_fullscreen)
        self.fullscreen_btn.setToolTip("Toggle fullscreen mode (F11)")
        
        self.exit_btn = QPushButton("🚪 EXIT")
        self.exit_btn.setObjectName("exitBtn")
        self.exit_btn.clicked.connect(self.close_app)
        self.exit_btn.setToolTip("Exit application (Ctrl+Q)")
        
        control_layout.addWidget(self.fullscreen_btn, 2, 0)
        control_layout.addWidget(self.exit_btn, 2, 1)
        
        # Finger states visualization
        fingers_frame = QFrame()
        fingers_layout = QHBoxLayout(fingers_frame)
        
        finger_names = ["THUMB", "INDEX", "MIDDLE", "RING", "PINKY"]
        self.finger_labels = []
        
        for i, name in enumerate(finger_names):
            finger_box = QVBoxLayout()
            name_label = QLabel(name)
            name_label.setStyleSheet("font-size: 10px; color: #bac2de; text-align: center;")
            
            state_label = QLabel("↓")
            state_label.setStyleSheet("""
                font-size: 24px;
                color: #f38ba8;
                text-align: center;
            """)
            state_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            
            finger_box.addWidget(name_label)
            finger_box.addWidget(state_label)
            fingers_layout.addLayout(finger_box)
            self.finger_labels.append(state_label)
        
        # Message display
        self.message_label = QLabel("")
        self.message_label.setStyleSheet("""
            QLabel {
                font-size: 12px;
                color: #f9e2af;
                padding: 8px;
                background-color: #313244;
                border-radius: 6px;
                text-align: center;
                min-height: 40px;
            }
        """)
        self.message_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        # Statistics
        self.stats_label = QLabel("📊 Screenshots: 0")
        self.stats_label.setStyleSheet("font-size: 12px; color: #89b4fa;")
        
        # Add to bottom layout
        bottom_layout.addWidget(control_frame)
        bottom_layout.addWidget(fingers_frame)
        bottom_layout.addWidget(self.message_label)
        bottom_layout.addWidget(self.stats_label)
        
        # ========== ADD ALL SECTIONS ==========
        main_layout.addWidget(top_section, 60)     # 60% for top (camera + display)
        main_layout.addWidget(bottom_section, 40)  # 40% for controls
        
        # Status indicator
        self.status_indicator = QLabel("🟢 ACTIVE")
        self.status_indicator.setStyleSheet("font-size: 11px; font-weight: bold; color: #a6e3a1;")
        self.statusBar().addPermanentWidget(self.status_indicator)

    def toggle_fullscreen(self):
        """Toggle fullscreen mode"""
        if self.is_fullscreen:
            self.showNormal()
            self.menuBar().setVisible(True)
            self.statusBar().setVisible(True)
            self.is_fullscreen = False
            self.statusBar().showMessage("Exited fullscreen mode")
        else:
            self.showFullScreen()
            self.menuBar().setVisible(True)
            self.statusBar().setVisible(True)
            self.is_fullscreen = True
            self.statusBar().showMessage("Entered fullscreen mode - Camera in upper-left")

    # -------------------- BUTTON FUNCTIONS --------------------
    def start_counting(self):
        """Enable finger counting"""
        self.counting_enabled = True
        self.status_indicator.setText("🟢 ACTIVE")
        self.status_indicator.setStyleSheet("font-size: 11px; font-weight: bold; color: #a6e3a1;")
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.show_message("Counting STARTED", "success")
        self.statusBar().showMessage("Counting active")

    def stop_counting(self):
        """Disable finger counting"""
        self.counting_enabled = False
        self.status_indicator.setText("🔴 PAUSED")
        self.status_indicator.setStyleSheet("font-size: 11px; font-weight: bold; color: #f38ba8;")
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.show_message("Counting STOPPED", "warning")
        self.statusBar().showMessage("Counting paused")

    def take_screenshot(self):
        """Take screenshot of current frame"""
        ret, frame = self.cap.read()
        if ret:
            # Flip for natural view
            frame = cv2.flip(frame, 1)
            
            # Add timestamp and info to image
            timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            cv2.putText(frame, f"Fingers: {self.finger_count}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.putText(frame, f"Time: {timestamp}", 
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            
            filename = f"screenshot_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
            cv2.imwrite(filename, frame)
            
            # Update statistics
            self.screenshot_count += 1
            self.stats_label.setText(f"📊 Screenshots: {self.screenshot_count}")
            
            # Show message
            self.show_message(f"📸 Saved: {filename}", "success")
            self.statusBar().showMessage(f"Screenshot saved: {filename}")
            
            # Emit signal
            self.screenshot_saved.emit(filename)

    def save_image(self):
        """Save current frame as image (manual save)"""
        ret, frame = self.cap.read()
        if ret:
            # Flip for natural view
            frame = cv2.flip(frame, 1)
            
            # Add timestamp
            timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            cv2.putText(frame, f"Saved: {timestamp}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            
            filename = f"gesture_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
            cv2.imwrite(filename, frame)
            
            # Show message
            self.show_message(f"💾 Saved: {filename}", "info")
            self.statusBar().showMessage(f"Image saved: {filename}")

    def close_app(self):
        """Cleanup and close application"""
        self.timer.stop()
        self.cap.release()
        cv2.destroyAllWindows()
        self.close()

    def show_message(self, text, msg_type="info"):
        """Show temporary message"""
        colors = {
            "success": "#a6e3a1",
            "warning": "#f9e2af",
            "error": "#f38ba8",
            "info": "#89b4fa"
        }
        color = colors.get(msg_type, "#89b4fa")
        
        self.message_label.setText(text)
        self.message_label.setStyleSheet(f"""
            QLabel {{
                font-size: 12px;
                color: {color};
                padding: 8px;
                background-color: #313244;
                border-radius: 6px;
                border: 1px solid {color};
                min-height: 40px;
            }}
        """)
        
        # Clear message after 3 seconds
        QTimer.singleShot(3000, lambda: self.message_label.setText(""))

    def on_screenshot_saved(self, filename):
        """Handle screenshot saved signal"""
        pass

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
                
                # Draw finger count on frame (small for corner view)
                cv2.putText(frame, f"Fingers: {self.finger_count}", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                
                # Auto-screenshot for open hand (5 fingers)
                if self.finger_count == 5:
                    self.take_screenshot()
        
        # Convert BGR to RGB for display
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Convert to QImage and display
        h, w, ch = rgb_frame.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_image)
        
        # Scale pixmap to fit label
        scaled_pixmap = pixmap.scaled(self.image_label.size(), 
                                     Qt.AspectRatioMode.KeepAspectRatio,
                                     Qt.TransformationMode.SmoothTransformation)
        self.image_label.setPixmap(scaled_pixmap)
        
        # Update UI elements
        self.finger_display.setText(str(self.finger_count))
        self.gesture_display.setText(gesture_action)
        
        # Update finger state indicators
        for i, label in enumerate(self.finger_labels):
            if i < len(self.finger_states):
                state = self.finger_states[i]
                color = "#a6e3a1" if state else "#f38ba8"
                icon = "↑" if state else "↓"
                label.setText(icon)
                label.setStyleSheet(f"font-size: 24px; color: {color};")
        
        # Update status
        if self.counting_enabled:
            self.statusBar().showMessage(f"Active | Fingers: {self.finger_count} | Gesture: {gesture_action}")
        
    def keyPressEvent(self, event):
        """Handle key press events"""
        if event.key() == Qt.Key.Key_F11:
            self.toggle_fullscreen()
        elif event.key() == Qt.Key.Key_Space:
            if self.counting_enabled:
                self.stop_counting()
            else:
                self.start_counting()
        elif event.key() == Qt.Key.Key_Escape and self.is_fullscreen:
            self.toggle_fullscreen()
        else:
            super().keyPressEvent(event)

# -------------------- RUN APP --------------------
if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    
    window = HandGestureApp()
    window.show()
    
    app.aboutToQuit.connect(window.close_app)
    sys.exit(app.exec())