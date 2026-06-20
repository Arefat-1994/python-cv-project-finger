import sys
import cv2
import mediapipe as mp
import datetime
import time
from PyQt6.QtWidgets import *
from PyQt6.QtGui import QImage, QPixmap, QFont, QPalette, QColor, QAction, QKeySequence, QIcon
from PyQt6.QtCore import QTimer, Qt, pyqtSignal, QSize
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
        self.setWindowTitle("🤖 Hand Gesture Counter")
        self.setGeometry(100, 100, 1300, 800)  # Wider for better layout
        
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
        self.is_fullscreen = False
        
        # Style setup
        self.setup_styles()
        
        # Setup menu bar
        self.setup_menu_bar()
        
        # Setup UI with organized layout
        self.setup_ui_organized()
        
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
                background-color: #1a1a2e;
                color: #ffffff;
                font-family: 'Segoe UI', Arial;
            }
            QLabel {
                padding: 4px;
            }
            QPushButton {
                background-color: #0f3460;
                color: #ffffff;
                border: 1px solid #16213e;
                padding: 8px 12px;
                border-radius: 4px;
                font-size: 11px;
                font-weight: bold;
                margin: 2px;
                min-width: 100px;
                min-height: 30px;
            }
            QPushButton:hover {
                background-color: #16213e;
                border-color: #3498db;
            }
            QPushButton:pressed {
                background-color: #0c2a4d;
            }
            QPushButton#startBtn {
                background-color: #27ae60;
                color: white;
                border-color: #2ecc71;
            }
            QPushButton#startBtn:hover {
                background-color: #2ecc71;
            }
            QPushButton#stopBtn {
                background-color: #e74c3c;
                color: white;
                border-color: #c0392b;
            }
            QPushButton#stopBtn:hover {
                background-color: #c0392b;
            }
            QPushButton#saveBtn {
                background-color: #f39c12;
                color: #1a1a2e;
                border-color: #d68910;
            }
            QPushButton#saveBtn:hover {
                background-color: #d68910;
            }
            QPushButton#screenshotBtn {
                background-color: #9b59b6;
                color: white;
                border-color: #8e44ad;
            }
            QPushButton#screenshotBtn:hover {
                background-color: #8e44ad;
            }
            QFrame {
                background-color: #16213e;
                border-radius: 6px;
                padding: 8px;
            }
            QMenuBar {
                background-color: #1a1a2e;
                color: #ffffff;
                padding: 4px;
                font-size: 12px;
            }
            QMenuBar::item:selected {
                background-color: #3498db;
                border-radius: 3px;
            }
            QMenu {
                background-color: #16213e;
                color: #ffffff;
                border: 1px solid #0f3460;
            }
            QMenu::item:selected {
                background-color: #3498db;
            }
            QStatusBar {
                background-color: #16213e;
                color: #3498db;
                border-top: 1px solid #0f3460;
                font-size: 10px;
            }
        """)

    def setup_menu_bar(self):
        """Setup minimal menu bar"""
        menubar = self.menuBar()
        
        # File menu
        file_menu = menubar.addMenu("&File")
        
        # Start counting
        start_action = QAction("▶️ Start Counting", self)
        start_action.setShortcut("Ctrl+S")
        start_action.triggered.connect(self.start_counting)
        file_menu.addAction(start_action)
        
        # Stop counting
        stop_action = QAction("⏸️ Stop Counting", self)
        stop_action.setShortcut("Ctrl+T")
        stop_action.triggered.connect(self.stop_counting)
        file_menu.addAction(stop_action)
        
        file_menu.addSeparator()
        
        # Save image
        save_action = QAction("💾 Save Image", self)
        save_action.setShortcut("Ctrl+I")
        save_action.triggered.connect(self.save_image)
        file_menu.addAction(save_action)
        
        # Take screenshot
        screenshot_action = QAction("📸 Take Screenshot", self)
        screenshot_action.setShortcut("Ctrl+P")
        screenshot_action.triggered.connect(self.take_screenshot)
        file_menu.addAction(screenshot_action)
        
        file_menu.addSeparator()
        
        # Exit
        exit_action = QAction("🚪 Exit", self)
        exit_action.setShortcut("Ctrl+Q")
        exit_action.triggered.connect(self.close_app)
        file_menu.addAction(exit_action)
        
        # View menu
        view_menu = menubar.addMenu("&View")
        
        # Fullscreen toggle
        fullscreen_action = QAction("🖥️ Fullscreen", self)
        fullscreen_action.setShortcut("F11")
        fullscreen_action.triggered.connect(self.toggle_fullscreen)
        view_menu.addAction(fullscreen_action)
        
        # Help menu
        help_menu = menubar.addMenu("&Help")
        
        # About
        about_action = QAction("ℹ️ About", self)
        about_action.triggered.connect(self.show_about)
        help_menu.addAction(about_action)
        
        # Status bar
        self.statusBar().showMessage("Ready - Show hand to camera")

    def setup_ui_organized(self):
        """Setup UI with camera upper-left, buttons top-right"""
        # Create central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Main vertical layout
        main_layout = QVBoxLayout(central_widget)
        main_layout.setSpacing(8)
        main_layout.setContentsMargins(8, 8, 8, 8)
        
        # ========== TOP SECTION - Camera & Buttons ==========
        top_section = QFrame()
        top_layout = QHBoxLayout(top_section)
        top_layout.setSpacing(15)
        
        # LEFT: Camera (Upper-left, larger size)
        camera_frame = QFrame()
        camera_frame.setStyleSheet("""
            QFrame {
                background-color: #000000;
                border-radius: 8px;
                border: 2px solid #3498db;
            }
        """)
        camera_layout = QVBoxLayout(camera_frame)
        camera_layout.setContentsMargins(5, 5, 5, 5)
        
        # Camera title
        camera_title = QLabel("📷 LIVE CAMERA FEED")
        camera_title.setStyleSheet("""
            font-size: 14px;
            font-weight: bold;
            color: #3498db;
            padding: 5px;
        """)
        
        # Camera display (LARGER SIZE)
        self.image_label = QLabel()
        self.image_label.setMinimumSize(640, 480)  # Larger camera view
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setStyleSheet("background-color: #000000;")
        
        camera_layout.addWidget(camera_title)
        camera_layout.addWidget(self.image_label, alignment=Qt.AlignmentFlag.AlignCenter)
        
        # RIGHT: Control buttons (Top-right, compact)
        right_panel = QFrame()
        right_panel.setFixedWidth(300)  # Fixed width for buttons
        right_layout = QVBoxLayout(right_panel)
        right_layout.setSpacing(10)
        
        # Finger count display (prominent)
        count_frame = QFrame()
        count_frame.setStyleSheet("""
            QFrame {
                background-color: #0f3460;
                border-radius: 8px;
                border: 2px solid #27ae60;
            }
        """)
        count_layout = QVBoxLayout(count_frame)
        count_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        count_title = QLabel("🎯 FINGER COUNT")
        count_title.setStyleSheet("font-size: 14px; font-weight: bold; color: #27ae60;")
        
        self.finger_display = QLabel("0")
        self.finger_display.setStyleSheet("""
            QLabel {
                font-size: 72px;
                font-weight: bold;
                color: #27ae60;
                padding: 20px;
                text-align: center;
            }
        """)
        self.finger_display.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        count_layout.addWidget(count_title)
        count_layout.addWidget(self.finger_display)
        
        # Gesture display
        gesture_frame = QFrame()
        gesture_layout = QVBoxLayout(gesture_frame)
        
        gesture_title = QLabel("🤖 GESTURE DETECTED")
        gesture_title.setStyleSheet("font-size: 12px; font-weight: bold; color: #f39c12;")
        
        self.gesture_display = QLabel("WAITING...")
        self.gesture_display.setStyleSheet("""
            QLabel {
                font-size: 16px;
                font-weight: bold;
                color: #f39c12;
                padding: 10px;
                background-color: #0f3460;
                border-radius: 6px;
                text-align: center;
                border: 1px solid #d68910;
            }
        """)
        self.gesture_display.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        gesture_layout.addWidget(gesture_title)
        gesture_layout.addWidget(self.gesture_display)
        
        # Control buttons (compact grid)
        control_frame = QFrame()
        control_layout = QGridLayout(control_frame)
        control_layout.setSpacing(5)
        
        # Row 1
        self.start_btn = QPushButton("▶️ START")
        self.start_btn.setObjectName("startBtn")
        self.start_btn.clicked.connect(self.start_counting)
        self.start_btn.setToolTip("Start counting (Ctrl+S)")
        
        self.stop_btn = QPushButton("⏸️ STOP")
        self.stop_btn.setObjectName("stopBtn")
        self.stop_btn.clicked.connect(self.stop_counting)
        self.stop_btn.setToolTip("Stop counting (Ctrl+T)")
        self.stop_btn.setEnabled(False)
        
        control_layout.addWidget(self.start_btn, 0, 0)
        control_layout.addWidget(self.stop_btn, 0, 1)
        
        # Row 2
        self.screenshot_btn = QPushButton("📸 CAPTURE")
        self.screenshot_btn.setObjectName("screenshotBtn")
        self.screenshot_btn.clicked.connect(self.take_screenshot)
        self.screenshot_btn.setToolTip("Take screenshot (Ctrl+P)")
        
        self.save_btn = QPushButton("💾 SAVE")
        self.save_btn.setObjectName("saveBtn")
        self.save_btn.clicked.connect(self.save_image)
        self.save_btn.setToolTip("Save image (Ctrl+I)")
        
        control_layout.addWidget(self.screenshot_btn, 1, 0)
        control_layout.addWidget(self.save_btn, 1, 1)
        
        # Row 3
        self.fullscreen_btn = QPushButton("🖥️ FULLSCREEN")
        self.fullscreen_btn.clicked.connect(self.toggle_fullscreen)
        self.fullscreen_btn.setToolTip("Toggle fullscreen (F11)")
        
        self.exit_btn = QPushButton("🚪 EXIT")
        self.exit_btn.clicked.connect(self.close_app)
        self.exit_btn.setToolTip("Exit (Ctrl+Q)")
        
        control_layout.addWidget(self.fullscreen_btn, 2, 0)
        control_layout.addWidget(self.exit_btn, 2, 1)
        
        # Message display
        self.message_label = QLabel("")
        self.message_label.setStyleSheet("""
            QLabel {
                font-size: 11px;
                color: #3498db;
                padding: 8px;
                background-color: #0f3460;
                border-radius: 6px;
                text-align: center;
                min-height: 40px;
            }
        """)
        self.message_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        # Add widgets to right layout
        right_layout.addWidget(count_frame)
        right_layout.addWidget(gesture_frame)
        right_layout.addWidget(control_frame)
        right_layout.addWidget(self.message_label)
        right_layout.addStretch()
        
        # Add camera and controls to top section
        top_layout.addWidget(camera_frame, 70)  # 70% for camera
        top_layout.addWidget(right_panel, 30)   # 30% for controls
        
        # ========== BOTTOM SECTION - Finger Status Indicators ==========
        bottom_section = QFrame()
        bottom_layout = QVBoxLayout(bottom_section)
        
        # Finger status title
        fingers_title = QLabel("🖐️ FINGER STATUS INDICATORS")
        fingers_title.setStyleSheet("font-size: 14px; font-weight: bold; color: #3498db; padding: 5px;")
        
        # Finger indicators (arrows only - horizontal layout)
        fingers_container = QFrame()
        fingers_horizontal = QHBoxLayout(fingers_container)
        fingers_horizontal.setSpacing(20)
        fingers_horizontal.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        self.finger_labels = []
        finger_names = ["THUMB", "INDEX", "MIDDLE", "RING", "PINKY"]
        
        for name in finger_names:
            finger_box = QVBoxLayout()
            finger_box.setSpacing(5)
            finger_box.setAlignment(Qt.AlignmentFlag.AlignCenter)
            
            # Finger name
            name_label = QLabel(name)
            name_label.setStyleSheet("font-size: 11px; color: #ffffff; text-align: center;")
            
            # Arrow indicator
            state_label = QLabel("↓")
            state_label.setStyleSheet("""
                font-size: 32px;
                color: #e74c3c;
                text-align: center;
                min-width: 40px;
                min-height: 40px;
            """)
            state_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            
            finger_box.addWidget(name_label)
            finger_box.addWidget(state_label)
            fingers_horizontal.addLayout(finger_box)
            self.finger_labels.append(state_label)
        
        # Add finger status info
        status_info = QLabel("↑ = Raised  |  ↓ = Not Raised")
        status_info.setStyleSheet("font-size: 10px; color: #95a5a6; font-style: italic; text-align: center; padding: 5px;")
        
        bottom_layout.addWidget(fingers_title)
        bottom_layout.addWidget(fingers_container)
        bottom_layout.addWidget(status_info)
        
        # ========== ADD ALL SECTIONS ==========
        main_layout.addWidget(top_section, 70)     # 70% for camera + controls
        main_layout.addWidget(bottom_section, 30)  # 30% for finger indicators
        
        # Status indicator in status bar
        self.status_indicator = QLabel("🟢 READY")
        self.status_indicator.setStyleSheet("font-size: 10px; font-weight: bold; color: #27ae60;")
        self.statusBar().addPermanentWidget(self.status_indicator)

    def setup_shortcuts(self):
        """Setup keyboard shortcuts"""
        # Space bar toggles counting
        space_action = QAction(self)
        space_action.setShortcut("Space")
        space_action.triggered.connect(self.toggle_counting)
        self.addAction(space_action)

    def toggle_counting(self):
        """Toggle counting state with space bar"""
        if self.counting_enabled:
            self.stop_counting()
        else:
            self.start_counting()

    def toggle_fullscreen(self):
        """Toggle fullscreen mode"""
        if self.is_fullscreen:
            self.showNormal()
            self.is_fullscreen = False
            self.statusBar().showMessage("Exited fullscreen mode")
        else:
            self.showFullScreen()
            self.is_fullscreen = True
            self.statusBar().showMessage("Entered fullscreen mode - Press ESC to exit")

    def show_about(self):
        """Show about dialog"""
        QMessageBox.about(self, "About Hand Gesture Counter",
                         "🤖 Hand Gesture Finger Counter\n\n"
                         "Version: 1.0\n"
                         "Simple and efficient finger counting application\n\n"
                         "Features:\n"
                         "• Real-time finger counting with camera\n"
                         "• Gesture recognition\n"
                         "• Screenshot and save functionality\n"
                         "• Clean and intuitive interface\n\n"
                         "Controls:\n"
                         "• Show hand to camera to count fingers\n"
                         "• Use buttons or keyboard shortcuts\n"
                         "• 5 fingers = auto-screenshot")

    # -------------------- BUTTON FUNCTIONS --------------------
    def start_counting(self):
        """Enable finger counting"""
        self.counting_enabled = True
        self.status_indicator.setText("🟢 COUNTING")
        self.status_indicator.setStyleSheet("font-size: 10px; font-weight: bold; color: #27ae60;")
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.show_message("Finger counting STARTED", "success")
        self.statusBar().showMessage("Counting active - Show hand to camera")

    def stop_counting(self):
        """Disable finger counting"""
        self.counting_enabled = False
        self.status_indicator.setText("🔴 STOPPED")
        self.status_indicator.setStyleSheet("font-size: 10px; font-weight: bold; color: #e74c3c;")
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.show_message("Finger counting STOPPED", "warning")
        self.statusBar().showMessage("Counting stopped - Click Start to resume")

    def take_screenshot(self):
        """Take screenshot of current frame"""
        ret, frame = self.cap.read()
        if ret:
            # Flip for natural view
            frame = cv2.flip(frame, 1)
            
            # Add timestamp and info to image
            timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            cv2.putText(frame, f"Fingers: {self.finger_count}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(frame, f"Time: {timestamp}", 
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
            
            filename = f"screenshot_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
            cv2.imwrite(filename, frame)
            
            # Update count
            self.screenshot_count += 1
            
            # Show message
            self.show_message(f"📸 Saved: {filename}", "success")
            self.statusBar().showMessage(f"Screenshot saved")
            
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
            self.statusBar().showMessage(f"Image saved")

    def close_app(self):
        """Cleanup and close application"""
        reply = QMessageBox.question(self, 'Exit',
                                    'Are you sure you want to exit?',
                                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                    QMessageBox.StandardButton.No)
        
        if reply == QMessageBox.StandardButton.Yes:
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
                font-size: 11px;
                color: {color};
                padding: 8px;
                background-color: #0f3460;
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
            self.show_message("⚠️ Camera error!", "error")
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
                
                # Draw info on frame
                cv2.putText(frame, f"FINGERS: {self.finger_count}", (10, 40),
                           cv2.FONT_HERSHEY_DUPLEX, 1.0, (0, 255, 255), 2)
                
                # Draw hand position guide
                cv2.putText(frame, "Position hand here", 
                           (frame.shape[1]//2 - 80, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                           0.6, (100, 200, 255), 2)
                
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
        
        # Scale pixmap to fit label while maintaining aspect ratio
        scaled_pixmap = pixmap.scaled(self.image_label.size(), 
                                     Qt.AspectRatioMode.KeepAspectRatio,
                                     Qt.TransformationMode.SmoothTransformation)
        self.image_label.setPixmap(scaled_pixmap)
        
        # Update UI elements
        self.finger_display.setText(str(self.finger_count))
        self.gesture_display.setText(gesture_action)
        
        # Update finger state indicators (arrows only)
        for i, label in enumerate(self.finger_labels):
            if i < len(self.finger_states):
                state = self.finger_states[i]
                color = "#27ae60" if state else "#e74c3c"
                arrow = "↑" if state else "↓"
                label.setText(arrow)
                label.setStyleSheet(f"""
                    font-size: 32px;
                    color: {color};
                    text-align: center;
                    min-width: 40px;
                    min-height: 40px;
                """)
        
        # Update status bar
        if self.counting_enabled:
            self.statusBar().showMessage(f"Active | Fingers: {self.finger_count} | Gesture: {gesture_action}")
        
    def keyPressEvent(self, event):
        """Handle key press events"""
        if event.key() == Qt.Key.Key_F11:
            self.toggle_fullscreen()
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
    
    # Cleanup on exit
    app.aboutToQuit.connect(window.close_app)
    
    sys.exit(app.exec())