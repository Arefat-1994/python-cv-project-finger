import sys
import cv2
import mediapipe as mp
import datetime
import time
from PyQt6.QtWidgets import *
from PyQt6.QtGui import QImage, QPixmap, QAction
from PyQt6.QtCore import QTimer, Qt, pyqtSignal
import numpy as np

# -------------------- GLOBAL VARIABLES --------------------
gesture_action = "NONE"

# -------------------- FIXED FINGER COUNT LOGIC --------------------
def count_fingers(hand_landmarks):
    """Fixed and improved finger counting logic with correct thumb detection"""
    finger_states = [False] * 5  # [thumb, index, middle, ring, pinky]
    
    # Define finger tip IDs and corresponding PIP (middle) joint IDs
    finger_tips = [4, 8, 12, 16, 20]
    finger_pips = [3, 6, 10, 14, 18]
    finger_mcps = [2, 5, 9, 13, 17]
    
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
    
    # ========== FIXED THUMB DETECTION ==========
    # Get thumb landmarks
    thumb_tip = hand_landmarks.landmark[4]     # Thumb tip
    thumb_ip = hand_landmarks.landmark[3]      # Thumb interphalangeal joint
    thumb_mcp = hand_landmarks.landmark[2]     # Thumb metacarpophalangeal joint
    wrist = hand_landmarks.landmark[0]         # Wrist
    
    # Get coordinates
    tip_x, tip_y = thumb_tip.x, thumb_tip.y
    ip_x, ip_y = thumb_ip.x, thumb_ip.y
    mcp_x, mcp_y = thumb_mcp.x, thumb_mcp.y
    wrist_x, wrist_y = wrist.x, wrist.y
    
    # Method 1: Check if thumb tip is above MCP joint (vertical check)
    if tip_y < mcp_y:
        finger_states[0] = True
    
    # Method 2: Check horizontal distance from index MCP for better accuracy
    index_mcp = hand_landmarks.landmark[5]
    distance_from_index = abs(tip_x - index_mcp.x)
    
    # If thumb is significantly separated from index finger, consider it raised
    if distance_from_index > 0.1:  # Increased threshold
        finger_states[0] = True
    
    # Method 3: Check angle between thumb segments (more accurate)
    # Calculate vectors
    v1 = np.array([mcp_x - wrist_x, mcp_y - wrist_y])
    v2 = np.array([tip_x - mcp_x, tip_y - mcp_y])
    
    # Calculate angle between vectors
    dot_product = np.dot(v1, v2)
    norm_v1 = np.linalg.norm(v1)
    norm_v2 = np.linalg.norm(v2)
    
    if norm_v1 > 0 and norm_v2 > 0:
        angle = np.arccos(dot_product / (norm_v1 * norm_v2))
        angle_degrees = np.degrees(angle)
        
        # If thumb is extended (angle > 90 degrees), consider it raised
        if angle_degrees > 90:
            finger_states[0] = True
    
    # Method 4: Alternative approach - check relative positions
    # For right hand in mirrored view, thumb is extended if tip is to left of MCP
    if tip_x < mcp_x - 0.05:  # Thumb tip is significantly to the left
        finger_states[0] = True
    
    # Ensure thumb is not accidentally counted when hand is closed
    # Check if other fingers are raised - if most are down, thumb might also be down
    other_fingers_raised = sum(finger_states[1:])
    if other_fingers_raised == 0 and finger_states[0]:
        # Check thumb position relative to index finger
        index_tip = hand_landmarks.landmark[8]
        if tip_y > index_tip.y:  # If thumb tip is below index tip
            finger_states[0] = False
    
    # Count raised fingers
    finger_count = sum(finger_states)
    
    return finger_count, finger_states

# -------------------- GESTURE LOGIC --------------------
def gesture_logic(count, finger_states):
    """Enhanced gesture recognition"""
    if count == 0:
        return "FIST"
    elif count == 1:
        # Check which finger is raised
        if finger_states[1]:
            return "POINTING"
        elif finger_states[0]:
            return "THUMBS UP"
    elif count == 2:
        if finger_states[1] and finger_states[2]:
            return "PEACE SIGN"
        return "TWO FINGERS"
    elif count == 3:
        return "THREE FINGERS"
    elif count == 4:
        return "FOUR FINGERS"
    elif count == 5:
        return "OPEN HAND"
    return "NO GESTURE"

# -------------------- GUI APPLICATION --------------------
class HandGestureApp(QMainWindow):
    screenshot_saved = pyqtSignal(str)
    
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Hand Gesture Counter")
        self.setGeometry(100, 100, 1000, 700)
        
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
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 480)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)
        
        # Application state
        self.counting_enabled = True
        self.finger_count = 0
        self.finger_states = [False] * 5
        self.screenshot_count = 0
        self.is_fullscreen = False
        self.camera_visible = True
        
        # Setup complete menu bar
        self.setup_complete_menu_bar()
        
        # Setup UI with responsive design
        self.setup_ui()
        
        # Setup keyboard shortcuts
        self.setup_shortcuts()
        
        # Timer for real-time video update
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(30)
        
        # Connect signals
        self.screenshot_saved.connect(self.on_screenshot_saved)

    def setup_complete_menu_bar(self):
        """Setup complete menu bar with all functionalities"""
        menubar = self.menuBar()
        
        # ========== FILE MENU ==========
        file_menu = menubar.addMenu("&File")
        
        # Start counting
        start_action = QAction("▶ Start Counting", self)
        start_action.setShortcut("Ctrl+S")
        start_action.triggered.connect(self.start_counting)
        file_menu.addAction(start_action)
        
        # Stop counting
        stop_action = QAction("⏸ Stop Counting", self)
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
        
        # ========== EDIT MENU ==========
        edit_menu = menubar.addMenu("&Edit")
        
        # Undo
        undo_action = QAction("Undo", self)
        undo_action.setShortcut("Ctrl+Z")
        edit_menu.addAction(undo_action)
        
        # Redo
        redo_action = QAction("Redo", self)
        redo_action.setShortcut("Ctrl+Y")
        edit_menu.addAction(redo_action)
        
        edit_menu.addSeparator()
        
        # Cut
        cut_action = QAction("Cut", self)
        cut_action.setShortcut("Ctrl+X")
        edit_menu.addAction(cut_action)
        
        # Copy
        copy_action = QAction("Copy", self)
        copy_action.setShortcut("Ctrl+C")
        edit_menu.addAction(copy_action)
        
        # Paste
        paste_action = QAction("Paste", self)
        paste_action.setShortcut("Ctrl+V")
        edit_menu.addAction(paste_action)
        
        # ========== VIEW MENU ==========
        view_menu = menubar.addMenu("&View")
        
        # Fullscreen toggle
        self.fullscreen_action = QAction("Fullscreen", self)
        self.fullscreen_action.setShortcut("F11")
        self.fullscreen_action.setCheckable(True)
        self.fullscreen_action.triggered.connect(self.toggle_fullscreen)
        view_menu.addAction(self.fullscreen_action)
        
        # Camera visibility
        self.camera_action = QAction("Show Camera", self)
        self.camera_action.setShortcut("F2")
        self.camera_action.setCheckable(True)
        self.camera_action.setChecked(True)
        self.camera_action.triggered.connect(self.toggle_camera)
        view_menu.addAction(self.camera_action)
        
        # Controls visibility
        self.controls_action = QAction("Show Controls", self)
        self.controls_action.setShortcut("F3")
        self.controls_action.setCheckable(True)
        self.controls_action.setChecked(True)
        self.controls_action.triggered.connect(self.toggle_controls)
        view_menu.addAction(self.controls_action)
        
        # ========== HELP MENU ==========
        help_menu = menubar.addMenu("&Help")
        
        # About
        about_action = QAction("About", self)
        about_action.triggered.connect(self.show_about)
        help_menu.addAction(about_action)
        
        # Status bar
        self.statusBar().showMessage("Ready")

    # ========== MENU ACTION IMPLEMENTATIONS ==========
    def toggle_camera(self):
        """Toggle camera visibility"""
        self.camera_visible = self.camera_action.isChecked()
        self.image_label.setVisible(self.camera_visible)
        self.statusBar().showMessage("Camera toggled")
        
    def toggle_controls(self):
        """Toggle controls visibility"""
        visible = self.controls_action.isChecked()
        self.control_frame.setVisible(visible)
        self.statusBar().showMessage("Controls toggled")

    def show_about(self):
        """Show about dialog"""
        QMessageBox.about(self, "About", "Hand Gesture Counter v1.0")

    def setup_ui(self):
        """Setup UI with clean layout"""
        # Create central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Main vertical layout
        main_layout = QVBoxLayout(central_widget)
        main_layout.setSpacing(6)
        main_layout.setContentsMargins(8, 8, 8, 8)
        
        # ========== TOP SECTION - Camera ==========
        self.camera_frame = QFrame()
        self.camera_frame.setStyleSheet("background-color: black; border: 2px solid blue; border-radius: 6px;")
        camera_layout = QVBoxLayout(self.camera_frame)
        camera_layout.setContentsMargins(4, 4, 4, 4)
        
        # Camera label
        self.image_label = QLabel()
        self.image_label.setMinimumSize(480, 320)
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setStyleSheet("background-color: black;")
        
        camera_layout.addWidget(self.image_label, alignment=Qt.AlignmentFlag.AlignCenter)
        
        # ========== MIDDLE SECTION - Info Display ==========
        middle_frame = QFrame()
        middle_layout = QHBoxLayout(middle_frame)
        middle_layout.setSpacing(10)
        
        # Finger count display
        count_frame = QFrame()
        count_layout = QVBoxLayout(count_frame)
        
        count_title = QLabel("FINGER COUNT")
        count_title.setStyleSheet("font-weight: bold; color: #27ae60;")
        
        self.finger_display = QLabel("0")
        self.finger_display.setStyleSheet("font-size: 64px; font-weight: bold; color: #27ae60;")
        self.finger_display.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        count_layout.addWidget(count_title)
        count_layout.addWidget(self.finger_display)
        
        # Gesture display
        gesture_frame = QFrame()
        gesture_layout = QVBoxLayout(gesture_frame)
        
        gesture_title = QLabel("GESTURE")
        gesture_title.setStyleSheet("font-weight: bold; color: #f39c12;")
        
        self.gesture_display = QLabel("NO HAND")
        self.gesture_display.setStyleSheet("font-size: 20px; font-weight: bold; color: #f39c12;")
        self.gesture_display.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        gesture_layout.addWidget(gesture_title)
        gesture_layout.addWidget(self.gesture_display)
        
        middle_layout.addWidget(count_frame)
        middle_layout.addWidget(gesture_frame)
        
        # ========== BOTTOM SECTION - Controls ==========
        self.control_frame = QFrame()
        control_layout = QVBoxLayout(self.control_frame)
        
        # Button grid
        button_grid = QGridLayout()
        button_grid.setSpacing(5)
        button_grid.setHorizontalSpacing(10)
        
        # Create smaller buttons
        self.start_btn = QPushButton("▶ START")
        self.start_btn.setStyleSheet("background-color: #27ae60; color: white; padding: 6px; font-weight: bold;")
        self.start_btn.clicked.connect(self.start_counting)
        
        self.stop_btn = QPushButton("⏸ STOP")
        self.stop_btn.setStyleSheet("background-color: #e74c3c; color: white; padding: 6px; font-weight: bold;")
        self.stop_btn.clicked.connect(self.stop_counting)
        self.stop_btn.setEnabled(False)
        
        self.screenshot_btn = QPushButton("📸 SCREENSHOT")
        self.screenshot_btn.setStyleSheet("background-color: #9b59b6; color: white; padding: 6px; font-weight: bold;")
        self.screenshot_btn.clicked.connect(self.take_screenshot)
        
        self.save_btn = QPushButton("💾 SAVE")
        self.save_btn.setStyleSheet("background-color: #f39c12; color: black; padding: 6px; font-weight: bold;")
        self.save_btn.clicked.connect(self.save_image)
        
        self.fullscreen_btn = QPushButton("🖥 FULLSCREEN")
        self.fullscreen_btn.clicked.connect(self.toggle_fullscreen)
        
        self.exit_btn = QPushButton("🚪 EXIT")
        self.exit_btn.setStyleSheet("background-color: #95a5a6; color: white; padding: 6px; font-weight: bold;")
        self.exit_btn.clicked.connect(self.close_app)
        
        # Add buttons to grid
        button_grid.addWidget(self.start_btn, 0, 0)
        button_grid.addWidget(self.stop_btn, 0, 1)
        button_grid.addWidget(self.screenshot_btn, 0, 2)
        button_grid.addWidget(self.save_btn, 1, 0)
        button_grid.addWidget(self.fullscreen_btn, 1, 1)
        button_grid.addWidget(self.exit_btn, 1, 2)
        
        # Message display
        self.message_label = QLabel("")
        self.message_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        # Add to control layout
        control_layout.addLayout(button_grid)
        control_layout.addWidget(self.message_label)
        
        # ========== FINGER STATUS INDICATORS IN STATUS BAR ==========
        # Create a widget for finger status in status bar
        finger_widget = QWidget()
        finger_layout = QHBoxLayout(finger_widget)
        finger_layout.setSpacing(15)
        finger_layout.setContentsMargins(0, 0, 0, 0)
        
        # Create arrow-only finger indicators
        self.finger_labels = []
        finger_arrows = ["T", "I", "M", "R", "P"]  # First letters for tooltips
        
        for arrow in finger_arrows:
            # Create label with arrow only
            state_label = QLabel("↓")
            state_label.setToolTip(f"{'Thumb' if arrow == 'T' else 'Index' if arrow == 'I' else 'Middle' if arrow == 'M' else 'Ring' if arrow == 'R' else 'Pinky'}")
            state_label.setStyleSheet("font-size: 14px; font-weight: bold;")
            state_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            
            finger_layout.addWidget(state_label)
            self.finger_labels.append(state_label)
        
        # Add separator and status
        finger_layout.addWidget(QLabel("|"))
        
        self.status_indicator = QLabel("🟢 READY")
        finger_layout.addWidget(self.status_indicator)
        
        # Add to status bar permanently
        self.statusBar().addPermanentWidget(finger_widget)
        
        # ========== ADD ALL SECTIONS ==========
        main_layout.addWidget(self.camera_frame, 60)   # 60% for camera
        main_layout.addWidget(middle_frame, 20)        # 20% for display
        main_layout.addWidget(self.control_frame, 20)  # 20% for controls

    def setup_shortcuts(self):
        """Setup keyboard shortcuts"""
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
            self.fullscreen_action.setChecked(False)
            self.fullscreen_btn.setText("🖥 FULLSCREEN")
            self.statusBar().showMessage("Window mode")
            
            # Adjust for window mode
            self.image_label.setMinimumSize(480, 320)
            self.finger_display.setStyleSheet("font-size: 64px; font-weight: bold; color: #27ae60;")
        else:
            self.showFullScreen()
            self.is_fullscreen = True
            self.fullscreen_action.setChecked(True)
            self.fullscreen_btn.setText("🖥 WINDOW")
            self.statusBar().showMessage("Fullscreen mode")
            
            # Adjust for fullscreen mode
            self.image_label.setMinimumSize(640, 480)
            self.finger_display.setStyleSheet("font-size: 80px; font-weight: bold; color: #2ecc71;")

    # -------------------- BUTTON FUNCTIONS --------------------
    def start_counting(self):
        """Enable finger counting"""
        self.counting_enabled = True
        self.status_indicator.setText("🟢 COUNTING")
        self.status_indicator.setStyleSheet("color: #27ae60; font-weight: bold;")
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.show_message("Counting started", "success")
        self.statusBar().showMessage("Counting active")

    def stop_counting(self):
        """Disable finger counting"""
        self.counting_enabled = False
        self.status_indicator.setText("🔴 STOPPED")
        self.status_indicator.setStyleSheet("color: #e74c3c; font-weight: bold;")
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.show_message("Counting stopped", "warning")
        self.statusBar().showMessage("Counting stopped")

    def take_screenshot(self):
        """Take screenshot of current frame - USER CONTROLLED ONLY"""
        ret, frame = self.cap.read()
        if ret:
            frame = cv2.flip(frame, 1)
            
            timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            cv2.putText(frame, f"Fingers: {self.finger_count}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(frame, f"Time: {timestamp}", 
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            
            filename = f"screenshot_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
            cv2.imwrite(filename, frame)
            
            self.screenshot_count += 1
            self.show_message(f"Screenshot saved", "success")
            self.statusBar().showMessage("Screenshot saved")
            
            self.screenshot_saved.emit(filename)

    def save_image(self):
        """Save current frame as image"""
        ret, frame = self.cap.read()
        if ret:
            frame = cv2.flip(frame, 1)
            
            timestamp = datetime.datetime.now().strftime("%Y-%m-d %H:%M:%S")
            cv2.putText(frame, f"Saved: {timestamp}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            
            filename = f"gesture_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
            cv2.imwrite(filename, frame)
            
            self.show_message(f"Image saved", "info")
            self.statusBar().showMessage("Image saved")

    def close_app(self):
        """Cleanup and close application"""
        reply = QMessageBox.question(self, 'Exit', 'Exit application?',
                                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        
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
        self.message_label.setStyleSheet(f"color: {color}; font-weight: bold; padding: 8px;")
        
        QTimer.singleShot(3000, lambda: self.message_label.setText(""))

    def on_screenshot_saved(self, filename):
        """Handle screenshot saved signal"""
        pass

    # -------------------- VIDEO PROCESSING --------------------
    def update_frame(self):
        """Process and display video frame - NO AUTO-SCREENSHOT"""
        # Skip if minimized
        if self.isMinimized() or not self.isVisible():
            return
        
        ret, frame = self.cap.read()
        if not ret:
            self.show_message("Camera error", "error")
            return
            
        frame = cv2.flip(frame, 1)
        
        # Resize frame
        label_size = self.image_label.size()
        if label_size.width() > 0 and label_size.height() > 0:
            frame = cv2.resize(frame, (label_size.width(), label_size.height()))
        
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb)
        
        self.finger_count = 0
        gesture_action = "NO HAND"
        
        if self.counting_enabled and results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                self.mp_draw.draw_landmarks(
                    frame, 
                    hand_landmarks, 
                    self.mp_hands.HAND_CONNECTIONS,
                    self.mp_draw.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                    self.mp_draw.DrawingSpec(color=(0, 0, 255), thickness=2)
                )
                
                self.finger_count, self.finger_states = count_fingers(hand_landmarks)
                gesture_action = gesture_logic(self.finger_count, self.finger_states)
                
                # Draw finger count and thumb status on frame
                text_scale = max(0.5, label_size.width() / 800)
                cv2.putText(frame, f"Fingers: {self.finger_count}", (20, 40),
                           cv2.FONT_HERSHEY_SIMPLEX, text_scale, (0, 255, 255), 2)
                
                # Draw thumb status for debugging
                thumb_status = "UP" if self.finger_states[0] else "DOWN"
                cv2.putText(frame, f"Thumb: {thumb_status}", (20, 80),
                           cv2.FONT_HERSHEY_SIMPLEX, text_scale * 0.8, (255, 100, 0), 2)
                
                # REMOVED AUTO-SCREENSHOT: No automatic screenshot on 5 fingers
                # Screenshot is now USER-CONTROLLED ONLY via button or menu
        
        # Convert and display
        if frame.shape[0] > 0 and frame.shape[1] > 0:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_frame.shape
            bytes_per_line = ch * w
            qt_image = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
            pixmap = QPixmap.fromImage(qt_image)
            
            scaled_pixmap = pixmap.scaled(self.image_label.size(), 
                                         Qt.AspectRatioMode.KeepAspectRatio,
                                         Qt.TransformationMode.SmoothTransformation)
            self.image_label.setPixmap(scaled_pixmap)
        
        # Update UI
        self.finger_display.setText(str(self.finger_count))
        self.gesture_display.setText(gesture_action)
        
        # Update arrow-only finger indicators in status bar
        for i, label in enumerate(self.finger_labels):
            if i < len(self.finger_states):
                state = self.finger_states[i]
                color = "#27ae60" if state else "#e74c3c"
                arrow = "↑" if state else "↓"
                label.setText(arrow)
                label.setStyleSheet(f"font-size: 14px; color: {color}; font-weight: bold;")
        
        if self.counting_enabled:
            self.statusBar().showMessage(f"Active | Fingers: {self.finger_count}")

    def keyPressEvent(self, event):
        """Handle key press events"""
        if event.key() == Qt.Key.Key_F11:
            self.toggle_fullscreen()
        elif event.key() == Qt.Key.Key_Escape and self.is_fullscreen:
            self.toggle_fullscreen()
        super().keyPressEvent(event)

    def resizeEvent(self, event):
        """Handle window resize"""
        super().resizeEvent(event)
        QTimer.singleShot(50, self.update_frame)

# -------------------- RUN APP --------------------
if __name__ == "__main__":
    app = QApplication(sys.argv)
    
    window = HandGestureApp()
    window.show()
    
    app.aboutToQuit.connect(window.close_app)
    sys.exit(app.exec())