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
        return "FIST"
    elif count == 1:
        # Check which finger is raised
        if finger_states[1]:  # Index finger
            return "POINTING"
        elif finger_states[0]:  # Thumb
            return "THUMBS UP"
    elif count == 2:
        # Check for peace sign (index and middle)
        if finger_states[1] and finger_states[2]:
            return "PEACE SIGN"
        else:
            return "TWO FINGERS"
    elif count == 3:
        return "THREE FINGERS"
    elif count == 4:
        return "FOUR FINGERS"
    elif count == 5:
        return "OPEN HAND"
    else:
        return "NONE"

# -------------------- GUI APPLICATION --------------------
class HandGestureApp(QMainWindow):
    screenshot_saved = pyqtSignal(str)
    
    def __init__(self):
        super().__init__()
        self.setWindowTitle("🤖 Hand Gesture Counter")
        self.setGeometry(100, 100, 1300, 800)
        
        # Set window flags for custom title bar
        self.setWindowFlags(Qt.WindowType.CustomizeWindowHint | 
                           Qt.WindowType.WindowMinimizeButtonHint |
                           Qt.WindowType.WindowCloseButtonHint |
                           Qt.WindowType.Window)
        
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
        
        # Setup custom title bar
        self.setup_custom_title_bar()
        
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
            QMainWindow {
                background-color: #0d1117;
                color: #ffffff;
                font-family: 'Segoe UI', Arial;
            }
            QWidget {
                background-color: #0d1117;
                color: #ffffff;
            }
            QLabel {
                padding: 4px;
            }
            QPushButton {
                background-color: #21262d;
                color: #ffffff;
                border: 1px solid #30363d;
                padding: 10px 14px;
                border-radius: 6px;
                font-size: 12px;
                font-weight: bold;
                margin: 4px;
                min-width: 110px;
                min-height: 36px;
            }
            QPushButton:hover {
                background-color: #30363d;
                border-color: #58a6ff;
            }
            QPushButton:pressed {
                background-color: #161b22;
            }
            QPushButton#startBtn {
                background-color: #238636;
                color: white;
                border-color: #2ea043;
                font-size: 13px;
            }
            QPushButton#startBtn:hover {
                background-color: #2ea043;
            }
            QPushButton#stopBtn {
                background-color: #da3633;
                color: white;
                border-color: #f85149;
                font-size: 13px;
            }
            QPushButton#stopBtn:hover {
                background-color: #f85149;
            }
            QPushButton#saveBtn {
                background-color: #d29922;
                color: #0d1117;
                border-color: #e3b341;
                font-size: 13px;
            }
            QPushButton#saveBtn:hover {
                background-color: #e3b341;
            }
            QPushButton#screenshotBtn {
                background-color: #8957e5;
                color: white;
                border-color: #a371f7;
                font-size: 13px;
            }
            QPushButton#screenshotBtn:hover {
                background-color: #a371f7;
            }
            QFrame {
                background-color: #161b22;
                border-radius: 8px;
                padding: 10px;
                border: 1px solid #30363d;
            }
            QMenuBar {
                background-color: #0d1117;
                color: #ffffff;
                padding: 5px;
                font-size: 12px;
                border-bottom: 1px solid #30363d;
            }
            QMenuBar::item:selected {
                background-color: #21262d;
                border-radius: 4px;
            }
            QMenu {
                background-color: #161b22;
                color: #ffffff;
                border: 1px solid #30363d;
            }
            QMenu::item:selected {
                background-color: #21262d;
            }
            QStatusBar {
                background-color: #0d1117;
                color: #8b949e;
                border-top: 1px solid #30363d;
                font-size: 10px;
                padding: 3px;
            }
            #titleBar {
                background-color: #0d1117;
                border-bottom: 1px solid #30363d;
            }
            #windowControls {
                background-color: transparent;
                border: none;
                padding: 0px;
            }
            #windowButton {
                background-color: transparent;
                border: none;
                padding: 8px 12px;
                font-size: 14px;
                color: #8b949e;
                border-radius: 0px;
                min-width: 40px;
                min-height: 30px;
            }
            #windowButton:hover {
                background-color: #21262d;
                color: #ffffff;
            }
            #windowButton#closeBtn:hover {
                background-color: #da3633;
                color: white;
            }
            #fullscreenIndicator {
                font-size: 16px;
                font-weight: bold;
                color: #58a6ff;
                padding: 5px 10px;
                border-radius: 4px;
                background-color: #161b22;
                border: 1px solid #30363d;
            }
        """)

    def setup_custom_title_bar(self):
        """Setup custom title bar with window controls"""
        # Create custom title bar widget
        self.title_bar = QWidget()
        self.title_bar.setObjectName("titleBar")
        self.title_bar.setFixedHeight(32)
        
        # Title bar layout
        title_layout = QHBoxLayout(self.title_bar)
        title_layout.setContentsMargins(10, 0, 5, 0)
        title_layout.setSpacing(10)
        
        # App title and icon
        title_label = QLabel("🤖 Hand Gesture Counter")
        title_label.setStyleSheet("font-size: 14px; font-weight: bold; color: #58a6ff;")
        
        # Spacer
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        
        # Fullscreen indicator
        self.fullscreen_indicator = QLabel("🖥️ Window Mode")
        self.fullscreen_indicator.setObjectName("fullscreenIndicator")
        
        # Window controls frame
        controls_frame = QFrame()
        controls_frame.setObjectName("windowControls")
        controls_layout = QHBoxLayout(controls_frame)
        controls_layout.setSpacing(0)
        controls_layout.setContentsMargins(0, 0, 0, 0)
        
        # Minimize button
        self.minimize_btn = QPushButton("─")
        self.minimize_btn.setObjectName("windowButton")
        self.minimize_btn.setToolTip("Minimize")
        self.minimize_btn.clicked.connect(self.showMinimized)
        
        # Maximize/Restore button
        self.maximize_btn = QPushButton("🗖")
        self.maximize_btn.setObjectName("windowButton")
        self.maximize_btn.setToolTip("Maximize/Restore")
        self.maximize_btn.clicked.connect(self.toggle_maximize)
        
        # Close button
        self.close_btn = QPushButton("✕")
        self.close_btn.setObjectName("windowButton")
        self.close_btn.setObjectName("closeBtn")
        self.close_btn.setToolTip("Close")
        self.close_btn.clicked.connect(self.close)
        
        # Add controls
        controls_layout.addWidget(self.minimize_btn)
        controls_layout.addWidget(self.maximize_btn)
        controls_layout.addWidget(self.close_btn)
        
        # Add widgets to title layout
        title_layout.addWidget(title_label)
        title_layout.addWidget(spacer)
        title_layout.addWidget(self.fullscreen_indicator)
        title_layout.addWidget(controls_frame)
        
        # Set custom title bar
        self.setMenuWidget(self.title_bar)

    def toggle_maximize(self):
        """Toggle between maximize and normal window"""
        if self.isMaximized():
            self.showNormal()
            self.maximize_btn.setText("🗖")
            self.maximize_btn.setToolTip("Maximize")
        else:
            self.showMaximized()
            self.maximize_btn.setText("🗗")
            self.maximize_btn.setToolTip("Restore")

    def setup_menu_bar(self):
        """Setup menu bar"""
        menubar = self.menuBar()
        
        # File menu
        file_menu = menubar.addMenu("&File")
        
        start_action = QAction("▶️ Start Counting", self)
        start_action.setShortcut("Ctrl+S")
        start_action.triggered.connect(self.start_counting)
        file_menu.addAction(start_action)
        
        stop_action = QAction("⏸️ Stop Counting", self)
        stop_action.setShortcut("Ctrl+T")
        stop_action.triggered.connect(self.stop_counting)
        file_menu.addAction(stop_action)
        
        file_menu.addSeparator()
        
        save_action = QAction("💾 Save Image", self)
        save_action.setShortcut("Ctrl+I")
        save_action.triggered.connect(self.save_image)
        file_menu.addAction(save_action)
        
        screenshot_action = QAction("📸 Take Screenshot", self)
        screenshot_action.setShortcut("Ctrl+P")
        screenshot_action.triggered.connect(self.take_screenshot)
        file_menu.addAction(screenshot_action)
        
        file_menu.addSeparator()
        
        exit_action = QAction("🚪 Exit", self)
        exit_action.setShortcut("Ctrl+Q")
        exit_action.triggered.connect(self.close_app)
        file_menu.addAction(exit_action)
        
        # View menu
        view_menu = menubar.addMenu("&View")
        
        fullscreen_action = QAction("🖥️ Toggle Fullscreen", self)
        fullscreen_action.setShortcut("F11")
        fullscreen_action.triggered.connect(self.toggle_fullscreen)
        view_menu.addAction(fullscreen_action)
        
        # Help menu
        help_menu = menubar.addMenu("&Help")
        
        about_action = QAction("ℹ️ About", self)
        about_action.triggered.connect(self.show_about)
        help_menu.addAction(about_action)

    def setup_ui_organized(self):
        """Setup UI with better fullscreen visibility"""
        # Create central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Main layout
        main_layout = QHBoxLayout(central_widget)
        main_layout.setSpacing(15)
        main_layout.setContentsMargins(15, 10, 15, 10)
        
        # ========== LEFT SECTION - Camera (Larger) ==========
        left_panel = QFrame()
        left_panel.setStyleSheet("""
            QFrame {
                background-color: #000000;
                border-radius: 10px;
                border: 3px solid #238636;
            }
        """)
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(10, 10, 10, 10)
        
        # Camera title
        camera_title = QLabel("📷 LIVE CAMERA FEED")
        camera_title.setStyleSheet("""
            font-size: 16px;
            font-weight: bold;
            color: #58a6ff;
            padding: 8px;
            background-color: #161b22;
            border-radius: 6px;
            margin-bottom: 10px;
        """)
        
        # Camera display (LARGEST possible)
        self.image_label = QLabel()
        self.image_label.setMinimumSize(720, 540)  # Even larger for fullscreen
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setStyleSheet("background-color: #000000;")
        
        left_layout.addWidget(camera_title)
        left_layout.addWidget(self.image_label, alignment=Qt.AlignmentFlag.AlignCenter)
        
        # ========== RIGHT SECTION - Controls & Count Display ==========
        right_panel = QFrame()
        right_panel.setMinimumWidth(380)  # Wider for better visibility
        right_layout = QVBoxLayout(right_panel)
        right_layout.setSpacing(15)
        
        # 1. FINGER COUNT DISPLAY (LARGE AND PROMINENT)
        count_container = QFrame()
        count_container.setStyleSheet("""
            QFrame {
                background-color: #161b22;
                border-radius: 12px;
                border: 3px solid #238636;
                padding: 15px;
            }
        """)
        count_layout = QVBoxLayout(count_container)
        count_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        count_title = QLabel("🎯 FINGER COUNT")
        count_title.setStyleSheet("""
            font-size: 20px;
            font-weight: bold;
            color: #58a6ff;
            text-align: center;
            margin-bottom: 10px;
        """)
        
        # LARGE number display - highly visible even in fullscreen
        self.finger_display = QLabel("0")
        self.finger_display.setStyleSheet("""
            QLabel {
                font-size: 96px;  /* Much larger for fullscreen visibility */
                font-weight: bold;
                color: #238636;
                padding: 30px;
                text-align: center;
                background-color: #0d1117;
                border-radius: 15px;
                border: 4px solid #2ea043;
                min-width: 200px;
                min-height: 200px;
            }
        """)
        self.finger_display.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        count_layout.addWidget(count_title)
        count_layout.addWidget(self.finger_display)
        
        # 2. GESTURE DISPLAY
        gesture_container = QFrame()
        gesture_container.setStyleSheet("""
            QFrame {
                background-color: #161b22;
                border-radius: 10px;
                border: 2px solid #d29922;
                padding: 12px;
            }
        """)
        gesture_layout = QVBoxLayout(gesture_container)
        
        gesture_title = QLabel("🤖 GESTURE DETECTED")
        gesture_title.setStyleSheet("""
            font-size: 16px;
            font-weight: bold;
            color: #d29922;
            text-align: center;
            margin-bottom: 8px;
        """)
        
        self.gesture_display = QLabel("WAITING FOR HAND...")
        self.gesture_display.setStyleSheet("""
            QLabel {
                font-size: 22px;  /* Larger for visibility */
                font-weight: bold;
                color: #e3b341;
                padding: 15px;
                background-color: #0d1117;
                border-radius: 8px;
                text-align: center;
                min-height: 70px;
            }
        """)
        self.gesture_display.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        gesture_layout.addWidget(gesture_title)
        gesture_layout.addWidget(self.gesture_display)
        
        # 3. CONTROL BUTTONS (BETTER VISIBILITY)
        control_container = QFrame()
        control_container.setStyleSheet("""
            QFrame {
                background-color: #161b22;
                border-radius: 10px;
                border: 2px solid #30363d;
                padding: 12px;
            }
        """)
        control_layout = QGridLayout(control_container)
        control_layout.setSpacing(10)
        control_layout.setHorizontalSpacing(15)
        
        # Larger buttons with better visibility
        self.start_btn = QPushButton("▶️ START COUNTING")
        self.start_btn.setObjectName("startBtn")
        self.start_btn.clicked.connect(self.start_counting)
        self.start_btn.setToolTip("Start finger counting (Ctrl+S)")
        self.start_btn.setMinimumHeight(45)
        
        self.stop_btn = QPushButton("⏸️ STOP COUNTING")
        self.stop_btn.setObjectName("stopBtn")
        self.stop_btn.clicked.connect(self.stop_counting)
        self.stop_btn.setToolTip("Stop finger counting (Ctrl+T)")
        self.stop_btn.setMinimumHeight(45)
        self.stop_btn.setEnabled(False)
        
        self.screenshot_btn = QPushButton("📸 TAKE SCREENSHOT")
        self.screenshot_btn.setObjectName("screenshotBtn")
        self.screenshot_btn.clicked.connect(self.take_screenshot)
        self.screenshot_btn.setToolTip("Take screenshot (Ctrl+P)")
        self.screenshot_btn.setMinimumHeight(45)
        
        self.save_btn = QPushButton("💾 SAVE IMAGE")
        self.save_btn.setObjectName("saveBtn")
        self.save_btn.clicked.connect(self.save_image)
        self.save_btn.setToolTip("Save image (Ctrl+I)")
        self.save_btn.setMinimumHeight(45)
        
        self.fullscreen_btn = QPushButton("🖥️ TOGGLE FULLSCREEN")
        self.fullscreen_btn.clicked.connect(self.toggle_fullscreen)
        self.fullscreen_btn.setToolTip("Toggle fullscreen (F11)")
        self.fullscreen_btn.setMinimumHeight(45)
        
        self.exit_btn = QPushButton("🚪 EXIT APPLICATION")
        self.exit_btn.clicked.connect(self.close_app)
        self.exit_btn.setToolTip("Exit application (Ctrl+Q)")
        self.exit_btn.setMinimumHeight(45)
        self.exit_btn.setStyleSheet("""
            QPushButton {
                background-color: #da3633;
                color: white;
                border-color: #f85149;
                font-size: 13px;
            }
            QPushButton:hover {
                background-color: #f85149;
            }
        """)
        
        # Add buttons in 2x3 grid
        control_layout.addWidget(self.start_btn, 0, 0)
        control_layout.addWidget(self.stop_btn, 0, 1)
        control_layout.addWidget(self.screenshot_btn, 1, 0)
        control_layout.addWidget(self.save_btn, 1, 1)
        control_layout.addWidget(self.fullscreen_btn, 2, 0)
        control_layout.addWidget(self.exit_btn, 2, 1)
        
        # 4. FINGER STATUS INDICATORS
        fingers_container = QFrame()
        fingers_container.setStyleSheet("""
            QFrame {
                background-color: #161b22;
                border-radius: 10px;
                border: 2px solid #8957e5;
                padding: 12px;
            }
        """)
        fingers_layout = QVBoxLayout(fingers_container)
        
        fingers_title = QLabel("🖐️ FINGER STATUS")
        fingers_title.setStyleSheet("""
            font-size: 16px;
            font-weight: bold;
            color: #8957e5;
            text-align: center;
            margin-bottom: 10px;
        """)
        
        # Finger indicators - horizontal layout
        fingers_grid = QHBoxLayout()
        fingers_grid.setSpacing(20)
        fingers_grid.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        self.finger_labels = []
        finger_names = ["THUMB", "INDEX", "MIDDLE", "RING", "PINKY"]
        
        for name in finger_names:
            finger_item = QVBoxLayout()
            finger_item.setSpacing(8)
            finger_item.setAlignment(Qt.AlignmentFlag.AlignCenter)
            
            # Name
            name_label = QLabel(name)
            name_label.setStyleSheet("font-size: 11px; color: #8b949e; text-align: center;")
            
            # Large arrow indicator
            state_label = QLabel("↓")
            state_label.setStyleSheet("""
                font-size: 36px;
                color: #da3633;
                text-align: center;
                min-width: 50px;
                min-height: 50px;
            """)
            state_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            
            finger_item.addWidget(name_label)
            finger_item.addWidget(state_label)
            fingers_grid.addLayout(finger_item)
            self.finger_labels.append(state_label)
        
        fingers_layout.addWidget(fingers_title)
        fingers_layout.addLayout(fingers_grid)
        
        # 5. MESSAGE DISPLAY
        self.message_label = QLabel("")
        self.message_label.setStyleSheet("""
            QLabel {
                font-size: 12px;
                color: #58a6ff;
                padding: 12px;
                background-color: #161b22;
                border-radius: 8px;
                text-align: center;
                border: 1px solid #30363d;
                min-height: 50px;
            }
        """)
        self.message_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        # Add all widgets to right layout
        right_layout.addWidget(count_container)
        right_layout.addWidget(gesture_container)
        right_layout.addWidget(control_container)
        right_layout.addWidget(fingers_container)
        right_layout.addWidget(self.message_label)
        right_layout.addStretch()
        
        # ========== ADD PANELS TO MAIN LAYOUT ==========
        main_layout.addWidget(left_panel, 65)   # 65% for camera
        main_layout.addWidget(right_panel, 35)  # 35% for controls
        
        # Status indicator in status bar
        self.status_indicator = QLabel("🟢 READY")
        self.status_indicator.setStyleSheet("""
            font-size: 12px;
            font-weight: bold;
            color: #238636;
            padding: 2px 8px;
            background-color: #161b22;
            border-radius: 4px;
            border: 1px solid #30363d;
        """)
        self.statusBar().addPermanentWidget(self.status_indicator)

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
        """Toggle fullscreen mode with better visibility"""
        if self.is_fullscreen:
            self.showNormal()
            self.is_fullscreen = False
            self.fullscreen_indicator.setText("🖥️ Window Mode")
            self.fullscreen_btn.setText("🖥️ TOGGLE FULLSCREEN")
            self.statusBar().showMessage("Exited fullscreen mode")
            
            # Make elements more prominent in window mode
            self.finger_display.setStyleSheet("""
                QLabel {
                    font-size: 96px;
                    font-weight: bold;
                    color: #238636;
                    padding: 30px;
                    text-align: center;
                    background-color: #0d1117;
                    border-radius: 15px;
                    border: 4px solid #2ea043;
                    min-width: 200px;
                    min-height: 200px;
                }
            """)
        else:
            self.showFullScreen()
            self.is_fullscreen = True
            self.fullscreen_indicator.setText("🖥️ FULLSCREEN MODE")
            self.fullscreen_btn.setText("🖥️ EXIT FULLSCREEN")
            self.statusBar().showMessage("Entered fullscreen mode - Press ESC to exit")
            
            # Make elements EXTRA prominent in fullscreen mode
            self.finger_display.setStyleSheet("""
                QLabel {
                    font-size: 120px;  /* Even larger in fullscreen */
                    font-weight: bold;
                    color: #2ea043;    /* Brighter green */
                    padding: 40px;
                    text-align: center;
                    background-color: #0d1117;
                    border-radius: 20px;
                    border: 5px solid #3fb950;  /* Thicker border */
                    min-width: 250px;
                    min-height: 250px;
                }
            """)
            
            # Make other text larger too
            self.gesture_display.setStyleSheet("""
                QLabel {
                    font-size: 28px;  /* Larger in fullscreen */
                    font-weight: bold;
                    color: #e3b341;
                    padding: 20px;
                    background-color: #0d1117;
                    border-radius: 10px;
                    text-align: center;
                    min-height: 80px;
                    border: 2px solid #d29922;
                }
            """)

    def show_about(self):
        """Show about dialog"""
        QMessageBox.about(self, "About Hand Gesture Counter",
                         "🤖 Hand Gesture Finger Counter\n\n"
                         "Version: 2.0\n\n"
                         "Features:\n"
                         "• Real-time finger counting\n"
                         "• Gesture recognition\n"
                         "• Fullscreen mode with enhanced visibility\n"
                         "• Screenshot and save functionality\n\n"
                         "Tips:\n"
                         "• Press F11 for fullscreen\n"
                         "• Press Space to toggle counting\n"
                         "• Show 5 fingers for auto-screenshot")

    # -------------------- BUTTON FUNCTIONS --------------------
    def start_counting(self):
        """Enable finger counting"""
        self.counting_enabled = True
        self.status_indicator.setText("🟢 COUNTING")
        self.status_indicator.setStyleSheet("""
            font-size: 12px;
            font-weight: bold;
            color: #2ea043;
            padding: 2px 8px;
            background-color: #161b22;
            border-radius: 4px;
            border: 1px solid #30363d;
        """)
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.show_message("✅ Finger counting STARTED", "success")
        self.statusBar().showMessage("Counting active - Show hand to camera")

    def stop_counting(self):
        """Disable finger counting"""
        self.counting_enabled = False
        self.status_indicator.setText("🔴 STOPPED")
        self.status_indicator.setStyleSheet("""
            font-size: 12px;
            font-weight: bold;
            color: #f85149;
            padding: 2px 8px;
            background-color: #161b22;
            border-radius: 4px;
            border: 1px solid #30363d;
        """)
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.show_message("⏸️ Finger counting STOPPED", "warning")
        self.statusBar().showMessage("Counting stopped - Click Start to resume")

    def take_screenshot(self):
        """Take screenshot of current frame"""
        ret, frame = self.cap.read()
        if ret:
            # Flip for natural view
            frame = cv2.flip(frame, 1)
            
            # Add timestamp and info to image
            timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            cv2.putText(frame, f"FINGERS: {self.finger_count}", 
                       (10, 40), cv2.FONT_HERSHEY_DUPLEX, 1.2, (0, 255, 255), 3)
            cv2.putText(frame, f"TIME: {timestamp}", 
                       (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            
            filename = f"screenshot_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
            cv2.imwrite(filename, frame)
            
            # Update count
            self.screenshot_count += 1
            
            # Show message
            self.show_message(f"📸 Screenshot saved!\n{filename}", "success")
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
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
            
            filename = f"gesture_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
            cv2.imwrite(filename, frame)
            
            # Show message
            self.show_message(f"💾 Image saved!\n{filename}", "info")
            self.statusBar().showMessage(f"Image saved")

    def close_app(self):
        """Cleanup and close application"""
        reply = QMessageBox.question(self, 'Exit Application',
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
            "success": "#2ea043",
            "warning": "#d29922",
            "error": "#f85149",
            "info": "#58a6ff"
        }
        color = colors.get(msg_type, "#58a6ff")
        
        self.message_label.setText(text)
        self.message_label.setStyleSheet(f"""
            QLabel {{
                font-size: 12px;
                color: {color};
                padding: 12px;
                background-color: #161b22;
                border-radius: 8px;
                border: 2px solid {color};
                min-height: 50px;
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
            self.show_message("⚠️ Camera error! Check connection.", "error")
            return
            
        # Flip frame horizontally for mirror effect
        frame = cv2.flip(frame, 1)
        
        # Convert to RGB for MediaPipe
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process with MediaPipe
        results = self.hands.process(rgb)
        
        # Reset finger count
        self.finger_count = 0
        gesture_action = "WAITING..."
        
        # Process hand if counting is enabled
        if self.counting_enabled and results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # Draw hand landmarks
                self.mp_draw.draw_landmarks(
                    frame, 
                    hand_landmarks, 
                    self.mp_hands.HAND_CONNECTIONS,
                    self.mp_draw.DrawingSpec(color=(0, 255, 0), thickness=3, circle_radius=4),
                    self.mp_draw.DrawingSpec(color=(255, 0, 0), thickness=3)
                )
                
                # Count fingers using fixed logic
                self.finger_count, self.finger_states = count_fingers(hand_landmarks)
                
                # Get gesture action
                gesture_action = gesture_logic(self.finger_count, self.finger_states)
                
                # Draw large text on frame for fullscreen visibility
                cv2.putText(frame, f"FINGERS: {self.finger_count}", (20, 60),
                           cv2.FONT_HERSHEY_DUPLEX, 1.5, (0, 255, 255), 3)
                cv2.putText(frame, f"GESTURE: {gesture_action}", (20, 120),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 100, 0), 2)
                
                # Draw status
                cv2.putText(frame, f"STATUS: {'COUNTING' if self.counting_enabled else 'PAUSED'}", 
                           (20, frame.shape[0] - 30), cv2.FONT_HERSHEY_SIMPLEX, 
                           0.8, (100, 255, 100), 2)
                
                # Auto-screenshot for open hand (5 fingers)
                if self.finger_count == 5:
                    self.take_screenshot()
        else:
            # Draw waiting message
            cv2.putText(frame, "SHOW HAND TO CAMERA", 
                       (frame.shape[1]//2 - 150, frame.shape[0]//2),
                       cv2.FONT_HERSHEY_DUPLEX, 1.0, (255, 255, 0), 2)
        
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
                color = "#2ea043" if state else "#f85149"
                arrow = "↑" if state else "↓"
                label.setText(arrow)
                label.setStyleSheet(f"""
                    font-size: 36px;
                    color: {color};
                    text-align: center;
                    min-width: 50px;
                    min-height: 50px;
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
        elif event.key() == Qt.Key.Key_F1:
            self.show_about()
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