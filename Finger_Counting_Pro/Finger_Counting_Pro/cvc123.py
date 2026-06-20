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
        self.setWindowTitle("🤖 Advanced Hand Gesture Control System")
        self.setGeometry(50, 50, 1200, 800)  # Larger screen size for better view
        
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
        
        # Setup toolbar
        self.setup_toolbar()
        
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
                background-color: #1e1e2e;
                color: #cdd6f4;
                font-family: 'Segoe UI', Arial;
            }
            QLabel {
                padding: 5px;
            }
            QPushButton {
                background-color: #2d2d3d;
                color: #cdd6f4;
                border: 1px solid #45475a;
                padding: 10px;
                border-radius: 6px;
                font-size: 12px;
                font-weight: bold;
                margin: 2px;
                min-width: 120px;
            }
            QPushButton:hover {
                background-color: #45475a;
                border-color: #89b4fa;
            }
            QPushButton:pressed {
                background-color: #313244;
            }
            QPushButton#startBtn {
                background-color: #26a269;
                color: white;
                border-color: #2ec27e;
            }
            QPushButton#startBtn:hover {
                background-color: #2ec27e;
            }
            QPushButton#stopBtn {
                background-color: #c01c28;
                color: white;
                border-color: #e66100;
            }
            QPushButton#stopBtn:hover {
                background-color: #e66100;
            }
            QPushButton#saveBtn {
                background-color: #f5c211;
                color: #1e1e2e;
                border-color: #ffbe6f;
            }
            QPushButton#saveBtn:hover {
                background-color: #ffbe6f;
            }
            QPushButton#screenshotBtn {
                background-color: #9141ac;
                color: white;
                border-color: #a347d1;
            }
            QPushButton#screenshotBtn:hover {
                background-color: #a347d1;
            }
            QFrame {
                background-color: #313244;
                border-radius: 8px;
                padding: 10px;
            }
            QMenuBar {
                background-color: #1e1e2e;
                color: #cdd6f4;
                padding: 6px;
                font-size: 13px;
            }
            QMenuBar::item:selected {
                background-color: #45475a;
                border-radius: 4px;
            }
            QMenu {
                background-color: #313244;
                color: #cdd6f4;
                border: 1px solid #45475a;
                padding: 5px;
            }
            QMenu::item {
                padding: 8px 20px;
            }
            QMenu::item:selected {
                background-color: #45475a;
            }
            QStatusBar {
                background-color: #313244;
                color: #89b4fa;
                border-top: 1px solid #45475a;
                font-size: 11px;
            }
            QToolBar {
                background-color: #1e1e2e;
                border: none;
                padding: 5px;
                spacing: 5px;
            }
            QToolButton {
                background-color: #313244;
                color: #cdd6f4;
                border: 1px solid #45475a;
                border-radius: 4px;
                padding: 8px;
                font-size: 11px;
            }
            QToolButton:hover {
                background-color: #45475a;
            }
        """)

    def setup_menu_bar(self):
        """Setup comprehensive menu bar"""
        menubar = self.menuBar()
        
        # ========== FILE MENU ==========
        file_menu = menubar.addMenu("&File")
        
        # New Project
        new_action = QAction("🆕 &New Project", self)
        new_action.setShortcut("Ctrl+N")
        new_action.setStatusTip("Start a new hand gesture project")
        file_menu.addAction(new_action)
        
        # Open Project
        open_action = QAction("📂 &Open Project", self)
        open_action.setShortcut("Ctrl+O")
        open_action.setStatusTip("Open existing hand gesture project")
        file_menu.addAction(open_action)
        
        file_menu.addSeparator()
        
        # Start counting
        start_action = QAction("▶️ &Start Counting", self)
        start_action.setShortcut("Ctrl+S")
        start_action.setStatusTip("Start finger counting")
        start_action.triggered.connect(self.start_counting)
        file_menu.addAction(start_action)
        
        # Stop counting
        stop_action = QAction("⏸️ S&top Counting", self)
        stop_action.setShortcut("Ctrl+T")
        stop_action.setStatusTip("Stop finger counting")
        stop_action.triggered.connect(self.stop_counting)
        file_menu.addAction(stop_action)
        
        file_menu.addSeparator()
        
        # Save image
        save_action = QAction("💾 &Save Image", self)
        save_action.setShortcut("Ctrl+I")
        save_action.setStatusTip("Save current camera image")
        save_action.triggered.connect(self.save_image)
        file_menu.addAction(save_action)
        
        # Take screenshot
        screenshot_action = QAction("📸 &Take Screenshot", self)
        screenshot_action.setShortcut("Ctrl+P")
        screenshot_action.setStatusTip("Take screenshot of current view")
        screenshot_action.triggered.connect(self.take_screenshot)
        file_menu.addAction(screenshot_action)
        
        # Export Data
        export_action = QAction("📤 E&xport Data", self)
        export_action.setShortcut("Ctrl+E")
        export_action.setStatusTip("Export gesture data")
        file_menu.addAction(export_action)
        
        file_menu.addSeparator()
        
        # Print
        print_action = QAction("🖨️ &Print", self)
        print_action.setShortcut("Ctrl+P")
        print_action.setStatusTip("Print current view")
        file_menu.addAction(print_action)
        
        file_menu.addSeparator()
        
        # Exit
        exit_action = QAction("🚪 E&xit", self)
        exit_action.setShortcut("Ctrl+Q")
        exit_action.setStatusTip("Exit the application")
        exit_action.triggered.connect(self.close_app)
        file_menu.addAction(exit_action)
        
        # ========== EDIT MENU ==========
        edit_menu = menubar.addMenu("&Edit")
        
        # Undo
        undo_action = QAction("↩️ &Undo", self)
        undo_action.setShortcut("Ctrl+Z")
        edit_menu.addAction(undo_action)
        
        # Redo
        redo_action = QAction("↪️ &Redo", self)
        redo_action.setShortcut("Ctrl+Y")
        edit_menu.addAction(redo_action)
        
        edit_menu.addSeparator()
        
        # Cut
        cut_action = QAction("✂️ Cu&t", self)
        cut_action.setShortcut("Ctrl+X")
        edit_menu.addAction(cut_action)
        
        # Copy
        copy_action = QAction("📋 &Copy", self)
        copy_action.setShortcut("Ctrl+C")
        edit_menu.addAction(copy_action)
        
        # Paste
        paste_action = QAction("📋 &Paste", self)
        paste_action.setShortcut("Ctrl+V")
        edit_menu.addAction(paste_action)
        
        # ========== VIEW MENU ==========
        view_menu = menubar.addMenu("&View")
        
        # Fullscreen toggle
        fullscreen_action = QAction("🖥️ &Fullscreen", self)
        fullscreen_action.setShortcut("F11")
        fullscreen_action.setCheckable(True)
        fullscreen_action.setStatusTip("Toggle fullscreen mode")
        fullscreen_action.triggered.connect(self.toggle_fullscreen)
        view_menu.addAction(fullscreen_action)
        
        view_menu.addSeparator()
        
        # Show/Hide camera
        self.show_camera_action = QAction("📷 &Camera View", self)
        self.show_camera_action.setShortcut("F1")
        self.show_camera_action.setCheckable(True)
        self.show_camera_action.setChecked(True)
        self.show_camera_action.setStatusTip("Show/Hide camera view")
        self.show_camera_action.triggered.connect(self.toggle_camera_view)
        view_menu.addAction(self.show_camera_action)
        
        # Show/Hide controls
        self.show_controls_action = QAction("🎮 &Control Panel", self)
        self.show_controls_action.setShortcut("F2")
        self.show_controls_action.setCheckable(True)
        self.show_controls_action.setChecked(True)
        self.show_controls_action.setStatusTip("Show/Hide control panel")
        self.show_controls_action.triggered.connect(self.toggle_controls)
        view_menu.addAction(self.show_controls_action)
        
        # Show/Hide statistics
        self.show_stats_action = QAction("📊 &Statistics", self)
        self.show_stats_action.setShortcut("F3")
        self.show_stats_action.setCheckable(True)
        self.show_stats_action.setChecked(True)
        self.show_stats_action.setStatusTip("Show/Hide statistics panel")
        self.show_stats_action.triggered.connect(self.toggle_statistics)
        view_menu.addAction(self.show_stats_action)
        
        # ========== TOOLS MENU ==========
        tools_menu = menubar.addMenu("&Tools")
        
        # Calibrate camera
        calibrate_action = QAction("⚙️ &Calibrate Camera", self)
        calibrate_action.setShortcut("Ctrl+Shift+C")
        calibrate_action.setStatusTip("Calibrate camera settings")
        tools_menu.addAction(calibrate_action)
        
        # Gesture training
        train_action = QAction("🎯 &Train Gestures", self)
        train_action.setShortcut("Ctrl+Shift+T")
        train_action.setStatusTip("Train custom gestures")
        tools_menu.addAction(train_action)
        
        # Settings
        settings_action = QAction("⚙️ &Settings", self)
        settings_action.setShortcut("Ctrl+,")
        settings_action.setStatusTip("Application settings")
        settings_menu = tools_menu.addMenu("⚙️ Settings")
        settings_menu.addAction(settings_action)
        
        # ========== HELP MENU ==========
        help_menu = menubar.addMenu("&Help")
        
        # User Guide
        guide_action = QAction("📘 &User Guide", self)
        guide_action.setShortcut("F1")
        guide_action.setStatusTip("Open user guide")
        help_menu.addAction(guide_action)
        
        # Keyboard shortcuts
        shortcuts_action = QAction("⌨️ &Keyboard Shortcuts", self)
        shortcuts_action.setShortcut("F12")
        shortcuts_action.setStatusTip("Show keyboard shortcuts")
        help_menu.addAction(shortcuts_action)
        
        help_menu.addSeparator()
        
        # Check for updates
        update_action = QAction("🔄 &Check for Updates", self)
        update_action.setStatusTip("Check for application updates")
        help_menu.addAction(update_action)
        
        help_menu.addSeparator()
        
        # About
        about_action = QAction("ℹ️ &About", self)
        about_action.setStatusTip("About this application")
        about_action.triggered.connect(self.show_about)
        help_menu.addAction(about_action)
        
        # Status bar message
        self.statusBar().showMessage("Ready - Application initialized successfully")

    def setup_toolbar(self):
        """Setup toolbar at the top"""
        toolbar = QToolBar("Main Toolbar")
        toolbar.setIconSize(QSize(16, 16))
        self.addToolBar(toolbar)
        
        # Start counting button
        start_tool = QAction("▶️", self)
        start_tool.setStatusTip("Start finger counting")
        start_tool.triggered.connect(self.start_counting)
        toolbar.addAction(start_tool)
        
        # Stop counting button
        stop_tool = QAction("⏸️", self)
        stop_tool.setStatusTip("Stop finger counting")
        stop_tool.triggered.connect(self.stop_counting)
        toolbar.addAction(stop_tool)
        
        toolbar.addSeparator()
        
        # Screenshot button
        screenshot_tool = QAction("📸", self)
        screenshot_tool.setStatusTip("Take screenshot")
        screenshot_tool.triggered.connect(self.take_screenshot)
        toolbar.addAction(screenshot_tool)
        
        # Save button
        save_tool = QAction("💾", self)
        save_tool.setStatusTip("Save image")
        save_tool.triggered.connect(self.save_image)
        toolbar.addAction(save_tool)
        
        toolbar.addSeparator()
        
        # Fullscreen button
        fullscreen_tool = QAction("🖥️", self)
        fullscreen_tool.setStatusTip("Toggle fullscreen")
        fullscreen_tool.triggered.connect(self.toggle_fullscreen)
        toolbar.addAction(fullscreen_tool)

    def setup_ui_organized(self):
        """Setup UI with organized layout (buttons top, camera bottom)"""
        # Create central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Main vertical layout
        main_layout = QVBoxLayout(central_widget)
        main_layout.setSpacing(10)
        main_layout.setContentsMargins(10, 10, 10, 10)
        
        # ========== TOP SECTION - CONTROLS & DISPLAY ==========
        top_section = QFrame()
        top_layout = QVBoxLayout(top_section)
        
        # Top row: Main controls
        controls_frame = QFrame()
        controls_layout = QHBoxLayout(controls_frame)
        controls_layout.setSpacing(10)
        
        # Control buttons (Top part)
        self.start_btn = QPushButton("▶️ START COUNTING")
        self.start_btn.setObjectName("startBtn")
        self.start_btn.clicked.connect(self.start_counting)
        self.start_btn.setToolTip("Start finger counting (Ctrl+S)")
        self.start_btn.setMinimumHeight(40)
        
        self.stop_btn = QPushButton("⏸️ STOP COUNTING")
        self.stop_btn.setObjectName("stopBtn")
        self.stop_btn.clicked.connect(self.stop_counting)
        self.stop_btn.setToolTip("Stop finger counting (Ctrl+T)")
        self.stop_btn.setMinimumHeight(40)
        self.stop_btn.setEnabled(False)
        
        self.screenshot_btn = QPushButton("📸 TAKE SCREENSHOT")
        self.screenshot_btn.setObjectName("screenshotBtn")
        self.screenshot_btn.clicked.connect(self.take_screenshot)
        self.screenshot_btn.setToolTip("Take screenshot (Ctrl+P)")
        self.screenshot_btn.setMinimumHeight(40)
        
        self.save_btn = QPushButton("💾 SAVE IMAGE")
        self.save_btn.setObjectName("saveBtn")
        self.save_btn.clicked.connect(self.save_image)
        self.save_btn.setToolTip("Save image (Ctrl+I)")
        self.save_btn.setMinimumHeight(40)
        
        self.fullscreen_btn = QPushButton("🖥️ TOGGLE FULLSCREEN")
        self.fullscreen_btn.clicked.connect(self.toggle_fullscreen)
        self.fullscreen_btn.setToolTip("Toggle fullscreen (F11)")
        self.fullscreen_btn.setMinimumHeight(40)
        
        self.exit_btn = QPushButton("🚪 EXIT")
        self.exit_btn.setObjectName("exitBtn")
        self.exit_btn.clicked.connect(self.close_app)
        self.exit_btn.setToolTip("Exit application (Ctrl+Q)")
        self.exit_btn.setMinimumHeight(40)
        
        # Add buttons to controls layout
        controls_layout.addWidget(self.start_btn)
        controls_layout.addWidget(self.stop_btn)
        controls_layout.addWidget(self.screenshot_btn)
        controls_layout.addWidget(self.save_btn)
        controls_layout.addWidget(self.fullscreen_btn)
        controls_layout.addWidget(self.exit_btn)
        
        # Middle row: Statistics and finger display
        stats_display_frame = QFrame()
        stats_display_layout = QHBoxLayout(stats_display_frame)
        
        # Left: Statistics
        stats_frame = QFrame()
        stats_layout = QVBoxLayout(stats_frame)
        
        stats_title = QLabel("📊 SYSTEM STATISTICS")
        stats_title.setStyleSheet("font-size: 14px; font-weight: bold; color: #89b4fa; margin-bottom: 5px;")
        
        self.stats_label = QLabel("Screenshots: 0\nSession Time: 00:00:00\nFrames Processed: 0")
        self.stats_label.setStyleSheet("""
            font-size: 12px;
            padding: 10px;
            background-color: #2d2d3d;
            border-radius: 6px;
            line-height: 1.5;
        """)
        
        stats_layout.addWidget(stats_title)
        stats_layout.addWidget(self.stats_label)
        
        # Middle: Finger count display
        count_frame = QFrame()
        count_layout = QVBoxLayout(count_frame)
        count_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        count_title = QLabel("🎯 FINGER COUNT")
        count_title.setStyleSheet("font-size: 14px; font-weight: bold; color: #a6e3a1;")
        
        self.finger_display = QLabel("0")
        self.finger_display.setStyleSheet("""
            QLabel {
                font-size: 64px;
                font-weight: bold;
                color: #a6e3a1;
                background-color: #2d2d3d;
                border-radius: 12px;
                padding: 30px;
                text-align: center;
                border: 3px solid #26a269;
                min-width: 150px;
                min-height: 150px;
            }
        """)
        self.finger_display.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        count_layout.addWidget(count_title)
        count_layout.addWidget(self.finger_display)
        
        # Right: Gesture display
        gesture_frame = QFrame()
        gesture_layout = QVBoxLayout(gesture_frame)
        
        gesture_title = QLabel("🤖 GESTURE DETECTED")
        gesture_title.setStyleSheet("font-size: 14px; font-weight: bold; color: #f9e2af;")
        
        self.gesture_display = QLabel("WAITING FOR INPUT...")
        self.gesture_display.setStyleSheet("""
            QLabel {
                font-size: 18px;
                font-weight: bold;
                color: #f9e2af;
                padding: 15px;
                background-color: #2d2d3d;
                border-radius: 8px;
                text-align: center;
                border: 2px solid #f5c211;
                min-height: 80px;
            }
        """)
        self.gesture_display.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        gesture_layout.addWidget(gesture_title)
        gesture_layout.addWidget(self.gesture_display)
        
        # Add to stats display layout
        stats_display_layout.addWidget(stats_frame, 30)
        stats_display_layout.addWidget(count_frame, 40)
        stats_display_layout.addWidget(gesture_frame, 30)
        
        # Add to top layout
        top_layout.addWidget(controls_frame)
        top_layout.addWidget(stats_display_frame)
        
        # ========== MIDDLE SECTION - FINGER STATES ==========
        middle_section = QFrame()
        middle_layout = QVBoxLayout(middle_section)
        
        # Finger states title
        fingers_title = QLabel("🖐️ FINGER STATUS INDICATORS")
        fingers_title.setStyleSheet("font-size: 14px; font-weight: bold; color: #89b4fa;")
        
        # Finger states grid
        fingers_grid = QGridLayout()
        fingers_grid.setSpacing(15)
        finger_names = ["THUMB", "INDEX", "MIDDLE", "RING", "PINKY"]
        finger_icons = ["👍", "☝️", "✌️", "🤟", "🖐️"]
        self.finger_labels = []
        
        for i, (name, icon) in enumerate(zip(finger_names, finger_icons)):
            # Create finger card
            finger_card = QFrame()
            finger_card.setStyleSheet("""
                QFrame {
                    background-color: #2d2d3d;
                    border-radius: 8px;
                    border: 1px solid #45475a;
                    padding: 10px;
                }
            """)
            
            finger_layout = QVBoxLayout(finger_card)
            finger_layout.setSpacing(5)
            
            # Finger icon and name
            name_label = QLabel(f"{icon} {name}")
            name_label.setStyleSheet("font-size: 12px; font-weight: bold; color: #cdd6f4; text-align: center;")
            
            # State indicator
            state_label = QLabel("NOT RAISED")
            state_label.setStyleSheet("""
                font-size: 14px;
                color: #f38ba8;
                padding: 8px;
                background-color: #313244;
                border-radius: 4px;
                text-align: center;
                font-weight: bold;
            """)
            state_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            
            finger_layout.addWidget(name_label)
            finger_layout.addWidget(state_label)
            
            # Add to grid
            fingers_grid.addWidget(finger_card, 0, i)
            self.finger_labels.append(state_label)
        
        # Message display
        self.message_label = QLabel("")
        self.message_label.setStyleSheet("""
            QLabel {
                font-size: 13px;
                color: #89b4fa;
                padding: 12px;
                background-color: #2d2d3d;
                border-radius: 8px;
                text-align: center;
                border: 1px solid #45475a;
                min-height: 50px;
            }
        """)
        self.message_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        middle_layout.addWidget(fingers_title)
        middle_layout.addLayout(fingers_grid)
        middle_layout.addWidget(self.message_label)
        
        # ========== BOTTOM SECTION - CAMERA VIEW ==========
        bottom_section = QFrame()
        bottom_layout = QVBoxLayout(bottom_section)
        
        # Camera header
        camera_header = QLabel("📸 LIVE CAMERA FEED - Position your hand here for counting")
        camera_header.setStyleSheet("""
            font-size: 16px;
            font-weight: bold;
            color: #89b4fa;
            padding: 10px;
            background-color: #2d2d3d;
            border-radius: 8px;
            text-align: center;
        """)
        
        # Camera container
        camera_container = QFrame()
        camera_container.setStyleSheet("""
            QFrame {
                background-color: #000000;
                border-radius: 10px;
                border: 3px solid #89b4fa;
            }
        """)
        camera_container_layout = QVBoxLayout(camera_container)
        camera_container_layout.setContentsMargins(5, 5, 5, 5)
        
        # Camera label (larger for better view)
        self.image_label = QLabel()
        self.image_label.setMinimumSize(640, 480)
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setStyleSheet("background-color: #000000;")
        
        camera_container_layout.addWidget(self.image_label)
        
        # Camera instructions
        camera_instructions = QLabel("💡 Tip: Keep your hand steady with fingers clearly visible in the camera view")
        camera_instructions.setStyleSheet("""
            font-size: 12px;
            color: #f9e2af;
            padding: 8px;
            font-style: italic;
            text-align: center;
        """)
        
        bottom_layout.addWidget(camera_header)
        bottom_layout.addWidget(camera_container)
        bottom_layout.addWidget(camera_instructions)
        
        # ========== ADD ALL SECTIONS ==========
        main_layout.addWidget(top_section, 40)     # 40% for controls and stats
        main_layout.addWidget(middle_section, 20)  # 20% for finger states
        main_layout.addWidget(bottom_section, 40)  # 40% for camera
        
        # Status indicator in status bar
        self.status_indicator = QLabel("🟢 SYSTEM READY")
        self.status_indicator.setStyleSheet("font-size: 11px; font-weight: bold; color: #a6e3a1;")
        self.statusBar().addPermanentWidget(self.status_indicator)
        
        # Session timer
        self.session_start = time.time()
        self.frames_processed = 0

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
            self.menuBar().setVisible(True)
            self.statusBar().setVisible(True)
            self.is_fullscreen = False
            self.statusBar().showMessage("Exited fullscreen mode")
        else:
            self.showFullScreen()
            self.menuBar().setVisible(True)
            self.statusBar().setVisible(True)
            self.is_fullscreen = True
            self.statusBar().showMessage("Entered fullscreen mode - Press F11 to exit")

    def toggle_camera_view(self):
        """Toggle camera view visibility"""
        visible = self.show_camera_action.isChecked()
        self.image_label.setVisible(visible)
        status = "shown" if visible else "hidden"
        self.statusBar().showMessage(f"Camera view {status}")

    def toggle_controls(self):
        """Toggle control panel visibility"""
        # Implementation would hide/show control elements
        visible = self.show_controls_action.isChecked()
        status = "shown" if visible else "hidden"
        self.statusBar().showMessage(f"Control panel {status}")

    def toggle_statistics(self):
        """Toggle statistics panel visibility"""
        visible = self.show_stats_action.isChecked()
        status = "shown" if visible else "hidden"
        self.statusBar().showMessage(f"Statistics panel {status}")

    def show_about(self):
        """Show about dialog"""
        about_text = """
        🤖 Advanced Hand Gesture Control System
        
        Version: 3.0
        Developed by: Hand Gesture Team
        
        Features:
        • Real-time finger counting with AI
        • Gesture recognition and classification
        • Camera feed with MediaPipe integration
        • Screenshot and save functionality
        • Comprehensive statistics tracking
        
        Layout:
        • Top: Control buttons and statistics
        • Middle: Finger status indicators
        • Bottom: Live camera feed
        
        Shortcuts:
        • Ctrl+S: Start counting
        • Ctrl+T: Stop counting
        • Ctrl+P: Take screenshot
        • Ctrl+I: Save image
        • F11: Toggle fullscreen
        • Space: Toggle start/stop
        • Ctrl+Q: Exit
        
        For support and documentation, please visit our website.
        """
        
        QMessageBox.about(self, "About Hand Gesture System", about_text)

    # -------------------- BUTTON FUNCTIONS --------------------
    def start_counting(self):
        """Enable finger counting"""
        self.counting_enabled = True
        self.status_indicator.setText("🟢 COUNTING ACTIVE")
        self.status_indicator.setStyleSheet("font-size: 11px; font-weight: bold; color: #a6e3a1;")
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.show_message("Finger counting STARTED", "success")
        self.statusBar().showMessage("Counting active - Show your hand to the camera")

    def stop_counting(self):
        """Disable finger counting"""
        self.counting_enabled = False
        self.status_indicator.setText("🔴 COUNTING PAUSED")
        self.status_indicator.setStyleSheet("font-size: 11px; font-weight: bold; color: #f38ba8;")
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.show_message("Finger counting STOPPED", "warning")
        self.statusBar().showMessage("Counting paused - Click Start to resume")

    def take_screenshot(self):
        """Take screenshot of current frame"""
        ret, frame = self.cap.read()
        if ret:
            # Flip for natural view
            frame = cv2.flip(frame, 1)
            
            # Add timestamp and info to image
            timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            cv2.putText(frame, f"HAND GESTURE SYSTEM - Screenshot", 
                       (10, 30), cv2.FONT_HERSHEY_DUPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(frame, f"Fingers: {self.finger_count} | Time: {timestamp}", 
                       (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            filename = f"screenshot_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
            cv2.imwrite(filename, frame)
            
            # Update statistics
            self.screenshot_count += 1
            
            # Show message
            self.show_message(f"📸 Screenshot saved!\nFile: {filename}", "success")
            self.statusBar().showMessage(f"Screenshot saved: {filename}")
            
            # Update stats label
            self.update_stats()
            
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
            cv2.putText(frame, f"Hand Gesture - Manual Save", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, f"Saved: {timestamp}", 
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            
            filename = f"gesture_save_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
            cv2.imwrite(filename, frame)
            
            # Show message
            self.show_message(f"💾 Image saved!\nFile: {filename}", "info")
            self.statusBar().showMessage(f"Image saved: {filename}")

    def close_app(self):
        """Cleanup and close application"""
        reply = QMessageBox.question(self, 'Exit Confirmation',
                                    'Are you sure you want to exit?\n\nUnsaved changes will be lost.',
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
            "success": "#a6e3a1",
            "warning": "#f9e2af",
            "error": "#f38ba8",
            "info": "#89b4fa"
        }
        color = colors.get(msg_type, "#89b4fa")
        
        self.message_label.setText(text)
        self.message_label.setStyleSheet(f"""
            QLabel {{
                font-size: 13px;
                color: {color};
                padding: 12px;
                background-color: #2d2d3d;
                border-radius: 8px;
                border: 2px solid {color};
                min-height: 50px;
            }}
        """)
        
        # Clear message after 3 seconds
        QTimer.singleShot(3000, lambda: self.message_label.setText(""))

    def update_stats(self):
        """Update statistics display"""
        session_time = int(time.time() - self.session_start)
        hours = session_time // 3600
        minutes = (session_time % 3600) // 60
        seconds = session_time % 60
        
        self.stats_label.setText(
            f"Screenshots: {self.screenshot_count}\n"
            f"Session Time: {hours:02d}:{minutes:02d}:{seconds:02d}\n"
            f"Frames Processed: {self.frames_processed}\n"
            f"Current Fingers: {self.finger_count}"
        )

    def on_screenshot_saved(self, filename):
        """Handle screenshot saved signal"""
        # Can be extended for additional functionality
        pass

    # -------------------- VIDEO PROCESSING --------------------
    def update_frame(self):
        """Process and display video frame"""
        ret, frame = self.cap.read()
        if not ret:
            self.show_message("⚠️ Camera error! Please check camera connection.", "error")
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
                    self.mp_draw.DrawingSpec(color=(0, 255, 0), thickness=3, circle_radius=3),
                    self.mp_draw.DrawingSpec(color=(0, 0, 255), thickness=3)
                )
                
                # Count fingers using fixed logic
                self.finger_count, self.finger_states = count_fingers(hand_landmarks)
                
                # Get gesture action
                gesture_action = gesture_logic(self.finger_count, self.finger_states)
                
                # Draw info on frame
                cv2.putText(frame, f"FINGERS: {self.finger_count}", (10, 40),
                           cv2.FONT_HERSHEY_DUPLEX, 1.2, (0, 255, 255), 3)
                cv2.putText(frame, f"GESTURE: {gesture_action.split(' - ')[0]}", (10, 85),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 100, 0), 2)
                cv2.putText(frame, f"STATUS: {'ACTIVE' if self.counting_enabled else 'PAUSED'}", 
                           (10, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 255, 100), 2)
                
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
        
        # Update finger state indicators
        for i, label in enumerate(self.finger_labels):
            if i < len(self.finger_states):
                state = self.finger_states[i]
                color = "#a6e3a1" if state else "#f38ba8"
                status = "RAISED" if state else "NOT RAISED"
                label.setText(status)
                label.setStyleSheet(f"""
                    font-size: 14px;
                    color: {color};
                    padding: 8px;
                    background-color: #313244;
                    border-radius: 4px;
                    text-align: center;
                    font-weight: bold;
                """)
        
        # Update statistics
        self.frames_processed += 1
        self.update_stats()
        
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
    
    # Set application icon (optional)
    # app.setWindowIcon(QIcon("icon.png"))
    
    window = HandGestureApp()
    window.show()
    
    # Cleanup on exit
    app.aboutToQuit.connect(window.close_app)
    
    sys.exit(app.exec())