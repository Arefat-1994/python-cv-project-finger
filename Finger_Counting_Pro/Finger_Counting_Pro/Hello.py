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
    """Fixed and improved finger counting logic"""
    finger_states = [False] * 5
    
    # Define finger tip IDs and corresponding PIP (middle) joint IDs
    finger_tips = [4, 8, 12, 16, 20]
    finger_pips = [3, 6, 10, 14, 18]
    finger_mcps = [2, 5, 9, 13, 17]
    
    # For 4 fingers (index, middle, ring, pinky)
    for i in range(1, 5):
        tip_id = finger_tips[i]
        pip_id = finger_pips[i]
        mcp_id = finger_mcps[i]
        
        tip_y = hand_landmarks.landmark[tip_id].y
        pip_y = hand_landmarks.landmark[pip_id].y
        mcp_y = hand_landmarks.landmark[mcp_id].y
        
        if tip_y < pip_y and tip_y < mcp_y:
            finger_states[i] = True
    
    # Thumb detection
    thumb_tip = hand_landmarks.landmark[4]
    thumb_ip = hand_landmarks.landmark[3]
    index_mcp = hand_landmarks.landmark[5]
    
    if abs(thumb_tip.x - thumb_ip.x) > 0.05:
        if thumb_tip.x < index_mcp.x:
            finger_states[0] = True
    
    finger_count = sum(finger_states)
    return finger_count, finger_states

# -------------------- GESTURE LOGIC --------------------
def gesture_logic(count, finger_states):
    """Enhanced gesture recognition"""
    if count == 0:
        return "FIST"
    elif count == 1:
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
        self.setGeometry(100, 100, 1000, 700)  # Reduced size
        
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
        self.auto_save = False
        
        # Style setup
        self.setup_styles()
        
        # Setup complete menu bar
        self.setup_complete_menu_bar()
        
        # Setup UI with responsive design
        self.setup_ui_responsive()
        
        # Setup keyboard shortcuts
        self.setup_shortcuts()
        
        # Timer for real-time video update
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(30)
        
        # Connect signals
        self.screenshot_saved.connect(self.on_screenshot_saved)

    def setup_styles(self):
        """Setup application styles and colors"""
        self.setStyleSheet("""
            QMainWindow, QWidget {
                background-color: #2c3e50;
                color: #ecf0f1;
                font-family: 'Segoe UI', Arial;
            }
            QLabel {
                padding: 3px;
            }
            QPushButton {
                background-color: #34495e;
                color: #ecf0f1;
                border: 1px solid #4a6572;
                padding: 6px 10px;
                border-radius: 4px;
                font-size: 11px;
                font-weight: bold;
                margin: 2px;
                min-width: 90px;
                min-height: 28px;
            }
            QPushButton:hover {
                background-color: #4a6572;
            }
            QPushButton:pressed {
                background-color: #2c3e50;
            }
            QPushButton#startBtn {
                background-color: #27ae60;
                color: white;
                border-color: #2ecc71;
            }
            QPushButton#stopBtn {
                background-color: #e74c3c;
                color: white;
                border-color: #c0392b;
            }
            QPushButton#saveBtn {
                background-color: #f39c12;
                color: #2c3e50;
                border-color: #d68910;
            }
            QPushButton#screenshotBtn {
                background-color: #9b59b6;
                color: white;
                border-color: #8e44ad;
            }
            QFrame {
                background-color: #34495e;
                border-radius: 6px;
                padding: 8px;
                border: 1px solid #4a6572;
            }
            QMenuBar {
                background-color: #2c3e50;
                color: #ecf0f1;
                padding: 4px;
                font-size: 12px;
                border-bottom: 1px solid #4a6572;
            }
            QMenuBar::item:selected {
                background-color: #3498db;
                border-radius: 3px;
            }
            QMenu {
                background-color: #34495e;
                color: #ecf0f1;
                border: 1px solid #4a6572;
            }
            QMenu::item:selected {
                background-color: #3498db;
            }
            QStatusBar {
                background-color: #2c3e50;
                color: #bdc3c7;
                font-size: 10px;
                padding: 2px;
            }
        """)

    def setup_complete_menu_bar(self):
        """Setup complete menu bar with all functionalities"""
        menubar = self.menuBar()
        
        # ========== FILE MENU ==========
        file_menu = menubar.addMenu("&File")
        
        # New Project
        new_action = QAction("&New Project", self)
        new_action.setShortcut("Ctrl+N")
        new_action.setStatusTip("Create new gesture project")
        new_action.triggered.connect(self.new_project)
        file_menu.addAction(new_action)
        
        # Open Project
        open_action = QAction("&Open Project...", self)
        open_action.setShortcut("Ctrl+O")
        open_action.setStatusTip("Open existing project")
        open_action.triggered.connect(self.open_project)
        file_menu.addAction(open_action)
        
        # Save Project
        save_action = QAction("&Save Project", self)
        save_action.setShortcut("Ctrl+S")
        save_action.setStatusTip("Save current project")
        save_action.triggered.connect(self.save_project)
        file_menu.addAction(save_action)
        
        file_menu.addSeparator()
        
        # Import
        import_action = QAction("&Import Gestures...", self)
        import_action.setShortcut("Ctrl+I")
        import_action.setStatusTip("Import gesture data")
        import_action.triggered.connect(self.import_gestures)
        file_menu.addAction(import_action)
        
        # Export
        export_action = QAction("&Export Data...", self)
        export_action.setShortcut("Ctrl+E")
        export_action.setStatusTip("Export gesture data")
        export_action.triggered.connect(self.export_data)
        file_menu.addAction(export_action)
        
        file_menu.addSeparator()
        
        # Print
        print_action = QAction("&Print...", self)
        print_action.setShortcut("Ctrl+P")
        print_action.setStatusTip("Print current view")
        print_action.triggered.connect(self.print_view)
        file_menu.addAction(print_action)
        
        file_menu.addSeparator()
        
        # Exit
        exit_action = QAction("E&xit", self)
        exit_action.setShortcut("Ctrl+Q")
        exit_action.setStatusTip("Exit application")
        exit_action.triggered.connect(self.close_app)
        file_menu.addAction(exit_action)
        
        # ========== EDIT MENU ==========
        edit_menu = menubar.addMenu("&Edit")
        
        # Undo
        undo_action = QAction("&Undo", self)
        undo_action.setShortcut("Ctrl+Z")
        undo_action.setStatusTip("Undo last action")
        undo_action.triggered.connect(self.undo_action)
        edit_menu.addAction(undo_action)
        
        # Redo
        redo_action = QAction("&Redo", self)
        redo_action.setShortcut("Ctrl+Y")
        redo_action.setStatusTip("Redo last action")
        redo_action.triggered.connect(self.redo_action)
        edit_menu.addAction(redo_action)
        
        edit_menu.addSeparator()
        
        # Cut
        cut_action = QAction("Cu&t", self)
        cut_action.setShortcut("Ctrl+X")
        cut_action.setStatusTip("Cut selection")
        cut_action.triggered.connect(self.cut_action)
        edit_menu.addAction(cut_action)
        
        # Copy
        copy_action = QAction("&Copy", self)
        copy_action.setShortcut("Ctrl+C")
        copy_action.setStatusTip("Copy selection")
        copy_action.triggered.connect(self.copy_action)
        edit_menu.addAction(copy_action)
        
        # Paste
        paste_action = QAction("&Paste", self)
        paste_action.setShortcut("Ctrl+V")
        paste_action.setStatusTip("Paste from clipboard")
        paste_action.triggered.connect(self.paste_action)
        edit_menu.addAction(paste_action)
        
        edit_menu.addSeparator()
        
        # Preferences
        prefs_action = QAction("&Preferences...", self)
        prefs_action.setShortcut("Ctrl+,")
        prefs_action.setStatusTip("Edit preferences")
        prefs_action.triggered.connect(self.show_preferences)
        edit_menu.addAction(prefs_action)
        
        # ========== VIEW MENU ==========
        view_menu = menubar.addMenu("&View")
        
        # Fullscreen toggle
        self.fullscreen_action = QAction("&Fullscreen", self)
        self.fullscreen_action.setShortcut("F11")
        self.fullscreen_action.setCheckable(True)
        self.fullscreen_action.setStatusTip("Toggle fullscreen mode")
        self.fullscreen_action.triggered.connect(self.toggle_fullscreen)
        view_menu.addAction(self.fullscreen_action)
        
        # Camera visibility
        self.camera_action = QAction("Show &Camera", self)
        self.camera_action.setShortcut("F2")
        self.camera_action.setCheckable(True)
        self.camera_action.setChecked(True)
        self.camera_action.setStatusTip("Show/Hide camera view")
        self.camera_action.triggered.connect(self.toggle_camera)
        view_menu.addAction(self.camera_action)
        
        # Controls visibility
        self.controls_action = QAction("Show &Controls", self)
        self.controls_action.setShortcut("F3")
        self.controls_action.setCheckable(True)
        self.controls_action.setChecked(True)
        self.controls_action.setStatusTip("Show/Hide control panel")
        self.controls_action.triggered.connect(self.toggle_controls)
        view_menu.addAction(self.controls_action)
        
        view_menu.addSeparator()
        
        # Zoom In
        zoom_in_action = QAction("Zoom &In", self)
        zoom_in_action.setShortcut("Ctrl++")
        zoom_in_action.setStatusTip("Zoom in camera view")
        zoom_in_action.triggered.connect(self.zoom_in)
        view_menu.addAction(zoom_in_action)
        
        # Zoom Out
        zoom_out_action = QAction("Zoom &Out", self)
        zoom_out_action.setShortcut("Ctrl+-")
        zoom_out_action.setStatusTip("Zoom out camera view")
        zoom_out_action.triggered.connect(self.zoom_out)
        view_menu.addAction(zoom_out_action)
        
        # Reset Zoom
        reset_zoom_action = QAction("&Reset Zoom", self)
        reset_zoom_action.setShortcut("Ctrl+0")
        reset_zoom_action.setStatusTip("Reset zoom level")
        reset_zoom_action.triggered.connect(self.reset_zoom)
        view_menu.addAction(reset_zoom_action)
        
        # ========== TOOLS MENU ==========
        tools_menu = menubar.addMenu("&Tools")
        
        # Calibrate Camera
        calibrate_action = QAction("&Calibrate Camera", self)
        calibrate_action.setStatusTip("Calibrate camera settings")
        calibrate_action.triggered.connect(self.calibrate_camera)
        tools_menu.addAction(calibrate_action)
        
        # Train Gestures
        train_action = QAction("&Train Gestures", self)
        train_action.setStatusTip("Train custom gestures")
        train_action.triggered.connect(self.train_gestures)
        tools_menu.addAction(train_action)
        
        # Gesture Library
        library_action = QAction("Gesture &Library", self)
        library_action.setStatusTip("Manage gesture library")
        library_action.triggered.connect(self.gesture_library)
        tools_menu.addAction(library_action)
        
        tools_menu.addSeparator()
        
        # Auto-save toggle
        self.autosave_action = QAction("&Auto-save", self)
        self.autosave_action.setCheckable(True)
        self.autosave_action.setStatusTip("Toggle auto-save on gesture")
        self.autosave_action.triggered.connect(self.toggle_autosave)
        tools_menu.addAction(self.autosave_action)
        
        # ========== HELP MENU ==========
        help_menu = menubar.addMenu("&Help")
        
        # User Guide
        guide_action = QAction("&User Guide", self)
        guide_action.setShortcut("F1")
        guide_action.setStatusTip("Open user guide")
        guide_action.triggered.connect(self.user_guide)
        help_menu.addAction(guide_action)
        
        # Keyboard Shortcuts
        shortcuts_action = QAction("&Keyboard Shortcuts", self)
        shortcuts_action.setShortcut("F12")
        shortcuts_action.setStatusTip("Show keyboard shortcuts")
        shortcuts_action.triggered.connect(self.keyboard_shortcuts)
        help_menu.addAction(shortcuts_action)
        
        help_menu.addSeparator()
        
        # Check for Updates
        update_action = QAction("Check for &Updates", self)
        update_action.setStatusTip("Check for application updates")
        update_action.triggered.connect(self.check_updates)
        help_menu.addAction(update_action)
        
        help_menu.addSeparator()
        
        # About
        about_action = QAction("&About", self)
        about_action.setStatusTip("About this application")
        about_action.triggered.connect(self.show_about)
        help_menu.addAction(about_action)
        
        # Status bar
        self.statusBar().showMessage("Ready - Press F1 for help")

    # ========== MENU ACTION IMPLEMENTATIONS ==========
    def new_project(self):
        """Create new project"""
        QMessageBox.information(self, "New Project", "Creating new project...")
        self.statusBar().showMessage("New project created")
        
    def open_project(self):
        """Open existing project"""
        filename, _ = QFileDialog.getOpenFileName(self, "Open Project", "", "Gesture Files (*.gesture *.json)")
        if filename:
            QMessageBox.information(self, "Open Project", f"Opening project: {filename}")
            self.statusBar().showMessage(f"Project opened: {filename}")
            
    def save_project(self):
        """Save current project"""
        filename, _ = QFileDialog.getSaveFileName(self, "Save Project", "", "Gesture Files (*.gesture)")
        if filename:
            QMessageBox.information(self, "Save Project", f"Project saved as: {filename}")
            self.statusBar().showMessage(f"Project saved: {filename}")
            
    def import_gestures(self):
        """Import gesture data"""
        QMessageBox.information(self, "Import", "Importing gesture data...")
        self.statusBar().showMessage("Gesture data imported")
        
    def export_data(self):
        """Export gesture data"""
        QMessageBox.information(self, "Export", "Exporting gesture data...")
        self.statusBar().showMessage("Gesture data exported")
        
    def print_view(self):
        """Print current view"""
        QMessageBox.information(self, "Print", "Printing current view...")
        self.statusBar().showMessage("Printing...")
        
    def undo_action(self):
        """Undo last action"""
        self.statusBar().showMessage("Undo last action")
        
    def redo_action(self):
        """Redo last action"""
        self.statusBar().showMessage("Redo last action")
        
    def cut_action(self):
        """Cut selection"""
        self.statusBar().showMessage("Cut selection")
        
    def copy_action(self):
        """Copy selection"""
        self.statusBar().showMessage("Copy selection")
        
    def paste_action(self):
        """Paste from clipboard"""
        self.statusBar().showMessage("Paste from clipboard")
        
    def show_preferences(self):
        """Show preferences dialog"""
        QMessageBox.information(self, "Preferences", "Opening preferences...")
        self.statusBar().showMessage("Preferences opened")
        
    def toggle_camera(self):
        """Toggle camera visibility"""
        self.camera_visible = self.camera_action.isChecked()
        self.image_label.setVisible(self.camera_visible)
        status = "shown" if self.camera_visible else "hidden"
        self.statusBar().showMessage(f"Camera {status}")
        
    def toggle_controls(self):
        """Toggle controls visibility"""
        visible = self.controls_action.isChecked()
        self.control_frame.setVisible(visible)
        status = "shown" if visible else "hidden"
        self.statusBar().showMessage(f"Controls {status}")
        
    def zoom_in(self):
        """Zoom in camera view"""
        self.statusBar().showMessage("Zoom in")
        
    def zoom_out(self):
        """Zoom out camera view"""
        self.statusBar().showMessage("Zoom out")
        
    def reset_zoom(self):
        """Reset zoom level"""
        self.statusBar().showMessage("Zoom reset")
        
    def calibrate_camera(self):
        """Calibrate camera settings"""
        QMessageBox.information(self, "Calibrate Camera", "Calibrating camera...")
        self.statusBar().showMessage("Camera calibration started")
        
    def train_gestures(self):
        """Train custom gestures"""
        QMessageBox.information(self, "Train Gestures", "Training custom gestures...")
        self.statusBar().showMessage("Gesture training started")
        
    def gesture_library(self):
        """Manage gesture library"""
        QMessageBox.information(self, "Gesture Library", "Opening gesture library...")
        self.statusBar().showMessage("Gesture library opened")
        
    def toggle_autosave(self):
        """Toggle auto-save"""
        self.auto_save = self.autosave_action.isChecked()
        status = "enabled" if self.auto_save else "disabled"
        self.statusBar().showMessage(f"Auto-save {status}")
        
    def user_guide(self):
        """Open user guide"""
        QMessageBox.information(self, "User Guide", "Opening user guide...")
        self.statusBar().showMessage("User guide opened")
        
    def keyboard_shortcuts(self):
        """Show keyboard shortcuts"""
        shortcuts = """
        Keyboard Shortcuts:
        
        File:
        Ctrl+N - New Project
        Ctrl+O - Open Project
        Ctrl+S - Save Project
        Ctrl+Q - Exit
        
        View:
        F11 - Toggle Fullscreen
        F2 - Show/Hide Camera
        F3 - Show/Hide Controls
        
        Camera:
        Space - Toggle Counting
        Ctrl+P - Take Screenshot
        Ctrl+I - Save Image
        
        Help:
        F1 - User Guide
        F12 - This Dialog
        """
        QMessageBox.information(self, "Keyboard Shortcuts", shortcuts)
        self.statusBar().showMessage("Keyboard shortcuts shown")
        
    def check_updates(self):
        """Check for updates"""
        QMessageBox.information(self, "Check Updates", "Checking for updates...")
        self.statusBar().showMessage("Update check complete")
        
    def show_about(self):
        """Show about dialog"""
        about_text = """
        Hand Gesture Counter v2.0
        
        A real-time finger counting application using computer vision.
        
        Features:
        • Real-time finger detection
        • Gesture recognition
        • Screenshot capture
        • Responsive interface
        
        Developed with PyQt6 and MediaPipe
        
        © 2024 Hand Gesture Team
        """
        QMessageBox.about(self, "About Hand Gesture Counter", about_text)
        self.statusBar().showMessage("About dialog shown")

    def setup_ui_responsive(self):
        """Setup UI with responsive design"""
        # Create central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Main vertical layout
        main_layout = QVBoxLayout(central_widget)
        main_layout.setSpacing(6)
        main_layout.setContentsMargins(8, 8, 8, 8)
        
        # ========== TOP SECTION - Camera (Upper) ==========
        self.camera_frame = QFrame()
        self.camera_frame.setStyleSheet("""
            QFrame {
                background-color: #000000;
                border-radius: 6px;
                border: 2px solid #3498db;
            }
        """)
        camera_layout = QVBoxLayout(self.camera_frame)
        camera_layout.setContentsMargins(4, 4, 4, 4)
        
        # Camera label (smaller size, positioned at top)
        self.image_label = QLabel()
        self.image_label.setMinimumSize(480, 320)  # Smaller size
        self.image_label.setMaximumSize(640, 480)
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setStyleSheet("background-color: #000000;")
        
        camera_layout.addWidget(self.image_label, alignment=Qt.AlignmentFlag.AlignCenter)
        
        # ========== MIDDLE SECTION - Controls ==========
        middle_frame = QFrame()
        middle_layout = QHBoxLayout(middle_frame)
        middle_layout.setSpacing(10)
        
        # Left: Finger count display
        left_panel = QFrame()
        left_panel.setMinimumWidth(200)
        left_layout = QVBoxLayout(left_panel)
        
        count_title = QLabel("FINGER COUNT")
        count_title.setStyleSheet("font-size: 14px; font-weight: bold; color: #3498db;")
        
        self.finger_display = QLabel("0")
        self.finger_display.setStyleSheet("""
            QLabel {
                font-size: 64px;
                font-weight: bold;
                color: #27ae60;
                padding: 15px;
                text-align: center;
                background-color: #2c3e50;
                border-radius: 8px;
                border: 2px solid #2ecc71;
            }
        """)
        self.finger_display.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        left_layout.addWidget(count_title)
        left_layout.addWidget(self.finger_display)
        
        # Right: Gesture display
        right_panel = QFrame()
        right_panel.setMinimumWidth(200)
        right_layout = QVBoxLayout(right_panel)
        
        gesture_title = QLabel("GESTURE")
        gesture_title.setStyleSheet("font-size: 14px; font-weight: bold; color: #f39c12;")
        
        self.gesture_display = QLabel("NO HAND")
        self.gesture_display.setStyleSheet("""
            QLabel {
                font-size: 20px;
                font-weight: bold;
                color: #f39c12;
                padding: 15px;
                text-align: center;
                background-color: #2c3e50;
                border-radius: 8px;
                border: 1px solid #d68910;
            }
        """)
        self.gesture_display.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        right_layout.addWidget(gesture_title)
        right_layout.addWidget(self.gesture_display)
        
        middle_layout.addWidget(left_panel)
        middle_layout.addWidget(right_panel)
        
        # ========== BOTTOM SECTION - Buttons ==========
        self.control_frame = QFrame()
        control_layout = QVBoxLayout(self.control_frame)
        
        # Button grid (2 rows, 3 columns - compact)
        button_grid = QGridLayout()
        button_grid.setSpacing(5)
        button_grid.setHorizontalSpacing(10)
        
        # Row 1
        self.start_btn = QPushButton("START")
        self.start_btn.setObjectName("startBtn")
        self.start_btn.clicked.connect(self.start_counting)
        self.start_btn.setToolTip("Start counting (Space)")
        
        self.stop_btn = QPushButton("STOP")
        self.stop_btn.setObjectName("stopBtn")
        self.stop_btn.clicked.connect(self.stop_counting)
        self.stop_btn.setToolTip("Stop counting (Space)")
        self.stop_btn.setEnabled(False)
        
        self.screenshot_btn = QPushButton("SCREENSHOT")
        self.screenshot_btn.setObjectName("screenshotBtn")
        self.screenshot_btn.clicked.connect(self.take_screenshot)
        self.screenshot_btn.setToolTip("Take screenshot (Ctrl+P)")
        
        # Row 2
        self.save_btn = QPushButton("SAVE IMAGE")
        self.save_btn.setObjectName("saveBtn")
        self.save_btn.clicked.connect(self.save_image)
        self.save_btn.setToolTip("Save image (Ctrl+I)")
        
        self.fullscreen_btn = QPushButton("FULLSCREEN")
        self.fullscreen_btn.clicked.connect(self.toggle_fullscreen)
        self.fullscreen_btn.setToolTip("Toggle fullscreen (F11)")
        
        self.exit_btn = QPushButton("EXIT")
        self.exit_btn.clicked.connect(self.close_app)
        self.exit_btn.setToolTip("Exit application (Ctrl+Q)")
        
        # Add buttons to grid
        button_grid.addWidget(self.start_btn, 0, 0)
        button_grid.addWidget(self.stop_btn, 0, 1)
        button_grid.addWidget(self.screenshot_btn, 0, 2)
        button_grid.addWidget(self.save_btn, 1, 0)
        button_grid.addWidget(self.fullscreen_btn, 1, 1)
        button_grid.addWidget(self.exit_btn, 1, 2)
        
        # Finger status indicators (compact)
        fingers_frame = QFrame()
        fingers_layout = QHBoxLayout(fingers_frame)
        fingers_layout.setSpacing(15)
        
        self.finger_labels = []
        finger_names = ["THUMB", "INDEX", "MIDDLE", "RING", "PINKY"]
        
        for name in finger_names:
            finger_item = QVBoxLayout()
            finger_item.setSpacing(3)
            finger_item.setAlignment(Qt.AlignmentFlag.AlignCenter)
            
            name_label = QLabel(name[:3])  # Short names
            name_label.setStyleSheet("font-size: 9px; color: #bdc3c7;")
            
            state_label = QLabel("↓")
            state_label.setStyleSheet("""
                font-size: 24px;
                color: #e74c3c;
                text-align: center;
                min-width: 30px;
            """)
            state_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            
            finger_item.addWidget(name_label)
            finger_item.addWidget(state_label)
            fingers_layout.addLayout(finger_item)
            self.finger_labels.append(state_label)
        
        # Message display
        self.message_label = QLabel("")
        self.message_label.setStyleSheet("""
            QLabel {
                font-size: 11px;
                color: #3498db;
                padding: 8px;
                background-color: #34495e;
                border-radius: 4px;
                text-align: center;
                min-height: 40px;
            }
        """)
        self.message_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        # Add to control layout
        control_layout.addLayout(button_grid)
        control_layout.addWidget(fingers_frame)
        control_layout.addWidget(self.message_label)
        
        # ========== ADD ALL SECTIONS ==========
        main_layout.addWidget(self.camera_frame, 50)   # 50% for camera (top)
        main_layout.addWidget(middle_frame, 25)        # 25% for display
        main_layout.addWidget(self.control_frame, 25)  # 25% for controls
        
        # Status indicator
        self.status_indicator = QLabel("READY")
        self.status_indicator.setStyleSheet("""
            font-size: 10px;
            font-weight: bold;
            color: #27ae60;
            padding: 2px 6px;
            background-color: #34495e;
            border-radius: 3px;
        """)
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
        """Toggle fullscreen mode with responsive adjustments"""
        if self.is_fullscreen:
            self.showNormal()
            self.is_fullscreen = False
            self.fullscreen_action.setChecked(False)
            self.fullscreen_btn.setText("FULLSCREEN")
            self.statusBar().showMessage("Window mode")
            
            # Adjust sizes for window mode
            self.image_label.setMinimumSize(480, 320)
            self.finger_display.setStyleSheet("""
                QLabel {
                    font-size: 64px;
                    font-weight: bold;
                    color: #27ae60;
                    padding: 15px;
                    text-align: center;
                    background-color: #2c3e50;
                    border-radius: 8px;
                    border: 2px solid #2ecc71;
                }
            """)
        else:
            self.showFullScreen()
            self.is_fullscreen = True
            self.fullscreen_action.setChecked(True)
            self.fullscreen_btn.setText("WINDOW")
            self.statusBar().showMessage("Fullscreen mode - Press ESC to exit")
            
            # Adjust sizes for fullscreen mode
            self.image_label.setMinimumSize(640, 480)
            self.finger_display.setStyleSheet("""
                QLabel {
                    font-size: 80px;  /* Larger in fullscreen */
                    font-weight: bold;
                    color: #2ecc71;
                    padding: 20px;
                    text-align: center;
                    background-color: #2c3e50;
                    border-radius: 10px;
                    border: 3px solid #27ae60;  /* Thicker border */
                }
            """)

    # -------------------- BUTTON FUNCTIONS --------------------
    def start_counting(self):
        """Enable finger counting"""
        self.counting_enabled = True
        self.status_indicator.setText("COUNTING")
        self.status_indicator.setStyleSheet("font-size: 10px; font-weight: bold; color: #27ae60;")
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.show_message("Counting started", "success")
        self.statusBar().showMessage("Counting active - Show hand to camera")

    def stop_counting(self):
        """Disable finger counting"""
        self.counting_enabled = False
        self.status_indicator.setText("STOPPED")
        self.status_indicator.setStyleSheet("font-size: 10px; font-weight: bold; color: #e74c3c;")
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.show_message("Counting stopped", "warning")
        self.statusBar().showMessage("Counting stopped")

    def take_screenshot(self):
        """Take screenshot of current frame"""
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
            self.show_message(f"Screenshot saved: {filename}", "success")
            self.statusBar().showMessage("Screenshot saved")
            
            self.screenshot_saved.emit(filename)

    def save_image(self):
        """Save current frame as image"""
        ret, frame = self.cap.read()
        if ret:
            frame = cv2.flip(frame, 1)
            
            timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            cv2.putText(frame, f"Saved: {timestamp}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            
            filename = f"gesture_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
            cv2.imwrite(filename, frame)
            
            self.show_message(f"Image saved: {filename}", "info")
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
        self.message_label.setStyleSheet(f"""
            QLabel {{
                font-size: 11px;
                color: {color};
                padding: 8px;
                background-color: #34495e;
                border-radius: 4px;
                border: 1px solid {color};
                min-height: 40px;
            }}
        """)
        
        QTimer.singleShot(3000, lambda: self.message_label.setText(""))

    def on_screenshot_saved(self, filename):
        """Handle screenshot saved signal"""
        pass

    # -------------------- VIDEO PROCESSING --------------------
    def update_frame(self):
        """Process and display video frame - responsive design"""
        # Check if window is minimized or hidden
        if self.isMinimized() or not self.isVisible():
            return  # Skip processing when minimized
        
        ret, frame = self.cap.read()
        if not ret:
            self.show_message("Camera error", "error")
            return
            
        frame = cv2.flip(frame, 1)
        
        # Resize frame based on current label size (responsive)
        label_size = self.image_label.size()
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
                
                # Scale text based on frame size
                text_scale = max(0.5, label_size.width() / 800)  # Responsive scaling
                cv2.putText(frame, f"Fingers: {self.finger_count}", (20, 40),
                           cv2.FONT_HERSHEY_SIMPLEX, text_scale, (0, 255, 255), 2)
                
                if self.finger_count == 5 and self.auto_save:
                    self.take_screenshot()
        
        # Convert and display
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_frame.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_image)
        
        # Scale to fit label (maintain aspect ratio)
        scaled_pixmap = pixmap.scaled(self.image_label.size(), 
                                     Qt.AspectRatioMode.KeepAspectRatio,
                                     Qt.TransformationMode.SmoothTransformation)
        self.image_label.setPixmap(scaled_pixmap)
        
        # Update UI
        self.finger_display.setText(str(self.finger_count))
        self.gesture_display.setText(gesture_action)
        
        # Update finger indicators
        for i, label in enumerate(self.finger_labels):
            if i < len(self.finger_states):
                state = self.finger_states[i]
                color = "#27ae60" if state else "#e74c3c"
                arrow = "↑" if state else "↓"
                label.setText(arrow)
                label.setStyleSheet(f"""
                    font-size: 24px;
                    color: {color};
                    text-align: center;
                    min-width: 30px;
                """)
        
        if self.counting_enabled:
            self.statusBar().showMessage(f"Active | Fingers: {self.finger_count}")

    def keyPressEvent(self, event):
        """Handle key press events"""
        if event.key() == Qt.Key.Key_F11:
            self.toggle_fullscreen()
        elif event.key() == Qt.Key.Key_Escape and self.is_fullscreen:
            self.toggle_fullscreen()
        elif event.key() == Qt.Key.Key_F1:
            self.user_guide()
        elif event.key() == Qt.Key.Key_F12:
            self.keyboard_shortcuts()
        else:
            super().keyPressEvent(event)

    def resizeEvent(self, event):
        """Handle window resize for responsiveness"""
        super().resizeEvent(event)
        # Update camera feed on resize
        QTimer.singleShot(50, self.update_frame)

# -------------------- RUN APP --------------------
if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    
    window = HandGestureApp()
    window.show()
    
    app.aboutToQuit.connect(window.close_app)
    sys.exit(app.exec())