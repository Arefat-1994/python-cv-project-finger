import cv2
import mediapipe as mp
import datetime
import time
import numpy as np
from collections import deque
import threading
import json
import os
from dataclasses import dataclass
from typing import List, Tuple, Optional
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk

# ==================== CONFIGURATION CLASSES ====================
@dataclass
class AppConfig:
    """Configuration for the application"""
    SAVE_DIR: str = "hand_gesture_captures"
    MAX_HISTORY: int = 50
    UI_REFRESH_RATE: int = 30  # ms
    GESTURE_HOLD_TIME: float = 1.0  # seconds
    FPS_SMOOTHING: int = 10

class GestureDatabase:
    """Database for storing and recognizing gestures"""
    def __init__(self):
        self.gestures = {
            0: "Fist/Closed",
            1: "Pointing",
            2: "Peace/Victory",
            3: "Three",
            4: "Four",
            5: "Open Hand",
        }
        self.custom_gestures = {}
    
    def add_custom_gesture(self, name: str, finger_pattern: List[int]):
        """Add a custom gesture pattern"""
        gesture_id = len(self.gestures) + len(self.custom_gestures)
        self.custom_gestures[gesture_id] = {
            "name": name,
            "pattern": finger_pattern
        }
        return gesture_id

# ==================== ENHANCED HAND DETECTOR ====================
class AdvancedHandDetector:
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.mp_draw = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
    def detect_hands(self, image):
        """Detect hands and return processed results"""
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        rgb_image.flags.writeable = False
        results = self.hands.process(rgb_image)
        rgb_image.flags.writeable = True
        
        return results

# ==================== ADVANCED FINGER COUNTER ====================
class AdvancedFingerCounter:
    def __init__(self):
        self.finger_tips = [4, 8, 12, 16, 20]  # Thumb to Pinky
        self.finger_pips = [3, 6, 10, 14, 18]  # Middle joints
        self.finger_mcps = [2, 5, 9, 13, 17]   # Base joints
        
        # For gesture recognition
        self.gesture_history = deque(maxlen=10)
        self.current_gesture = None
        self.gesture_start_time = None
        self.gesture_db = GestureDatabase()
        
    def calculate_finger_angles(self, landmarks, hand_orientation="right"):
        """Calculate angles between finger joints for more accurate detection"""
        finger_states = []
        
        for tip, pip, mcp in zip(self.finger_tips, self.finger_pips, self.finger_mcps):
            # Get coordinates
            tip_pt = landmarks[tip]
            pip_pt = landmarks[pip]
            mcp_pt = landmarks[mcp]
            
            # Calculate vectors
            v1 = np.array([pip_pt.x - mcp_pt.x, pip_pt.y - mcp_pt.y])
            v2 = np.array([tip_pt.x - pip_pt.x, tip_pt.y - pip_pt.y])
            
            # Calculate angle
            dot_product = np.dot(v1, v2)
            norm_product = np.linalg.norm(v1) * np.linalg.norm(v2)
            
            if norm_product > 0:
                angle = np.arccos(dot_product / norm_product)
                finger_states.append(angle < np.pi / 2)  # Bent if angle > 90 degrees
            else:
                # Fallback to y-coordinate comparison
                finger_states.append(tip_pt.y < pip_pt.y)
        
        return finger_states
    
    def count_fingers_advanced(self, landmarks, hand_orientation="right"):
        """Advanced finger counting with angle-based detection"""
        finger_states = self.calculate_finger_angles(landmarks, hand_orientation)
        
        # Special handling for thumb
        thumb_tip = landmarks[4]
        thumb_ip = landmarks[3]
        index_mcp = landmarks[5]
        
        # Check thumb based on hand orientation
        if hand_orientation == "right":
            thumb_extended = thumb_tip.x < thumb_ip.x
        else:
            thumb_extended = thumb_tip.x > thumb_ip.x
        
        # Update thumb state
        finger_states[0] = thumb_extended
        
        # Count extended fingers
        count = sum(finger_states)
        
        # Determine gesture
        gesture_id = self.identify_gesture(finger_states)
        
        return count, finger_states, gesture_id
    
    def identify_gesture(self, finger_states):
        """Identify specific gestures from finger states"""
        pattern = tuple(finger_states)
        
        # Match with known gestures
        gestures = {
            (False, False, False, False, False): 0,  # Fist
            (True, True, False, False, False): 1,    # Pointing
            (True, True, True, False, False): 2,     # Peace/Victory
            (True, True, True, True, False): 3,      # Three
            (True, True, True, True, True): 5,       # Open Hand
        }
        
        return gestures.get(pattern, 4)  # Default to count-based

# ==================== ENHANCED UI RENDERER ====================
class UIRenderer:
    def __init__(self):
        self.colors = {
            'primary': (0, 200, 255),      # Cyan
            'secondary': (255, 100, 0),    # Orange
            'success': (0, 255, 150),      # Green
            'warning': (255, 255, 0),      # Yellow
            'danger': (255, 50, 50),       # Red
            'info': (200, 0, 255),         # Purple
            'text': (255, 255, 255),       # White
            'bg_dark': (30, 30, 40),       # Dark background
            'bg_light': (50, 50, 60),      # Light background
        }
        
        self.animations = {
            'pulse': 0,
            'highlight': False,
            'highlight_time': 0
        }
        
    def draw_hand_landmarks(self, image, hand_landmarks, finger_states=None):
        """Draw hand landmarks with enhanced styling"""
        # Draw connections with gradient colors
        for connection in mp.solutions.hands.HAND_CONNECTIONS:
            start_idx = connection[0]
            end_idx = connection[1]
            
            start_point = hand_landmarks.landmark[start_idx]
            end_point = hand_landmarks.landmark[end_idx]
            
            # Convert normalized coordinates to pixel coordinates
            h, w, _ = image.shape
            start_px = (int(start_point.x * w), int(start_point.y * h))
            end_px = (int(end_point.x * w), int(end_point.y * h))
            
            # Color based on finger state
            if finger_states:
                finger_idx = self.get_finger_index(start_idx)
                if finger_idx is not None and finger_states[finger_idx]:
                    color = self.colors['success']
                else:
                    color = self.colors['primary']
            else:
                color = self.colors['primary']
            
            # Draw thicker line for better visibility
            cv2.line(image, start_px, end_px, color, 3)
        
        # Draw landmarks with different styles
        for idx, landmark in enumerate(hand_landmarks.landmark):
            x = int(landmark.x * w)
            y = int(landmark.y * h)
            
            # Different styles for different landmark types
            if idx in [0]:  # Wrist
                cv2.circle(image, (x, y), 8, self.colors['warning'], -1)
            elif idx in [4, 8, 12, 16, 20]:  # Finger tips
                cv2.circle(image, (x, y), 6, self.colors['success'], -1)
            elif idx in [3, 6, 10, 14, 18]:  # PIP joints
                cv2.circle(image, (x, y), 5, self.colors['info'], -1)
            else:  # Other joints
                cv2.circle(image, (x, y), 4, self.colors['primary'], -1)
    
    def get_finger_index(self, landmark_idx):
        """Map landmark index to finger index"""
        finger_mapping = {
            4: 0,  # Thumb
            8: 1,  # Index
            12: 2, # Middle
            16: 3, # Ring
            20: 4  # Pinky
        }
        return finger_mapping.get(landmark_idx)
    
    def draw_control_panel(self, image, controls):
        """Draw interactive control panel on screen"""
        h, w, _ = image.shape
        
        # Draw semi-transparent background
        overlay = image.copy()
        cv2.rectangle(overlay, (w-250, 0), (w, h), self.colors['bg_dark'], -1)
        cv2.addWeighted(overlay, 0.7, image, 0.3, 0, image)
        
        # Draw control panel title
        cv2.putText(image, "CONTROL PANEL", (w-240, 30), 
                   cv2.FONT_HERSHEY_DUPLEX, 0.8, self.colors['text'], 2)
        
        # Draw control buttons
        buttons = [
            ("[S] Save Image", controls.get('save_enabled', True)),
            ("[C] Continuous Save", controls.get('continuous_save', False)),
            ("[G] Gesture Mode", controls.get('gesture_mode', False)),
            ("[R] Reset Count", controls.get('reset_enabled', True)),
            ("[P] Pause/Resume", controls.get('paused', False)),
            ("[Q] Quit", True)
        ]
        
        for i, (text, enabled) in enumerate(buttons):
            y_pos = 70 + i * 40
            color = self.colors['success'] if enabled else self.colors['danger']
            
            # Draw button background
            cv2.rectangle(image, (w-245, y_pos-25), (w-5, y_pos+5), 
                         self.colors['bg_light'], -1)
            
            # Draw button text
            cv2.putText(image, text, (w-240, y_pos), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    def draw_stats_panel(self, image, stats):
        """Draw statistics panel"""
        h, w, _ = image.shape
        
        # Draw semi-transparent background
        overlay = image.copy()
        cv2.rectangle(overlay, (0, 0), (300, 150), self.colors['bg_dark'], -1)
        cv2.addWeighted(overlay, 0.7, image, 0.3, 0, image)
        
        # Draw stats
        cv2.putText(image, "SYSTEM STATS", (10, 30), 
                   cv2.FONT_HERSHEY_DUPLEX, 0.8, self.colors['text'], 2)
        
        stats_text = [
            f"FPS: {stats.get('fps', 0):.1f}",
            f"Hands: {stats.get('hand_count', 0)}",
            f"Frames: {stats.get('frame_count', 0)}",
            f"Saved: {stats.get('saved_count', 0)}",
            f"Memory: {stats.get('memory_usage', 0):.1f} MB",
        ]
        
        for i, text in enumerate(stats_text):
            cv2.putText(image, text, (15, 60 + i*20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.colors['secondary'], 1)
    
    def draw_finger_display(self, image, count, finger_states, gesture_name):
        """Draw animated finger count display"""
        h, w, _ = image.shape
        
        # Draw count circle with animation
        center_x = w // 2
        center_y = 80
        
        # Pulsing animation
        pulse_radius = 60 + int(5 * np.sin(self.animations['pulse']))
        self.animations['pulse'] += 0.1
        
        # Draw outer circle
        cv2.circle(image, (center_x, center_y), pulse_radius, 
                  self.colors['primary'], 3)
        
        # Draw inner circle
        cv2.circle(image, (center_x, center_y), 50, 
                  self.colors['bg_dark'], -1)
        
        # Draw count number
        count_color = self.colors['success'] if count > 0 else self.colors['warning']
        cv2.putText(image, str(count), (center_x-25, center_y+20), 
                   cv2.FONT_HERSHEY_DUPLEX, 2, count_color, 4)
        
        # Draw gesture name
        cv2.putText(image, gesture_name, (center_x-100, center_y+70), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, self.colors['info'], 2)
        
        # Draw finger status indicators
        finger_names = ["Thumb", "Index", "Middle", "Ring", "Pinky"]
        for i, (state, name) in enumerate(zip(finger_states, finger_names)):
            x_pos = 20
            y_pos = h - 150 + i * 30
            
            color = self.colors['success'] if state else self.colors['danger']
            status = "↑" if state else "↓"
            
            # Draw finger status
            cv2.putText(image, f"{status} {name}", (x_pos, y_pos), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

# ==================== CAPTURE MANAGER ====================
class CaptureManager:
    def __init__(self, save_dir="captures"):
        self.save_dir = save_dir
        self.continuous_save = False
        self.save_interval = 2.0  # seconds
        self.last_save_time = 0
        self.capture_count = 0
        
        # Create save directory
        os.makedirs(save_dir, exist_ok=True)
        
        # Create metadata file
        self.metadata_file = os.path.join(save_dir, "metadata.json")
        if not os.path.exists(self.metadata_file):
            with open(self.metadata_file, 'w') as f:
                json.dump({"captures": []}, f)
    
    def save_capture(self, image, finger_count, gesture_name, landmarks=None):
        """Save capture with metadata"""
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filename = f"gesture_{timestamp}_{finger_count}f_{gesture_name}.jpg"
        filepath = os.path.join(self.save_dir, filename)
        
        # Save image
        cv2.imwrite(filepath, image)
        
        # Update metadata
        metadata = {
            "filename": filename,
            "timestamp": timestamp,
            "finger_count": finger_count,
            "gesture_name": gesture_name,
            "filepath": filepath
        }
        
        if landmarks:
            metadata["landmarks"] = [
                {"x": lm.x, "y": lm.y, "z": lm.z} 
                for lm in landmarks
            ]
        
        # Append to metadata file
        with open(self.metadata_file, 'r+') as f:
            data = json.load(f)
            data["captures"].append(metadata)
            f.seek(0)
            json.dump(data, f, indent=2)
        
        self.capture_count += 1
        return filepath
    
    def toggle_continuous_save(self):
        """Toggle continuous saving mode"""
        self.continuous_save = not self.continuous_save
        return self.continuous_save
    
    def should_save_continuous(self):
        """Check if should save in continuous mode"""
        current_time = time.time()
        if self.continuous_save and (current_time - self.last_save_time) >= self.save_interval:
            self.last_save_time = current_time
            return True
        return False

# ==================== MAIN APPLICATION ====================
class AdvancedHandGestureApp:
    def __init__(self):
        self.config = AppConfig()
        self.detector = AdvancedHandDetector()
        self.counter = AdvancedFingerCounter()
        self.ui = UIRenderer()
        self.capture_manager = CaptureManager(self.config.SAVE_DIR)
        
        # Application state
        self.running = True
        self.paused = False
        self.gesture_mode = False
        self.frame_count = 0
        self.fps = 0
        self.fps_buffer = deque(maxlen=self.config.FPS_SMOOTHING)
        self.start_time = time.time()
        
        # Gesture recognition state
        self.current_gesture_name = "None"
        self.gesture_hold_start = None
        
        # Initialize camera
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        
        # Create main window
        self.create_main_window()
    
    def create_main_window(self):
        """Create enhanced main window"""
        cv2.namedWindow("Advanced Hand Gesture Counter", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Advanced Hand Gesture Counter", 1280, 800)
        
        # Set window properties
        cv2.setWindowProperty("Advanced Hand Gesture Counter", 
                             cv2.WND_PROP_TOPMOST, 1)
    
    def calculate_fps(self):
        """Calculate smoothed FPS"""
        current_time = time.time()
        elapsed = current_time - self.start_time
        
        if elapsed > 0:
            current_fps = self.frame_count / elapsed
            self.fps_buffer.append(current_fps)
            self.fps = sum(self.fps_buffer) / len(self.fps_buffer)
        
        if elapsed > 1:  # Reset every second for continuous calculation
            self.frame_count = 0
            self.start_time = current_time
    
    def process_frame(self, frame):
        """Process a single frame"""
        if self.paused:
            return frame
        
        # Flip frame horizontally for mirror effect
        frame = cv2.flip(frame, 1)
        
        # Detect hands
        results = self.detector.detect_hands(frame)
        
        total_fingers = 0
        all_finger_states = [False] * 5
        
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # Determine hand orientation
                wrist = hand_landmarks.landmark[0]
                thumb_cmc = hand_landmarks.landmark[1]
                pinky_mcp = hand_landmarks.landmark[17]
                
                hand_orientation = "left" if wrist.x > thumb_cmc.x else "right"
                
                # Count fingers with advanced method
                count, finger_states, gesture_id = self.counter.count_fingers_advanced(
                    hand_landmarks.landmark, hand_orientation
                )
                
                total_fingers += count
                all_finger_states = finger_states
                
                # Update gesture recognition
                gesture_name = self.counter.gesture_db.gestures.get(
                    gesture_id, f"Gesture {gesture_id}"
                )
                
                # Check gesture hold time
                if self.gesture_mode:
                    if self.current_gesture_name == gesture_name:
                        if self.gesture_hold_start is None:
                            self.gesture_hold_start = time.time()
                        elif time.time() - self.gesture_hold_start >= self.config.GESTURE_HOLD_TIME:
                            # Gesture held long enough, trigger action
                            self.on_gesture_recognized(gesture_name, count)
                            self.gesture_hold_start = None
                    else:
                        self.current_gesture_name = gesture_name
                        self.gesture_hold_start = time.time()
                else:
                    self.current_gesture_name = gesture_name
                
                # Draw enhanced hand landmarks
                self.ui.draw_hand_landmarks(frame, hand_landmarks, finger_states)
        
        # Update UI
        self.ui.draw_finger_display(frame, total_fingers, all_finger_states, 
                                   self.current_gesture_name)
        
        # Draw control panel
        controls = {
            'save_enabled': True,
            'continuous_save': self.capture_manager.continuous_save,
            'gesture_mode': self.gesture_mode,
            'reset_enabled': True,
            'paused': self.paused
        }
        self.ui.draw_control_panel(frame, controls)
        
        # Draw stats panel
        stats = {
            'fps': self.fps,
            'hand_count': len(results.multi_hand_landmarks) if results.multi_hand_landmarks else 0,
            'frame_count': self.frame_count,
            'saved_count': self.capture_manager.capture_count,
            'memory_usage': 0  # Can be calculated with psutil
        }
        self.ui.draw_stats_panel(frame, stats)
        
        # Continuous save mode
        if self.capture_manager.should_save_continuous() and total_fingers > 0:
            self.save_current_frame(frame, total_fingers)
        
        return frame
    
    def save_current_frame(self, frame, finger_count):
        """Save current frame with metadata"""
        save_path = self.capture_manager.save_capture(
            frame, finger_count, self.current_gesture_name
        )
        
        # Show save confirmation
        h, w, _ = frame.shape
        cv2.putText(frame, "CAPTURE SAVED!", (w//2-150, h-50), 
                   cv2.FONT_HERSHEY_DUPLEX, 1, self.ui.colors['success'], 3)
        
        print(f"Saved: {save_path}")
        return save_path
    
    def on_gesture_recognized(self, gesture_name, finger_count):
        """Handle recognized gesture actions"""
        print(f"Gesture recognized: {gesture_name} ({finger_count} fingers)")
        
        # Add custom actions for specific gestures
        gesture_actions = {
            "Pointing": lambda: self.perform_pointing_action(),
            "Peace/Victory": lambda: self.perform_victory_action(),
            "Three": lambda: self.perform_three_action(),
            "Open Hand": lambda: self.perform_open_hand_action(),
        }
        
        action = gesture_actions.get(gesture_name)
        if action:
            action()
    
    def perform_pointing_action(self):
        """Action for pointing gesture"""
        print("Pointing action triggered - could open menu, select item, etc.")
    
    def perform_victory_action(self):
        """Action for victory gesture"""
        print("Victory action triggered - could take screenshot, confirm action, etc.")
    
    def perform_three_action(self):
        """Action for three fingers gesture"""
        print("Three fingers action - could trigger special mode")
    
    def perform_open_hand_action(self):
        """Action for open hand gesture"""
        print("Open hand action - could reset or show help")
    
    def run(self):
        """Main application loop"""
        print("Starting Advanced Hand Gesture Counter...")
        print("Controls:")
        print("  [S] - Save current frame")
        print("  [C] - Toggle continuous save mode")
        print("  [G] - Toggle gesture recognition mode")
        print("  [R] - Reset statistics")
        print("  [P] - Pause/Resume detection")
        print("  [Q] - Quit application")
        print("  [1-5] - Manual finger count override")
        print("\nGesture Mode: Hold gesture for 1 second to trigger action")
        
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                print("Failed to capture frame")
                break
            
            # Process frame
            processed_frame = self.process_frame(frame)
            
            # Display frame
            cv2.imshow("Advanced Hand Gesture Counter", processed_frame)
            
            # Update FPS calculation
            self.frame_count += 1
            self.calculate_fps()
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord('s'):
                # Save current frame
                self.save_current_frame(processed_frame, 
                                      sum(self.counter.calculate_finger_angles(
                                          self.counter.finger_tips)))
            elif key == ord('c'):
                # Toggle continuous save
                continuous = self.capture_manager.toggle_continuous_save()
                mode = "ENABLED" if continuous else "DISABLED"
                print(f"Continuous save mode: {mode}")
            elif key == ord('g'):
                # Toggle gesture mode
                self.gesture_mode = not self.gesture_mode
                mode = "ENABLED" if self.gesture_mode else "DISABLED"
                print(f"Gesture recognition mode: {mode}")
            elif key == ord('r'):
                # Reset statistics
                self.frame_count = 0
                self.start_time = time.time()
                self.fps_buffer.clear()
                print("Statistics reset")
            elif key == ord('p'):
                # Pause/resume
                self.paused = not self.paused
                state = "PAUSED" if self.paused else "RESUMED"
                print(f"Detection {state}")
            elif key == 27:  # ESC key
                break
        
        # Cleanup
        self.cleanup()
    
    def cleanup(self):
        """Cleanup resources"""
        self.cap.release()
        cv2.destroyAllWindows()
        print("\nApplication closed")
        print(f"Total captures saved: {self.capture_manager.capture_count}")

# ==================== Tkinter GUI (Optional Advanced Interface) ====================
class TkinterGUI:
    """Optional Tkinter-based GUI for enhanced controls"""
    def __init__(self, app):
        self.app = app
        self.root = tk.Tk()
        self.root.title("Hand Gesture Counter - Control Panel")
        self.root.geometry("400x600")
        
        self.setup_ui()
        
    def setup_ui(self):
        """Setup Tkinter UI"""
        # Style configuration
        style = ttk.Style()
        style.theme_use('clam')
        
        # Main container
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Title
        title_label = ttk.Label(main_frame, text="Hand Gesture Counter", 
                               font=("Arial", 16, "bold"))
        title_label.grid(row=0, column=0, columnspan=2, pady=10)
        
        # Stats frame
        stats_frame = ttk.LabelFrame(main_frame, text="Live Statistics", padding="10")
        stats_frame.grid(row=1, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=10)
        
        self.fps_label = ttk.Label(stats_frame, text="FPS: 0.0")
        self.fps_label.grid(row=0, column=0, sticky=tk.W)
        
        self.hand_label = ttk.Label(stats_frame, text="Hands Detected: 0")
        self.hand_label.grid(row=1, column=0, sticky=tk.W)
        
        self.finger_label = ttk.Label(stats_frame, text="Fingers: 0")
        self.finger_label.grid(row=2, column=0, sticky=tk.W)
        
        # Control buttons
        control_frame = ttk.LabelFrame(main_frame, text="Controls", padding="10")
        control_frame.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=10)
        
        buttons = [
            ("Save Image", self.save_image),
            ("Continuous Save", self.toggle_continuous),
            ("Gesture Mode", self.toggle_gesture),
            ("Pause/Resume", self.toggle_pause),
            ("Reset Stats", self.reset_stats),
            ("Exit", self.exit_app)
        ]
        
        for i, (text, command) in enumerate(buttons):
            btn = ttk.Button(control_frame, text=text, command=command)
            btn.grid(row=i, column=0, sticky=(tk.W, tk.E), pady=5)
        
        # Gesture history
        history_frame = ttk.LabelFrame(main_frame, text="Recent Gestures", padding="10")
        history_frame.grid(row=3, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), pady=10)
        
        self.history_listbox = tk.Listbox(history_frame, height=5)
        self.history_listbox.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(0, weight=1)
        
    def save_image(self):
        """Save current image"""
        print("Save triggered from GUI")
        
    def toggle_continuous(self):
        """Toggle continuous save"""
        print("Continuous save toggled")
        
    def toggle_gesture(self):
        """Toggle gesture mode"""
        print("Gesture mode toggled")
        
    def toggle_pause(self):
        """Toggle pause"""
        print("Pause toggled")
        
    def reset_stats(self):
        """Reset statistics"""
        print("Stats reset")
        
    def exit_app(self):
        """Exit application"""
        self.root.quit()
        
    def run(self):
        """Run Tkinter GUI"""
        self.root.mainloop()

# ==================== MAIN EXECUTION ====================
if __name__ == "__main__":
    # Run advanced application
    app = AdvancedHandGestureApp()
    
    # Uncomment to run with Tkinter GUI (run in separate thread)
    # gui = TkinterGUI(app)
    # threading.Thread(target=gui.run, daemon=True).start()
    
    app.run()