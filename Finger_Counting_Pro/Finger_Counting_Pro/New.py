import sys
import cv2
import mediapipe as mp
import datetime
import time
from PyQt6.QtWidgets import QApplication, QWidget, QLabel, QPushButton, QVBoxLayout, QHBoxLayout
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtCore import QTimer

# -------------------- GLOBAL VARIABLES --------------------
gesture_action = "NONE"
message = ""
message_time = 0

# -------------------- MEDIA PIPE INITIALIZATION --------------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

# -------------------- FINGER COUNT LOGIC --------------------
def count_fingers(hand):
    count = 0
    # Fingers tips: Index, Middle, Ring, Pinky
    tips = [8, 12, 16, 20]
    for tip in tips:
        if hand.landmark[tip].y < hand.landmark[tip - 2].y:
            count += 1
    # Thumb logic (check relative to palm)
    if hand.landmark[4].x < hand.landmark[3].x:  # Left hand
        count += 1
    elif hand.landmark[4].x > hand.landmark[3].x:  # Right hand
        count += 1
    return count

# -------------------- GESTURE LOGIC --------------------
def gesture_logic(count):
    if count == 0:
        return "PAUSED"
    elif count == 1:
        return "VOLUME DOWN"
    elif count == 2:
        return "VOLUME UP"
    elif count == 3:
        return "START COUNT"
    elif count == 5:
        return "SCREENSHOT"
    else:
        return "NONE"

# -------------------- GUI APPLICATION --------------------
class HandGestureApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Advanced Hand Gesture System")
        self.setGeometry(100, 100, 900, 600)

        # Image label
        self.image_label = QLabel(self)
        self.image_label.setFixedSize(640, 480)

        # Info labels
        self.status_label = QLabel("Status: STOPPED")
        self.finger_label = QLabel("Fingers: 0")
        self.gesture_label = QLabel("Gesture: NONE")
        self.message_label = QLabel("")

        # Buttons
        self.start_btn = QPushButton("Start Counting")
        self.stop_btn = QPushButton("Stop Counting")
        self.save_btn = QPushButton("Save Image")
        self.exit_btn = QPushButton("Exit")

        # Layouts
        vbox = QVBoxLayout()
        vbox.addWidget(self.status_label)
        vbox.addWidget(self.finger_label)
        vbox.addWidget(self.gesture_label)
        vbox.addWidget(self.message_label)
        vbox.addWidget(self.start_btn)
        vbox.addWidget(self.stop_btn)
        vbox.addWidget(self.save_btn)
        vbox.addWidget(self.exit_btn)

        hbox = QHBoxLayout()
        hbox.addWidget(self.image_label)
        hbox.addLayout(vbox)

        self.setLayout(hbox)

        # Connect buttons
        self.start_btn.clicked.connect(self.start_counting)
        self.stop_btn.clicked.connect(self.stop_counting)
        self.save_btn.clicked.connect(self.save_image)
        self.exit_btn.clicked.connect(self.close_app)

        # Timer for real-time video update
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(30)

        # Counting state
        self.counting_enabled = False
        self.finger_count = 0

    # -------------------- BUTTON FUNCTIONS --------------------
    def start_counting(self):
        self.counting_enabled = True
        self.status_label.setText("Status: RUNNING")

    def stop_counting(self):
        self.counting_enabled = False
        self.status_label.setText("Status: STOPPED")
        self.finger_count = 0
        self.finger_label.setText("Fingers: 0")
        self.gesture_label.setText("Gesture: NONE")

    def save_image(self):
        ret, frame = cap.read()
        if ret:
            frame = cv2.flip(frame, 1)
            filename = f"manual_{int(time.time())}.jpg"
            cv2.imwrite(filename, frame)
            self.message_label.setText("Manual Capture Saved!")
            global message_time
            message_time = time.time()

    def close_app(self):
        self.timer.stop()
        cap.release()
        cv2.destroyAllWindows()
        self.close()

    # -------------------- VIDEO PROCESSING --------------------
    def update_frame(self):
        global gesture_action, message, message_time
        ret, frame = cap.read()
        if not ret:
            return
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        self.finger_count = 0
        if self.counting_enabled and results.multi_hand_landmarks:
            for hand in results.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
                self.finger_count = count_fingers(hand)
                gesture_action = gesture_logic(self.finger_count)

                # Automatic screenshot on 5 fingers
                if gesture_action == "SCREENSHOT":
                    filename = f"gesture_{datetime.datetime.now().strftime('%H%M%S')}.jpg"
                    cv2.imwrite(filename, frame)
                    message = "Screenshot Saved!"
                    message_time = time.time()

        # Convert OpenCV image to QPixmap
        h, w, ch = frame.shape
        bytes_per_line = ch * w
        qt_image = QImage(frame.data, w, h, bytes_per_line, QImage.Format.Format_RGB888).rgbSwapped()
        self.image_label.setPixmap(QPixmap.fromImage(qt_image))

        # Update labels
        self.finger_label.setText(f"Fingers: {self.finger_count}")
        self.gesture_label.setText(f"Gesture: {gesture_action}")

        # Temporary message display
        if message and time.time() - message_time < 2:
            self.message_label.setText(message)
        elif time.time() - message_time >= 2:
            self.message_label.setText("")


# -------------------- RUN APP --------------------
if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = HandGestureApp()
    window.show()
    sys.exit(app.exec())
