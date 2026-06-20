import cv2
import mediapipe as mp
import datetime
import time

# -------------------- INITIALIZATION --------------------
cap = cv2.VideoCapture(0)
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

counting_enabled = True
status_text = "RUNNING"
gesture_action = "NONE"
message = ""
message_time = 0

# -------------------- UI DRAW FUNCTIONS --------------------
def draw_header(img):
    cv2.rectangle(img, (0, 0), (img.shape[1], 60), (40, 40, 40), -1)
    cv2.putText(img, "HAND GESTURE CONTROL SYSTEM", (20, 40),
                cv2.FONT_HERSHEY_DUPLEX, 1, (0, 255, 255), 2)

def draw_panel(img, finger_count):
    x = img.shape[1] - 300
    cv2.rectangle(img, (x, 60), (img.shape[1], img.shape[0]), (30, 30, 30), -1)

    cv2.putText(img, "CONTROL PANEL", (x + 20, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    cv2.putText(img, f"Status : {status_text}", (x + 20, 150),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.putText(img, f"Fingers: {finger_count}", (x + 20, 190),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

    cv2.putText(img, f"Gesture: {gesture_action}", (x + 20, 230),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    cv2.putText(img, "[C] Start / Stop", (x + 20, 290),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

    cv2.putText(img, "[S] Save Image", (x + 20, 330),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

    cv2.putText(img, "[Q] Exit", (x + 20, 370),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

# -------------------- FINGER COUNT LOGIC --------------------
def count_fingers(hand):
    tips = [8, 12, 16, 20]
    count = 0

    for tip in tips:
        if hand.landmark[tip].y < hand.landmark[tip - 2].y:
            count += 1

    # Thumb logic
    if abs(hand.landmark[4].x - hand.landmark[3].x) > 0.04:
        count += 1

    return count

# -------------------- GESTURE ACTION LOGIC --------------------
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

# -------------------- MAIN LOOP --------------------
while True:
    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1)
    h, w, _ = img.shape

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    finger_count = 0

    if counting_enabled and results.multi_hand_landmarks:
        for hand in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(img, hand, mp_hands.HAND_CONNECTIONS)
            finger_count = count_fingers(hand)
            gesture_action = gesture_logic(finger_count)

            if gesture_action == "SCREENSHOT":
                filename = f"gesture_{datetime.datetime.now().strftime('%H%M%S')}.jpg"
                cv2.imwrite(filename, img)
                message = "Screenshot Saved!"
                message_time = time.time()

    draw_header(img)
    draw_panel(img, finger_count)

    if message and time.time() - message_time < 2:
        cv2.putText(img, message, (20, h - 30),
                    cv2.FONT_HERSHEY_DUPLEX, 0.9, (0, 255, 0), 2)

    cv2.imshow("Advanced Gesture System", img)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('c'):
        counting_enabled = not counting_enabled
        status_text = "RUNNING" if counting_enabled else "PAUSED"
    elif key == ord('s'):
        cv2.imwrite("manual_capture.jpg", img)
        message = "Manual Capture Saved!"
        message_time = time.time()

cap.release()
cv2.destroyAllWindows()
