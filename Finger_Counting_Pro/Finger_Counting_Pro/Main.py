import cv2
import mediapipe as mp
import datetime
import time

# Initialize camera and MediaPipe
cap = cv2.VideoCapture(0)
mphands = mp.solutions.hands
hands = mphands.Hands(max_num_hands=1)
mpdraw = mp.solutions.drawing_utils

# Screenshot confirmation variables
screenshot_message = ""
screenshot_time = 0

while True:
    success, img = cap.read()
    
    # Get image dimensions for positioning
    height, width, _ = img.shape

    # Convert BGR to RGB for MediaPipe
    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Process hand detection
    res = hands.process(imgRGB)

    finger_count = 0  # Initialize finger count

    if res.multi_hand_landmarks:
        for handlms in res.multi_hand_landmarks:
            # Draw hand landmarks
            mpdraw.draw_landmarks(img, handlms, mphands.HAND_CONNECTIONS)

            # Extract landmark coordinates
            indexy = handlms.landmark[8].y
            indexmid = handlms.landmark[6].y
            indexbase = handlms.landmark[5].y
            indexbasex = handlms.landmark[5].x

            middley = handlms.landmark[12].y
            middlemid = handlms.landmark[10].y
            middlebase = handlms.landmark[9].y

            ringy = handlms.landmark[16].y
            ringmid = handlms.landmark[14].y
            ringbase = handlms.landmark[13].y

            pinkyy = handlms.landmark[20].y
            pinkymid = handlms.landmark[18].y
            pinkybase = handlms.landmark[17].y

            thumby = handlms.landmark[4].y
            thumbmid = handlms.landmark[3].y
            thumbbase = handlms.landmark[2].y
            thumbx = handlms.landmark[4].x

            # Count raised fingers
            if indexy < indexmid and indexy < indexbase:
                finger_count += 1

            if middley < middlemid and middley < middlebase:
                finger_count += 1 

            if ringy < ringmid and ringy < ringbase:
                finger_count += 1

            if pinkyy < pinkymid and pinkyy < pinkybase:
                finger_count += 1

            if abs(thumbx - indexbasex) > 0.1 and thumby < thumbbase:
                finger_count += 1

    # Improved Finger Count Display
    # Main count display - large, bold, colorful
    cv2.putText(img, f"Finger Count: {finger_count}", (20, 50), 
                cv2.FONT_HERSHEY_DUPLEX, 1.2, (0, 255, 0), 3)
    
    # Descriptive text below
    plural = "fingers" if finger_count != 1 else "finger"
    cv2.putText(img, f"{finger_count} {plural} detected", (20, 85), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

    # Permanent Instruction Bar at bottom
    instruction_text = "Press 'q' to quit | Press 's' to save image"
    text_size = cv2.getTextSize(instruction_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
    text_x = (width - text_size[0]) // 2  # Center horizontally
    text_y = height - 20  # 20 pixels from bottom
    
    # Add background rectangle for better visibility
    cv2.rectangle(img, (text_x - 10, text_y - 25), (text_x + text_size[0] + 10, text_y + 5), 
                  (0, 0, 0), -1)
    cv2.putText(img, instruction_text, (text_x, text_y), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # Show screenshot confirmation message
    if screenshot_message and time.time() - screenshot_time < 2:
        cv2.putText(img, screenshot_message, (20, height - 60), 
                    cv2.FONT_HERSHEY_DUPLEX, 1, (0, 255, 255), 2)
    elif time.time() - screenshot_time >= 2:
        screenshot_message = ""

    # Display the image
    cv2.imshow("Hand Counter", img)

    # Handle key presses
    key = cv2.waitKey(1) & 0xFF
    
    if key == ord('q'):
        break
    elif key == ord('s'):
        # Screenshot functionality
        timestamp = datetime.datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
        filename = f"hand_{timestamp}.jpg"
        cv2.imwrite(filename, img)
        screenshot_message = "Screenshot Saved!"
        screenshot_time = time.time()
        print(f"Screenshot saved as: {filename}")

# Cleanup
cap.release()
cv2.destroyAllWindows()