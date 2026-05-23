import cv2
import mediapipe as mp
import pyautogui
import math

# Webcam
cap = cv2.VideoCapture(0)

# MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands()

mp_draw = mp.solutions.drawing_utils

# Screen size
screen_width, screen_height = pyautogui.size()

while True:

    success, img = cap.read()

    if not success:
        break

    # Flip image
    img = cv2.flip(img, 1)

    # Convert to RGB
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Process image
    results = hands.process(img_rgb)

    h, w, c = img.shape

    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            mp_draw.draw_landmarks(
                img,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            # Index finger tip
            index_finger = hand_landmarks.landmark[8]

            # Thumb tip
            thumb = hand_landmarks.landmark[4]

            x = int(index_finger.x * w)
            y = int(index_finger.y * h)

            thumb_x = int(thumb.x * w)
            thumb_y = int(thumb.y * h)

            # Draw circles
            cv2.circle(img, (x, y), 10, (0, 255, 0), -1)
            cv2.circle(img, (thumb_x, thumb_y), 10, (255, 0, 0), -1)

            # Convert webcam coords to screen coords
            screen_x = screen_width / w * x
            screen_y = screen_height / h * y

            # Move mouse
            pyautogui.moveTo(screen_x, screen_y)

            # Distance between fingers
            distance = math.hypot(thumb_x - x, thumb_y - y)

            # Click gesture
            if distance < 30:

                cv2.putText(
                    img,
                    "CLICK",
                    (50, 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    3
                )

                pyautogui.click()

    # Show webcam
    cv2.imshow("Virtual Mouse", img)

    # Quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()