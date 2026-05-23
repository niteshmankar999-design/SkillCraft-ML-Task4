import cv2
import mediapipe as mp
import numpy as np

# Webcam
cap = cv2.VideoCapture(0)

# MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands()

mp_draw = mp.solutions.drawing_utils

# Canvas
canvas = None

# Previous points
prev_x, prev_y = 0, 0

while True:

    success, img = cap.read()

    if not success:
        break

    # Flip image
    img = cv2.flip(img, 1)

    # Create canvas
    if canvas is None:
        canvas = np.zeros_like(img)

    # Convert to RGB
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Process image
    results = hands.process(img_rgb)

    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            mp_draw.draw_landmarks(
                img,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            # Index finger tip
            index_finger = hand_landmarks.landmark[8]

            h, w, c = img.shape

            x = int(index_finger.x * w)
            y = int(index_finger.y * h)

            # Draw pointer
            cv2.circle(img, (x, y), 10, (0, 255, 0), -1)

            # Draw line
            if prev_x == 0 and prev_y == 0:
                prev_x, prev_y = x, y

            cv2.line(canvas, (prev_x, prev_y), (x, y), (255, 0, 255), 5)

            prev_x, prev_y = x, y

    else:
        prev_x, prev_y = 0, 0

    # Merge canvas with webcam
    img = cv2.add(img, canvas)

    # Show result
    cv2.imshow("Air Canvas", img)

    # Keyboard controls
    key = cv2.waitKey(1)

    # Press c to clear canvas
    if key == ord('c'):
        canvas = np.zeros_like(img)

    # Press q to quit
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()