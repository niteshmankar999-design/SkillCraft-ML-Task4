import cv2
import mediapipe as mp

# Initialize MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands()

mp_draw = mp.solutions.drawing_utils

# Finger tip landmark IDs
tip_ids = [4, 8, 12, 16, 20]

# Start webcam
cap = cv2.VideoCapture(0)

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

    lm_list = []

    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            # Draw landmarks
            mp_draw.draw_landmarks(
                img,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            # Get landmark positions
            for id, lm in enumerate(hand_landmarks.landmark):

                h, w, c = img.shape
                cx, cy = int(lm.x * w), int(lm.y * h)

                lm_list.append((id, cx, cy))

        # Finger counting
        if len(lm_list) != 0:

            fingers = []

            # Thumb
            if lm_list[tip_ids[0]][1] > lm_list[tip_ids[0] - 1][1]:
                fingers.append(1)
            else:
                fingers.append(0)

            # Other fingers
            for id in range(1, 5):

                if lm_list[tip_ids[id]][2] < lm_list[tip_ids[id] - 2][2]:
                    fingers.append(1)
                else:
                    fingers.append(0)

            total_fingers = fingers.count(1)

            # Gesture Detection
            gesture = ""

            if total_fingers == 0:
                gesture = "FIST"

            elif total_fingers == 1:
                gesture = "ONE"

            elif total_fingers == 2:
                gesture = "PEACE"

            elif total_fingers == 5:
                gesture = "OPEN HAND"

            else:
                gesture = "UNKNOWN"

            # Display Gesture
            cv2.rectangle(img, (20, 20), (300, 120), (0, 255, 0), -1)

            cv2.putText(
                img,
                f'{gesture} : {total_fingers}',
                (30, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 255, 255),
                3
            )

    # Show webcam
    cv2.imshow("Hand Gesture Recognition", img)

    # Quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()