import cv2
import mediapipe as mp
import numpy as np
import random
import math
import mediapipe as mp
mp_hands = mp.solutions.hands
import mediapipe as mp

print(mp)
print(mp.__file__)
print(mp.__version__)
print(dir(mp))

print(mp.__version__)
print(mp.solutions)
# -------------------------
# MediaPipe Setup
# -------------------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# Hand connections
connections = mp_hands.HAND_CONNECTIONS

cap = cv2.VideoCapture(0)

particles = []

while True:
    ret, frame = cap.read()

    if not ret:
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    h, w, _ = frame.shape

    overlay = frame.copy()

    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            # Draw Hand Bones
            for connection in connections:

                start = connection[0]
                end = connection[1]

                x1 = int(hand_landmarks.landmark[start].x * w)
                y1 = int(hand_landmarks.landmark[start].y * h)

                x2 = int(hand_landmarks.landmark[end].x * w)
                y2 = int(hand_landmarks.landmark[end].y * h)

                cv2.line(
                    overlay,
                    (x1, y1),
                    (x2, y2),
                    (255, 255, 0),
                    3
                )

            # Draw Landmarks
            for id, lm in enumerate(hand_landmarks.landmark):

                x = int(lm.x * w)
                y = int(lm.y * h)

                cv2.circle(
                    overlay,
                    (x, y),
                    8,
                    (0, 255, 255),
                    -1
                )

                cv2.circle(
                    overlay,
                    (x, y),
                    14,
                    (255, 255, 255),
                    2
                )

            # Fingertips
            fingertip_ids = [4,8,12,16,20]

            for tip in fingertip_ids:

                lm = hand_landmarks.landmark[tip]

                x = int(lm.x * w)
                y = int(lm.y * h)

                # Glow
                cv2.circle(overlay,(x,y),20,(0,255,255),2)
                cv2.circle(overlay,(x,y),10,(0,255,255),-1)

                # Particle generation
                particles.append([
                    x,
                    y,
                    random.randint(-3,3),
                    random.randint(-3,3),
                    random.randint(5,12)
                ])

    # Animate particles
    new_particles=[]

    for p in particles:

        p[0]+=p[2]
        p[1]+=p[3]
        p[4]-=0.2

        if p[4]>0:

            cv2.circle(
                overlay,
                (int(p[0]),int(p[1])),
                int(p[4]),
                (255,0,255),
                -1
            )

            new_particles.append(p)

    particles=new_particles

    # Blend for glow effect
    frame=cv2.addWeighted(overlay,0.8,frame,0.2,0)

    cv2.putText(
        frame,
        "Virtual Hand Animation",
        (20,40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,255,0),
        2
    )

    cv2.imshow("Virtual Hand Animation",frame)

    if cv2.waitKey(1)&0xFF==27:
        break

cap.release()
cv2.destroyAllWindows()