import mediapipe as mp

mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)


def detect_index_finger(hand_landmarks, width, height):

    lm = hand_landmarks.landmark

    index_tip = lm[8]
    index_pip = lm[6]

    middle_tip = lm[12]
    middle_pip = lm[10]

    index_up = index_tip.y < index_pip.y
    middle_down = middle_tip.y > middle_pip.y

    if index_up and middle_down:

        x = int(index_tip.x * width)
        y = int(index_tip.y * height)

        return x, y

    return None