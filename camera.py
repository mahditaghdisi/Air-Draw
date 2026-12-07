import cv2 as cv
import numpy as np

from finger import hands, detect_index_finger
from draw import draw_line
from eraser import clear_canvas


cap = cv.VideoCapture(0)

canvas = None
previous_point = None

WINDOW_NAME = "Air Drawing"

# Button position (halved: width 130->65, height 50->25)
button_x1 = 20
button_y1 = 20
button_x2 = 85
button_y2 = 45


def mouse_callback(event, x, y, flags, param):

    global canvas, previous_point

    if event == cv.EVENT_LBUTTONDOWN:

        if (
            button_x1 <= x <= button_x2
            and button_y1 <= y <= button_y2
        ):
            clear_canvas(canvas)
            previous_point = None


try:

    cv.namedWindow(WINDOW_NAME)

    cv.setMouseCallback(WINDOW_NAME, mouse_callback)

    while cap.isOpened():

        success, frame = cap.read()

        if not success:
            print("Camera Error!")
            break

        frame = cv.flip(frame, 1)

        height, width, _ = frame.shape

        if canvas is None:
            canvas = np.zeros(
                (height, width, 3),
                dtype=np.uint8
            )

        rgb_frame = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)

        current_point = None

        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            current_point = detect_index_finger(
                hand_landmarks,
                width,
                height
            )

        if current_point is not None:
            draw_line(canvas, previous_point, current_point)
            previous_point = current_point

            cv.circle(frame, current_point, 8, (0, 255, 0), -1)
        else:
            previous_point = None

        output = cv.addWeighted(frame, 1, canvas, 1, 0)

        # CLEAR button (smaller)
        cv.rectangle(
            output,
            (button_x1, button_y1),
            (button_x2, button_y2),
            (0, 0, 255),
            -1
        )

        cv.putText(
            output,
            "CLEAR",
            (button_x1 + 6, button_y1 + 17),
            cv.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 255, 255),
            1
        )

        # Hint text next to the button
        cv.putText(
            output,
            "Press ESC to close",
            (button_x2 + 15, button_y1 + 17),
            cv.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )

        cv.imshow(WINDOW_NAME, output)

        if cv.waitKey(1) & 0xFF == 27:
            break

finally:

    cap.release()
    hands.close()
    cv.destroyAllWindows()