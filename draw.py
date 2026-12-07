
import cv2 as cv


def draw_line(canvas, previous_point, current_point):

    if previous_point is not None and current_point is not None:

        cv.line(
            canvas,
            previous_point,
            current_point,
            (255, 0, 255),
            5
        )

    return canvas
