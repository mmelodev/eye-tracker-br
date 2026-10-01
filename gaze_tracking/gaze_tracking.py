from pathlib import Path

import cv2
import dlib

from .calibration import Calibration
from .eye import Eye


class GazeTracking:
    """
    This class tracks the user's gaze.
    It provides useful information like the position of the eyes
    and pupils and lets you know if the eyes are open or closed.
    """

    # Below this correlation-tracker confidence (peak-to-sidelobe ratio),
    # the tracked face is considered lost and a full detection is forced.
    MIN_TRACKING_CONFIDENCE = 7.0

    def __init__(self, mirrored=False, detection_downscale=0.5, redetect_interval=5):
        """
        Arguments:
            mirrored (bool): Set to True if the frames you display to the
                user are horizontally flipped (e.g. you call
                `cv2.flip(frame, 1)` for a "selfie" preview) but the frames
                passed to `refresh()` are not. By default (False),
                `is_left()`/`is_right()` describe direction as seen in the
                raw, non-mirrored frame — which is the OPPOSITE of the
                subject's own left/right, exactly like reading a normal
                photo of someone facing you. Set this to True so the
                reported direction matches what viewers see on screen.
            detection_downscale (float): Factor used to shrink the frame
                before running the face detector (e.g. 0.5 = half size).
                The HOG-based dlib detector is the slowest step of the
                pipeline; running it on a smaller image is the single
                biggest speedup available without changing detectors.
                Use 1.0 to disable downscaling.
            redetect_interval (int): Number of frames between full face
                re-detections. In between, the face is followed with a
                lightweight correlation tracker instead of re-running the
                HOG detector, which is much cheaper per frame. Use 1 to
                run full detection on every frame (old behavior, slowest).
        """
        self.frame = None
        self.eye_left = None
        self.eye_right = None
        self.calibration = Calibration()
        self.mirrored = mirrored

        # _face_detector is used to detect faces
        self._face_detector = dlib.get_frontal_face_detector()

        # _predictor is used to get facial landmarks of a given face
        model_path = Path(__file__).parent / "trained_models" / "shape_predictor_68_face_landmarks.dat"
        self._predictor = dlib.shape_predictor(str(model_path))

        self.detection_downscale = detection_downscale
        self.redetect_interval = max(1, redetect_interval)
        self._tracker = dlib.correlation_tracker()
        self._tracking = False
        self._frame_count = 0

    @property
    def pupils_located(self):
        """Check that the pupils have been located"""
        try:
            int(self.eye_left.pupil.x)
            int(self.eye_left.pupil.y)
            int(self.eye_right.pupil.x)
            int(self.eye_right.pupil.y)
            return True
        except (AttributeError, TypeError):
            return False

    @staticmethod
    def _select_face(faces):
        """Selects the most prominent face when several are detected.

        Several faces can appear in frame at once (bystanders, a poster in
        the background, etc.). The previous implementation always took
        `faces[0]`, i.e. whichever face dlib happened to detect first,
        which has no relation to who the intended user is. We assume
        instead that the intended user is the one closest to the camera,
        i.e. the face with the largest bounding box.

        Arguments:
            faces (list): Face rectangles returned by the face detector

        Returns:
            The largest face rectangle
        """
        return max(faces, key=lambda face: face.width() * face.height())

    @staticmethod
    def _clip_rectangle(rect, width, height):
        """Clips a dlib rectangle to stay within the frame bounds.

        Needed because both the correlation tracker (which can drift) and
        the downscaled detection (rounding when scaling back up) can
        occasionally produce a box that extends past the frame edges,
        which the landmark predictor doesn't handle gracefully.
        """
        left = max(0, rect.left())
        top = max(0, rect.top())
        right = min(width, rect.right())
        bottom = min(height, rect.bottom())
        return dlib.rectangle(left, top, right, bottom)

    def _detect_face(self, frame):
        """Runs the (slow) HOG face detector on a downscaled copy of the
        frame and returns the most prominent face, in the original frame's
        coordinates.

        Arguments:
            frame (numpy.ndarray): Grayscale frame to search

        Returns:
            A dlib.rectangle, or None if no face was found
        """
        scale = self.detection_downscale
        detection_frame = cv2.resize(frame, (0, 0), fx=scale, fy=scale) if scale < 1.0 else frame
        faces = self._face_detector(detection_frame)

        if not faces:
            return None

        face = self._select_face(faces)

        if scale < 1.0:
            face = dlib.rectangle(
                int(face.left() / scale),
                int(face.top() / scale),
                int(face.right() / scale),
                int(face.bottom() / scale),
            )

        return face

    def _locate_face(self, frame):
        """Returns the face rectangle to use for this frame.

        To avoid running the expensive HOG detector on every single frame,
        a lightweight correlation tracker follows the face in between full
        detections (every `redetect_interval` frames, or immediately if
        tracking confidence drops too low).

        Arguments:
            frame (numpy.ndarray): Grayscale frame to search

        Returns:
            A dlib.rectangle, or None if no face could be located
        """
        height, width = frame.shape[:2]

        if self._tracking and self._frame_count % self.redetect_interval != 0:
            confidence = self._tracker.update(frame)
            if confidence >= self.MIN_TRACKING_CONFIDENCE:
                position = self._tracker.get_position()
                face = dlib.rectangle(
                    int(position.left()), int(position.top()), int(position.right()), int(position.bottom())
                )
                return self._clip_rectangle(face, width, height)
            self._tracking = False

        face = self._detect_face(frame)
        if face is None:
            return None

        face = self._clip_rectangle(face, width, height)
        self._tracker.start_track(frame, face)
        self._tracking = True
        return face

    def _analyze(self):
        """Detects the face and initializes Eye objects"""
        frame = cv2.cvtColor(self.frame, cv2.COLOR_BGR2GRAY)
        face = self._locate_face(frame)
        self._frame_count += 1

        if face is None:
            self.eye_left = None
            self.eye_right = None
            return

        landmarks = self._predictor(frame, face)
        self.eye_left = Eye(frame, landmarks, 0, self.calibration)
        self.eye_right = Eye(frame, landmarks, 1, self.calibration)

    def refresh(self, frame):
        """Refreshes the frame and analyzes it.

        Arguments:
            frame (numpy.ndarray): The frame to analyze
        """
        self.frame = frame
        self._analyze()

    def pupil_left_coords(self):
        """Returns the coordinates of the left pupil"""
        if self.pupils_located:
            x = self.eye_left.origin[0] + self.eye_left.pupil.x
            y = self.eye_left.origin[1] + self.eye_left.pupil.y
            return (x, y)

    def pupil_right_coords(self):
        """Returns the coordinates of the right pupil"""
        if self.pupils_located:
            x = self.eye_right.origin[0] + self.eye_right.pupil.x
            y = self.eye_right.origin[1] + self.eye_right.pupil.y
            return (x, y)

    def horizontal_ratio(self):
        """Returns a number between 0.0 and 1.0 that indicates the
        horizontal direction of the gaze, as seen in the raw (non-mirrored)
        frame. The extreme right of the frame is 0.0, the center is 0.5 and
        the extreme left of the frame is 1.0.
        """
        if self.pupils_located:
            pupil_left = self.eye_left.pupil.x / (self.eye_left.center[0] * 2 - 10)
            pupil_right = self.eye_right.pupil.x / (self.eye_right.center[0] * 2 - 10)
            return (pupil_left + pupil_right) / 2

    def vertical_ratio(self):
        """Returns a number between 0.0 and 1.0 that indicates the
        vertical direction of the gaze. The extreme top is 0.0,
        the center is 0.5 and the extreme bottom is 1.0
        """
        if self.pupils_located:
            pupil_left = self.eye_left.pupil.y / (self.eye_left.center[1] * 2 - 10)
            pupil_right = self.eye_right.pupil.y / (self.eye_right.center[1] * 2 - 10)
            return (pupil_left + pupil_right) / 2

    def is_right(self):
        """Returns true if the user is looking to the right.

        "Right" here follows `horizontal_ratio()`'s convention: direction
        as seen in the raw, non-mirrored frame. This is the OPPOSITE of the
        subject's own right/left, just like a normal (non-mirror) photo of
        someone facing you. Pass `mirrored=True` to `GazeTracking()` if
        your app flips the frame before displaying it, so this matches
        what's shown on screen instead.
        """
        if self.pupils_located:
            ratio = self.horizontal_ratio()
            return ratio >= 0.65 if self.mirrored else ratio <= 0.35

    def is_left(self):
        """Returns true if the user is looking to the left.

        See `is_right()` for the left/right convention and the `mirrored`
        option.
        """
        if self.pupils_located:
            ratio = self.horizontal_ratio()
            return ratio <= 0.35 if self.mirrored else ratio >= 0.65

    def is_center(self):
        """Returns true if the user is looking at the center"""
        if self.pupils_located:
            return self.is_right() is not True and self.is_left() is not True

    def is_blinking(self):
        """Returns true if the user closes his eyes.

        Deliberately does NOT depend on `pupils_located`: closed eyes
        usually make the iris undetectable, so gating on pupil detection
        would make this return a falsy value at exactly the moment a
        blink happens. `eye.blinking` comes from eyelid landmark geometry
        instead, which stays available whether or not the iris is
        visible.
        """
        if self.eye_left is None or self.eye_right is None:
            return False

        left_ratio = self.eye_left.blinking
        right_ratio = self.eye_right.blinking
        if left_ratio is None or right_ratio is None:
            return False

        return (left_ratio + right_ratio) / 2 > 3.8

    def annotated_frame(self):
        """Returns the main frame with pupils highlighted"""
        frame = self.frame.copy()

        if self.pupils_located:
            color = (0, 255, 0)
            # As coordenadas da pupila são sub-pixel (float); arredondamos
            # só aqui, para desenhar, mantendo a precisão nos cálculos.
            x_left, y_left = (round(coord) for coord in self.pupil_left_coords())
            x_right, y_right = (round(coord) for coord in self.pupil_right_coords())
            cv2.line(frame, (x_left - 5, y_left), (x_left + 5, y_left), color)
            cv2.line(frame, (x_left, y_left - 5), (x_left, y_left + 5), color)
            cv2.line(frame, (x_right - 5, y_right), (x_right + 5, y_right), color)
            cv2.line(frame, (x_right, y_right - 5), (x_right, y_right + 5), color)

        return frame
