import math

import cv2
import numpy as np


class Pupil:
    """
    This class detects the iris of an eye and estimates
    the position of the pupil
    """

    # Contours whose area falls outside this fraction of the eye frame are
    # discarded: too small is usually noise (eyelashes, reflections), too
    # large is usually the mask border being picked up as a contour.
    MIN_IRIS_AREA_RATIO = 0.02
    MAX_IRIS_AREA_RATIO = 0.6

    def __init__(self, eye_frame, threshold):
        self.iris_frame = None
        self.threshold = threshold
        self.x = None
        self.y = None

        self.detect_iris(eye_frame)

    @staticmethod
    def image_processing(eye_frame, threshold):
        """Performs operations on the eye frame to isolate the iris

        Arguments:
            eye_frame (numpy.ndarray): Frame containing an eye and nothing else
            threshold (int): Threshold value used to binarize the eye frame

        Returns:
            A frame with a single element representing the iris
        """
        kernel = np.ones((3, 3), np.uint8)

        # CLAHE (adaptive histogram equalization) normalizes local contrast
        # before thresholding. Dark irises (common for brown/black eyes)
        # sit close in raw intensity to the pupil and to eyelash shadows,
        # so a fixed global threshold tends to merge them into one blob.
        # Equalizing first makes the iris/sclera and iris/pupil edges
        # stand out regardless of how dark the eye is overall.
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
        new_frame = clahe.apply(eye_frame)

        new_frame = cv2.bilateralFilter(new_frame, 10, 15, 15)
        new_frame = cv2.erode(new_frame, kernel, iterations=3)
        new_frame = cv2.threshold(new_frame, threshold, 255, cv2.THRESH_BINARY)[1]

        return new_frame

    def _find_iris_contour(self, contours):
        """Picks the contour most likely to be the iris among the candidates.

        The previous implementation assumed the iris was always the
        second-largest contour (the largest being the mask border). That
        assumption breaks as soon as eyelashes, reflections or noise create
        an extra large blob, which silently returns the wrong pupil
        position instead of failing. Instead, implausibly sized contours
        are discarded (too small to be an iris, or large enough to be the
        frame border) and the most circular of what remains is kept, since
        the iris is approximately round while eyelash/shadow artifacts
        rarely are.

        Arguments:
            contours (list): Contours found in the binarized eye frame

        Returns:
            The best contour, or None if nothing plausible was found
        """
        height, width = self.iris_frame.shape[:2]
        frame_area = height * width

        best_contour = None
        best_circularity = -1

        for contour in contours:
            area = cv2.contourArea(contour)
            if area == 0:
                continue

            area_ratio = area / frame_area
            if area_ratio < self.MIN_IRIS_AREA_RATIO or area_ratio > self.MAX_IRIS_AREA_RATIO:
                continue

            perimeter = cv2.arcLength(contour, True)
            if perimeter == 0:
                continue

            circularity = 4 * math.pi * area / (perimeter**2)
            if circularity > best_circularity:
                best_circularity = circularity
                best_contour = contour

        return best_contour

    def detect_iris(self, eye_frame):
        """Detects the iris and estimates the position of the pupil by
        calculating the centroid.

        Arguments:
            eye_frame (numpy.ndarray): Frame containing an eye and nothing else
        """
        self.iris_frame = self.image_processing(eye_frame, self.threshold)

        contours, _ = cv2.findContours(self.iris_frame, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)[-2:]
        contour = self._find_iris_contour(contours)

        if contour is None:
            return

        moments = cv2.moments(contour)
        if moments["m00"] == 0:
            return

        # Sub-pixel de propósito: o centroide dos momentos é naturalmente
        # fracionário, e truncar para inteiro aqui custa caro. O recorte de
        # um olho tem ~40-50px de largura numa webcam 640x480, e a íris
        # percorre só uma fração disso, então com pupil.x inteiro o
        # horizontal_ratio() só assume ~16-20 valores distintos em todo o
        # range do olhar. Quem usa esses ratios para posicionar um cursor
        # numa tela de 1920px acaba com saltos de ~100px por passo. Manter
        # a fração remove esse teto de granularidade.
        self.x = moments["m10"] / moments["m00"]
        self.y = moments["m01"] / moments["m00"]
