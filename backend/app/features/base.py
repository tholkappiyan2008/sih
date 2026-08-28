"""Lunar Registration System - Feature Extraction Engine"""
import numpy as np
import cv2
from typing import List, Tuple, Optional, Protocol
from dataclasses import dataclass
from abc import ABC, abstractmethod


@dataclass
class Keypoint:
    """Normalized keypoint representation."""
    x: float
    y: float
    size: float = 1.0
    angle: float = 0.0
    response: float = 1.0
    octave: int = 0
    descriptor: Optional[np.ndarray] = None


class FeatureExtractor(ABC):
    """Abstract base class for feature extractors."""

    @abstractmethod
    def detect_and_compute(self, image: np.ndarray
                           ) -> Tuple[List[Keypoint], Optional[np.ndarray]]:
        """Detect keypoints and compute descriptors.

        Returns:
            Tuple of (keypoints, descriptors_matrix)
        """
        pass

    @abstractmethod
    def get_name(self) -> str:
        pass

    def _cv2_keypoints_to_custom(self, cv2_keypoints,
                                 descriptors: np.ndarray) -> Tuple[List[Keypoint], np.ndarray]:
        """Convert OpenCV keypoints to our normalized format."""
        keypoints = []
        valid_descriptors = []
        for i, kp in enumerate(cv2_keypoints):
            kp_obj = Keypoint(
                x=kp.pt[0],
                y=kp.pt[1],
                size=kp.size,
                angle=kp.angle,
                response=kp.response,
                octave=kp.octave & 0xFF,
                descriptor=descriptors[i] if descriptors is not None else None
            )
            keypoints.append(kp_obj)
            if descriptors is not None:
                valid_descriptors.append(descriptors[i])

        return keypoints, np.array(valid_descriptors) if valid_descriptors else None


class SIFTExtractor(FeatureExtractor):
    """SIFT feature extractor - primary classical baseline."""

    def __init__(self, nfeatures: int = 5000, noctaves: int = 8,
                 contrast_threshold: float = 0.04, edge_threshold: float = 10):
        self.nfeatures = nfeatures
        self.noctaves = noctaves
        self.contrast_threshold = contrast_threshold
        self.edge_threshold = edge_threshold
        # OpenCV 4.x SIFT_create signature varies; use safe construction
        try:
            self.detector = cv2.SIFT_create(
                nfeatures=nfeatures,
                nOctaveLayers=3,
                contrastThreshold=contrast_threshold,
                edgeThreshold=edge_threshold,
                sigma=1.6
            )
        except TypeError:
            # Fallback for older OpenCV
            self.detector = cv2.SIFT_create(nfeatures=nfeatures)

    def detect_and_compute(self, image: np.ndarray
                           ) -> Tuple[List[Keypoint], Optional[np.ndarray]]:
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        if gray.dtype != np.uint8:
            gray = gray.astype(np.uint8)

        keypoints, descriptors = self.detector.detectAndCompute(gray, None)

        if not keypoints or descriptors is None:
            return [], None

        return self._cv2_keypoints_to_custom(keypoints, descriptors)

    def get_name(self) -> str:
        return "SIFT"


class ORBExtractor(FeatureExtractor):
    """ORB feature extractor - fast binary descriptor."""

    def __init__(self, nfeatures: int = 5000):
        self.nfeatures = nfeatures
        self.detector = cv2.ORB_create(nfeatures=nfeatures)

    def detect_and_compute(self, image: np.ndarray
                           ) -> Tuple[List[Keypoint], Optional[np.ndarray]]:
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        if gray.dtype != np.uint8:
            gray = gray.astype(np.uint8)

        keypoints, descriptors = self.detector.detectAndCompute(gray, None)

        if not keypoints or descriptors is None:
            return [], None

        return self._cv2_keypoints_to_custom(keypoints, descriptors)

    def get_name(self) -> str:
        return "ORB"


class AKAZEExtractor(FeatureExtractor):
    """AKAZE feature extractor - nonlinear scale space."""

    def __init__(self, threshold: float = 0.001):
        self.detector = cv2.AKAZE_create(threshold=threshold)

    def detect_and_compute(self, image: np.ndarray
                           ) -> Tuple[List[Keypoint], Optional[np.ndarray]]:
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        if gray.dtype != np.uint8:
            gray = gray.astype(np.uint8)

        keypoints, descriptors = self.detector.detectAndCompute(gray, None)

        if not keypoints or descriptors is None:
            return [], None

        return self._cv2_keypoints_to_custom(keypoints, descriptors)

    def get_name(self) -> str:
        return "AKAZE"


def create_extractor(method: str = "sift", **kwargs) -> FeatureExtractor:
    """Factory to create feature extractors."""
    method = method.lower()
    if method == "sift":
        return SIFTExtractor(**kwargs)
    elif method == "orb":
        return ORBExtractor(**kwargs)
    elif method == "akaze":
        return AKAZEExtractor(**kwargs)
    else:
        raise ValueError(f"Unknown feature extractor: {method}")
