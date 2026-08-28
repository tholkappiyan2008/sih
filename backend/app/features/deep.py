"""Lunar Registration System - Deep Feature Engine

Provides adapter interfaces for learned feature extractors.
Models are lazily loaded and use GPU when available.
"""
import numpy as np
from typing import List, Tuple, Optional
from ..features.base import FeatureExtractor, Keypoint
from ..core.config import get_config


class DeepFeatureExtractor(FeatureExtractor):
    """Base class for deep/learned feature extractors.

    Uses lazy loading to avoid loading models until needed.
    """

    def __init__(self):
        self._model = None
        self._device = None
        self._loaded = False

    def _ensure_loaded(self):
        """Lazy model loading."""
        if self._loaded:
            return True
        try:
            import torch
            self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self._load_model()
            self._loaded = True
            return True
        except ImportError:
            print("PyTorch not available. Deep features disabled.")
            return False

    def _load_model(self):
        """Override in subclasses to load the actual model."""
        raise NotImplementedError

    def detect_and_compute(self, image: np.ndarray
                           ) -> Tuple[List[Keypoint], Optional[np.ndarray]]:
        if not self._ensure_loaded():
            return [], None

        if len(image.shape) == 3:
            gray = np.mean(image, axis=2).astype(np.float32)
        else:
            gray = image.astype(np.float32)

        return self._extract_features(gray)

    def _extract_features(self, gray: np.ndarray
                          ) -> Tuple[List[Keypoint], Optional[np.ndarray]]:
        raise NotImplementedError


class SuperPointExtractor(DeepFeatureExtractor):
    """SuperPoint feature extractor adapter.

    Requires: torch, the SuperPoint implementation.
    """

    def __init__(self, nms_radius: int = 4, max_keypoints: int = 5000):
        super().__init__()
        self.nms_radius = nms_radius
        self.max_keypoints = max_keypoints

    def _load_model(self):
        try:
            from SuperPointPretrainedNetwork import SuperPointFrontend
            self._model = SuperPointFrontend(
                weights_path="ml/models/superpoint_v1.pth",
                nms_radius=self.nms_radius,
                max_num_keypoints=self.max_keypoints,
                device=str(self._device)
            )
        except ImportError:
            print("SuperPoint not available. Using fallback.")
            self._model = None

    def _extract_features(self, gray: np.ndarray):
        if self._model is None:
            return [], None

        try:
            import torch
            img_tensor = torch.from_numpy(gray).unsqueeze(0).unsqueeze(0).float()
            img_tensor = img_tensor.to(self._device) / 255.0

            with torch.no_grad():
                pts, desc, _ = self._model.run(img_tensor)

            if pts is None or len(pts) == 0:
                return [], None

            keypoints = []
            for i in range(len(pts)):
                kp = Keypoint(
                    x=float(pts[i][0]),
                    y=float(pts[i][1]),
                    size=1.0,
                    response=1.0,
                    descriptor=desc[i] if desc is not None else None
                )
                keypoints.append(kp)

            return keypoints, desc

        except Exception as e:
            print(f"SuperPoint inference failed: {e}")
            return [], None

    def get_name(self) -> str:
        return "SuperPoint"


class LoFTRExtractor(DeepFeatureExtractor):
    """LoFTR (Detector-free Local Feature Matching) adapter.

    LoFTR provides dense correspondences without keypoint detection.
    Requires: torch, LoFTR implementation.
    """

    def __init__(self, max_num_keypoints: int = 5000):
        super().__init__()
        self.max_num_keypoints = max_num_keypoints

    def _load_model(self):
        try:
            from loftr import LoFTR, Dynamic4DConf
            self._model = LoFTR(config=Dynamic4DConf())
            self._model.load_state_dict(
                torch.hub.load_state_dict_from_url(
                    "https://github.com/zju3dv/LoFTR/releases/download/v0.1_aws/indoor_ds_new.ckpt"
                )
            )
            self._model = self._model.to(self._device)
            self._model.eval()
        except (ImportError, Exception) as e:
            print(f"LoFTR not available: {e}")
            self._model = None

    def detect_and_compute(self, image1: np.ndarray,
                           image2: np.ndarray = None):
        """For LoFTR, we need both images at once for joint matching."""
        if not self._ensure_loaded():
            return [], None

        # LoFTR is used differently - returns correspondences directly
        # This is a simplified adapter
        pass

    def _extract_features(self, gray: np.ndarray):
        # LoFTR doesn't produce traditional keypoints/descriptors
        # It directly produces correspondences between image pairs
        return [], None

    def get_name(self) -> str:
        return "LoFTR"


class DeepFeatureAdapter:
    """Unified interface for deep feature extractors.

    Supports lazy loading and automatic GPU detection.
    """

    def __init__(self, model_name: str = "superpoint"):
        self.model_name = model_name.lower()
        self._extractor = None

    def get_extractor(self) -> FeatureExtractor:
        """Get the deep feature extractor (lazy loaded)."""
        if self._extractor is not None:
            return self._extractor

        if self.model_name == "superpoint":
            self._extractor = SuperPointExtractor()
        elif self.model_name == "loftr":
            self._extractor = LoFTRExtractor()
        else:
            raise ValueError(f"Unknown deep model: {self.model_name}")

        return self._extractor

    def is_available(self) -> bool:
        """Check if the deep model is available."""
        try:
            import torch
            return True
        except ImportError:
            return False


def create_deep_extractor(model_name: str = "superpoint") -> Optional[FeatureExtractor]:
    """Factory to create deep feature extractors.

    Returns None if PyTorch is not available.
    """
    adapter = DeepFeatureAdapter(model_name)
    if adapter.is_available():
        return adapter.get_extractor()
    return None
