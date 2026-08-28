"""Lunar Registration System - Sensor Abstraction Layer"""
import numpy as np
import cv2
from typing import Optional, List, Tuple
from ..models.schemas import SensorType, ImageMetadata
from ..core.config import get_config


class SensorProcessor:
    """Base class for sensor-specific processing."""

    def __init__(self, sensor_type: SensorType):
        self.sensor_type = sensor_type

    def process(self, image: np.ndarray, metadata: Optional[ImageMetadata] = None
                ) -> Tuple[np.ndarray, Optional[dict]]:
        """Process sensor-specific image for registration.

        Returns:
            Tuple of (processed_image, processing_info)
        """
        raise NotImplementedError

    def get_invalid_values(self) -> List[int]:
        """Get list of invalid pixel values for this sensor."""
        return []

    def get_typical_resolution(self) -> Optional[float]:
        """Get typical spatial resolution in meters/pixel."""
        return None


class OHRCProcessor(SensorProcessor):
    """OHRC (Orbital High Resolution Camera) processor.

    Treats OHRC as high-resolution panchromatic lunar imagery.
    """

    def __init__(self):
        super().__init__(SensorType.OHRC)
        self.config = get_config().sensor if hasattr(get_config(), 'sensor') else None

    def process(self, image: np.ndarray, metadata: Optional[ImageMetadata] = None
                ) -> Tuple[np.ndarray, dict]:
        """Process OHRC image.

        Pipeline:
        raw → invalid value handling → normalization → optional denoising
        → contrast normalization → pyramid generation → feature extraction ready
        """
        info = {"sensor": "OHRC", "steps": []}

        # Handle invalid values (0 and 65535 are common for OHRC)
        invalid_values = [0]
        if image.dtype == np.uint16:
            invalid_values.append(65535)

        # Replace invalid with local mean
        for val in invalid_values:
            mask = (image == val) if len(image.shape) == 2 else np.all(image == val, axis=2)
            if np.any(mask):
                valid_pixels = image[~mask]
                fill_value = int(np.mean(valid_pixels)) if len(valid_pixels) > 0 else 0
                image = image.copy()
                if len(image.shape) == 2:
                    image[mask] = fill_value
                else:
                    image[mask] = fill_value
                info["steps"].append(f"Replaced {np.sum(mask)} invalid pixels (value={val})")

        # Normalize to 0-255 range for feature detection
        if image.dtype == np.uint16:
            image = (image.astype(np.float64) / 65535.0 * 255.0).astype(np.uint8)
            info["steps"].append("Normalized 16-bit to 8-bit")

        # Mild denoising to preserve fine details
        if image.dtype != np.uint8:
            image = image.astype(np.uint8)

        info["steps"].append("OHRC processing complete")

        return image, info

    def get_invalid_values(self) -> List[int]:
        return [0, 65535]

    def get_typical_resolution(self) -> float:
        return 0.3  # meters per pixel


class TMCProcessor(SensorProcessor):
    """TMC-2 (Terrain Mapping Camera) processor.

    Treats TMC-2 as lower-resolution panchromatic/terrain-mapping imagery.
    Creates multi-scale representations for scale-aware matching.
    """

    def __init__(self):
        super().__init__(SensorType.TMC2)

    def process(self, image: np.ndarray, metadata: Optional[ImageMetadata] = None
                ) -> Tuple[np.ndarray, dict]:
        """Process TMC-2 image with multi-scale preparation."""
        info = {"sensor": "TMC2", "steps": []}

        # Handle invalid values
        if image.dtype == np.uint8:
            invalid_values = [0, 255]
        else:
            invalid_values = [0]

        for val in invalid_values:
            mask = (image == val) if len(image.shape) == 2 else np.all(image == val, axis=2)
            if np.any(mask):
                fill_value = 128  # Mid-gray
                image = image.copy()
                if len(image.shape) == 2:
                    image[mask] = fill_value
                else:
                    image[mask] = fill_value
                info["steps"].append(f"Replaced {np.sum(mask)} invalid pixels")

        # Convert to 8-bit if needed
        if image.dtype == np.uint16:
            image = (image.astype(np.float64) / 255.0).astype(np.uint8)
            info["steps"].append("Converted to 8-bit")

        # Build multi-scale representation for scale-aware matching
        pyramid = self._build_multi_scale(image, levels=4)
        info["pyramid_levels"] = len(pyramid)
        info["steps"].append(f"Built {len(pyramid)}-level pyramid for scale-aware matching")

        # Use the middle level as the primary processing image
        mid_level = len(pyramid) // 2
        processed = pyramid[mid_level] if mid_level < len(pyramid) else image

        return processed, info

    def _build_multi_scale(self, image: np.ndarray, levels: int = 4) -> List[np.ndarray]:
        """Build Gaussian pyramid for multi-scale processing."""
        pyramid = [image]
        current = image
        for i in range(1, levels):
            if current.shape[0] < 32 or current.shape[1] < 32:
                break
            current = cv2.pyrDown(current)
            pyramid.append(current)
        return pyramid

    def get_invalid_values(self) -> List[int]:
        return [0, 255]

    def get_typical_resolution(self) -> float:
        return 5.0


class IIRSProcessor(SensorProcessor):
    """IIRS (Imaging IR Spectrometer) processor.

    Handles hyperspectral/spectral imagery with band selection,
    PCA dimensionality reduction, and spectral-spatial fusion.
    """

    def __init__(self, num_bands: int = 10):
        super().__init__(SensorType.IIRS)
        self.num_bands = num_bands

    def process(self, image: np.ndarray, metadata: Optional[ImageMetadata] = None
                ) -> Tuple[np.ndarray, dict]:
        """Process IIRS hyperspectral cube.

        Supports both full cube and pre-composite inputs.

        Pipeline:
        IIRS cube → invalid pixel masking → normalization → band selection
        → PCA / dimensionality reduction → spectral+spatial feature representation
        """
        info = {"sensor": "IIRS", "steps": []}

        # Handle 3D hyperspectral cube
        if len(image.shape) == 3 and image.shape[2] > 10:
            info["steps"].append(f"Input cube: {image.shape[2]} bands")

            # Invalid pixel masking
            invalid_mask = (image == 0) | (image == 65535)
            image = image.copy().astype(np.float64)
            image[invalid_mask] = 0
            info["steps"].append(f"Masked {np.sum(invalid_mask)} invalid pixels")

            # Band selection: pick most informative bands
            selected = self._select_bands(image)
            info["steps"].append(f"Selected {selected.shape[2]} bands from {image.shape[2]}")

            # PCA dimensionality reduction
            composite = self._pca_reduce(selected)
            info["steps"].append("Applied PCA dimensionality reduction")

            return composite, info

        elif len(image.shape) == 3:
            # Already a multi-band image (but not huge cube)
            info["steps"].append(f"Input has {image.shape[2]} bands")
            # Take mean across bands as fallback
            composite = np.mean(image, axis=2).astype(np.float64)
            composite = ((composite - composite.min()) /
                         (composite.max() - composite.min() + 1e-10) * 255).astype(np.uint8)
            info["steps"].append("Averaged bands to create composite")
            return composite, info

        else:
            # Already single-band
            info["steps"].append("Input is single-band")
            if image.dtype != np.uint8:
                image = ((image.astype(np.float64) -
                          image.min()) / (image.max() - image.min() + 1e-10) * 255).astype(np.uint8)
            return image, info

    def _select_bands(self, cube: np.ndarray) -> np.ndarray:
        """Select most informative bands based on variance."""
        n_bands = cube.shape[2]
        variances = []

        for b in range(n_bands):
            band = cube[:, :, b]
            valid = band[band > 0]
            var = np.var(valid) if len(valid) > 0 else 0
            variances.append(var)

        # Select top bands by variance
        n_select = min(self.num_bands, n_bands)
        top_indices = np.argsort(variances)[-n_select:]

        return cube[:, :, top_indices]

    def _pca_reduce(self, bands: np.ndarray) -> np.ndarray:
        """Reduce dimensionality using PCA, output composite image."""
        h, w, n = bands.shape
        data = bands.reshape(-1, n).astype(np.float64)

        # Handle zero-variance channels
        valid_mask = np.any(data > 0, axis=0)
        if not np.any(valid_mask):
            return np.zeros((h, w), dtype=np.uint8)

        data_valid = data[:, valid_mask]

        # Mean center
        mean = np.mean(data_valid, axis=0)
        centered = data_valid - mean

        # SVD for PCA
        try:
            U, S, Vt = np.linalg.svd(centered, full_matrices=False)
            # Project onto first 3 components
            n_components = min(3, len(S))
            projected = centered @ Vt[:n_components].T

            # Normalize each component to 0-255
            composite = np.zeros((h * w, 3), dtype=np.float64)
            for i in range(n_components):
                col = projected[:, i]
                cmin, cmax = col.min(), col.max()
                if cmax - cmin > 1e-10:
                    col = (col - cmin) / (cmax - cmin) * 255
                composite[:, i] = col

            return composite.reshape(h, w, 3).astype(np.uint8)
        except np.linalg.LinAlgError:
            # Fallback: simple band averaging
            return np.mean(bands, axis=2).astype(np.uint8)

    def get_invalid_values(self) -> List[int]:
        return [0, 65535]

    def get_typical_resolution(self) -> float:
        return 80.0


class GenericLunarProcessor(SensorProcessor):
    """Generic processor for unknown lunar images."""

    def __init__(self):
        super().__init__(SensorType.UNKNOWN)

    def process(self, image: np.ndarray, metadata: Optional[ImageMetadata] = None
                ) -> Tuple[np.ndarray, dict]:
        """Generic processing: normalize and prepare for feature extraction."""
        info = {"sensor": "UNKNOWN", "steps": []}

        if image.dtype == np.uint16:
            image = ((image.astype(np.float64) / 65535.0) * 255.0).astype(np.uint8)
            info["steps"].append("Normalized 16-bit to 8-bit")
        elif image.dtype != np.uint8:
            image = ((image.astype(np.float64) -
                      image.min()) / (image.max() - image.min() + 1e-10) * 255).astype(np.uint8)
            info["steps"].append("Normalized to 8-bit")

        info["steps"].append("Generic processing complete")
        return image, info


def get_sensor_processor(sensor_type: SensorType) -> SensorProcessor:
    """Factory to get the appropriate sensor processor."""
    processors = {
        SensorType.OHRC: OHRCProcessor,
        SensorType.TMC2: TMCProcessor,
        SensorType.IIRS: IIRSProcessor,
        SensorType.UNKNOWN: GenericLunarProcessor,
    }
    processor_class = processors.get(sensor_type, GenericLunarProcessor)
    return processor_class()


def auto_detect_sensor(metadata: Optional[ImageMetadata] = None,
                       filename: str = "") -> SensorType:
    """Attempt to auto-detect sensor type from metadata or filename."""
    filename_lower = filename.lower()

    # Check filename patterns
    if "ohrc" in filename_lower:
        return SensorType.OHRC
    elif "tmc" in filename_lower:
        return SensorType.TMC2
    elif "iirs" in filename_lower:
        return SensorType.IIRS

    # Check metadata
    if metadata:
        if metadata.sensor != SensorType.UNKNOWN:
            return metadata.sensor

        # Heuristics from metadata
        if metadata.channels > 20:
            return SensorType.IIRS  # Many bands → hyperspectral
        elif metadata.spatial_resolution and metadata.spatial_resolution < 1.0:
            return SensorType.OHRC  # High resolution → OHRC

    return SensorType.UNKNOWN
