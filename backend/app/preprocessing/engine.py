"""Lunar Registration System - Image Preprocessing Engine"""
import numpy as np
import cv2
from typing import Tuple, Optional, List
from ..core.config import get_config


class PreprocessingEngine:
    """Multi-strategy image preprocessing for lunar images."""

    def __init__(self, config=None):
        self.config = config or get_config().preprocessing

    def normalize_intensity(self, image: np.ndarray,
                            method: str = None) -> np.ndarray:
        """Normalize image intensity."""
        method = method or self.config.normalization.method
        img = image.copy().astype(np.float64)

        if method == "minmax":
            vmin, vmax = img.min(), img.max()
            if vmax - vmin < 1e-10:
                return np.zeros_like(img, dtype=np.float32)
            img = (img - vmin) / (vmax - vmin)

        elif method == "zscore":
            mean, std = img.mean(), img.std()
            if std < 1e-10:
                return np.zeros_like(img, dtype=np.float32)
            img = (img - mean) / std

        elif method == "percentile":
            plow = self.config.normalization.percentile_low
            phigh = self.config.normalization.percentile_high
            p_min = np.percentile(img, plow)
            p_max = np.percentile(img, phigh)
            if p_max - p_min < 1e-10:
                return np.zeros_like(img, dtype=np.float32)
            img = np.clip(img, p_min, p_max)
            img = (img - p_min) / (p_max - p_min)

        return img.astype(np.float32)

    def apply_clahe(self, image: np.ndarray,
                    clip_limit: float = None,
                    grid_size: int = None) -> np.ndarray:
        """Apply Contrast Limited Adaptive Histogram Equalization."""
        clip_limit = clip_limit or self.config.contrast.clahe_clip_limit
        grid_size = grid_size or self.config.contrast.clahe_grid_size

        # Convert to 8-bit for CLAHE if needed
        if image.dtype != np.uint8:
            img_display = self._to_display_uint8(image)
        else:
            img_display = image

        clahe = cv2.createCLAHE(
            clipLimit=clip_limit,
            tileGridSize=(grid_size, grid_size)
        )

        if len(img_display.shape) == 3:
            # Apply to L channel in LAB space
            lab = cv2.cvtColor(img_display, cv2.COLOR_BGR2LAB)
            lab[:, :, 0] = clahe.apply(lab[:, :, 0])
            result = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        else:
            result = clahe.apply(img_display)

        return result

    def apply_gamma_correction(self, image: np.ndarray,
                               gamma: float = None) -> np.ndarray:
        """Apply gamma correction."""
        gamma = gamma or self.config.contrast.gamma_value
        if gamma == 1.0:
            return image.copy()

        img = self.normalize_intensity(image, method="minmax")
        img = np.power(np.clip(img, 0, 1), gamma)
        return (img * 255).astype(np.uint8) if image.dtype == np.uint8 else img

    def denoise(self, image: np.ndarray,
                method: str = None,
                strength: float = None) -> np.ndarray:
        """Apply denoising."""
        method = method or self.config.denoising.method
        strength = strength or self.config.denoising.strength

        if not self.config.denoising.enabled:
            return image.copy()

        if method == "gaussian":
            ksize = int(strength * 2) * 2 + 1  # Ensure odd
            return cv2.GaussianBlur(image, (ksize, ksize), 0)
        elif method == "bilateral":
            return cv2.bilateralFilter(image, 9, 75, 75)
        elif method == "nlm":
            if image.dtype != np.uint8:
                image = self._to_display_uint8(image)
            return cv2.fastNlMeansDenoising(image, None, strength, 7, 21)

        return image.copy()

    def handle_invalid_values(self, image: np.ndarray,
                              invalid_values: List[int] = None,
                              replace_with: int = 0) -> Tuple[np.ndarray, np.ndarray]:
        """Handle invalid pixel values (e.g., 0 or 65535 in lunar images).

        Returns:
            Tuple of (cleaned_image, valid_mask)
        """
        if invalid_values is None:
            # Auto-detect: assume 0 is invalid for lunar images
            invalid_values = [0]

        mask = np.ones(image.shape[:2], dtype=np.uint8)
        for val in invalid_values:
            if len(image.shape) == 3:
                channel_invalid = np.any(image == val, axis=2)
            else:
                channel_invalid = (image == val)
            mask[channel_invalid] = 0

        # Compute fill value from valid pixels
        if np.any(mask == 1):
            if len(image.shape) == 3:
                valid_pixels = image[mask == 1]
            else:
                valid_pixels = image[mask == 1]
            fill_value = replace_with if replace_with != 0 else int(np.median(valid_pixels))
        else:
            fill_value = 128  # Fallback when all pixels are invalid

        result = image.copy()
        if len(result.shape) == 3:
            for ch in range(result.shape[2]):
                result[:, :, ch][mask == 0] = fill_value
        else:
            result[mask == 0] = fill_value

        return result, mask

    def build_pyramid(self, image: np.ndarray,
                      levels: int = None,
                      scale_factor: float = None) -> List[np.ndarray]:
        """Build Gaussian pyramid for multi-scale processing.

        Returns:
            List of images from finest (original) to coarsest.
        """
        levels = levels or get_config().pyramid.levels
        scale_factor = scale_factor or get_config().pyramid.scale_factor

        pyramid = [image]
        current = image

        for i in range(1, levels):
            if current.shape[0] < 32 or current.shape[1] < 32:
                break
            downsampled = cv2.pyrDown(current)
            if current.shape[0] > 32 and current.shape[1] > 32:
                # Reconstruct and compute residual (Laplacian)
                upsampled = cv2.pyrUp(downsampled,
                                      dstsize=(current.shape[1], current.shape[0]))
            current = downsampled
            pyramid.append(current)

        return pyramid

    def build_laplacian_pyramid(self, image: np.ndarray,
                                levels: int = None) -> List[np.ndarray]:
        """Build Laplacian pyramid for multi-band blending."""
        levels = levels or get_config().pyramid.levels
        gaussian = self.build_pyramid(image, levels)

        laplacian = []
        for i in range(len(gaussian) - 1):
            expanded = cv2.pyrUp(gaussian[i + 1],
                                 dstsize=(gaussian[i].shape[1], gaussian[i].shape[0]))
            lap = cv2.subtract(gaussian[i], expanded)
            laplacian.append(lap)

        laplacian.append(gaussian[-1])
        return laplacian

    def preprocess_for_matching(self, image: np.ndarray,
                                handle_invalid: bool = True,
                                invalid_values: List[int] = None,
                                apply_contrast: bool = None,
                                apply_denoise: bool = None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Full preprocessing pipeline for feature matching.

        Returns:
            Tuple of (processed_image, valid_mask)
        """
        apply_contrast = apply_contrast if apply_contrast is not None else self.config.contrast.clahe
        apply_denoise = apply_denoise if apply_denoise is not None else self.config.denoising.enabled

        mask = None
        result = image.copy()

        # Handle invalid values
        if handle_invalid:
            result, mask = self.handle_invalid_values(result, invalid_values)

        # Ensure float for processing
        if result.dtype == np.uint16 or result.dtype == np.int32:
            result = result.astype(np.float64)

        # Normalize
        result = self.normalize_intensity(result)

        # Denoise if requested
        if apply_denoise:
            result = self.denoise(result)

        # CLAHE contrast enhancement
        if apply_contrast:
            result_uint8 = self._to_display_uint8(result)
            result_uint8 = self.apply_clahe(result_uint8)
            result = result_uint8.astype(np.float32) / 255.0

        # Gamma correction
        if self.config.contrast.gamma_correction:
            result = self.apply_gamma_correction(result)

        # Convert to uint8 for feature detection
        result = self._to_display_uint8(result)

        return result, mask

    def _to_display_uint8(self, image: np.ndarray) -> np.ndarray:
        """Convert any image to displayable uint8."""
        if image.dtype == np.uint8:
            return image

        img = image.astype(np.float64)
        vmin, vmax = img.min(), img.max()

        if vmax - vmin < 1e-10:
            return np.zeros_like(img, dtype=np.uint8)

        img = (img - vmin) / (vmax - vmin) * 255.0
        return np.clip(img, 0, 255).astype(np.uint8)

    def create_overlay(self, reference: np.ndarray,
                       registered: np.ndarray,
                       opacity: float = 0.5) -> np.ndarray:
        """Create alpha-blended overlay of reference and registered images."""
        ref = self._to_display_uint8(reference)
        reg = self._to_display_uint8(registered)

        # Ensure same size
        if ref.shape != reg.shape:
            reg = cv2.resize(reg, (ref.shape[1], ref.shape[0]))

        # Convert grayscale to BGR for color overlay
        if len(ref.shape) == 2:
            ref = cv2.cvtColor(ref, cv2.COLOR_GRAY2BGR)
        if len(reg.shape) == 2:
            reg = cv2.cvtColor(reg, cv2.COLOR_GRAY2BGR)

        blended = cv2.addWeighted(ref, 1 - opacity, reg, opacity, 0)
        return blended

    def create_checkerboard(self, reference: np.ndarray,
                            registered: np.ndarray,
                            block_size: int = 64) -> np.ndarray:
        """Create checkerboard comparison visualization."""
        ref = self._to_display_uint8(reference)
        reg = self._to_display_uint8(registered)

        if ref.shape != reg.shape:
            reg = cv2.resize(reg, (ref.shape[1], ref.shape[0]))

        h, w = ref.shape[:2]
        checker = np.zeros_like(ref)

        for i in range(0, h, block_size):
            for j in range(0, w, block_size):
                is_white = ((i // block_size) + (j // block_size)) % 2 == 0
                if is_white:
                    checker[i:i+block_size, j:j+block_size] = \
                        ref[i:i+block_size, j:j+block_size]
                else:
                    checker[i:i+block_size, j:j+block_size] = \
                        reg[i:i+block_size, j:j+block_size]

        return checker

    def create_difference_image(self, reference: np.ndarray,
                                registered: np.ndarray) -> np.ndarray:
        """Create absolute difference image."""
        ref = self._to_display_uint8(reference)
        reg = self._to_display_uint8(registered)

        if ref.shape != reg.shape:
            reg = cv2.resize(reg, (ref.shape[1], ref.shape[0]))

        diff = cv2.absdiff(ref, reg)
        return diff
