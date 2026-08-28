"""Lunar Registration System - Sub-pixel Refinement Engine"""
import numpy as np
import cv2
from typing import List, Tuple
from ..models.schemas import MatchPoint
from ..core.config import get_config


class SubpixelRefiner:
    """Sub-pixel refinement for improved registration accuracy."""

    def __init__(self, config=None):
        self.config = config or get_config().subpixel

    def refine_matches(self, source_image: np.ndarray,
                       reference_image: np.ndarray,
                       matches: List[MatchPoint],
                       patch_size: int = None) -> List[MatchPoint]:
        """Refine match coordinates to sub-pixel accuracy.

        Uses local phase correlation on patches around each match point.
        """
        if not self.config.enabled:
            return matches

        patch_size = patch_size or self.config.patch_size
        half_patch = patch_size // 2

        refined = []
        for m in matches:
            try:
                new_src_x, new_src_y, new_ref_x, new_ref_y, success = \
                    self._refine_single_match(
                        source_image, reference_image,
                        m.source_x, m.source_y,
                        m.reference_x, m.reference_y,
                        half_patch
                    )

                if success:
                    refined.append(MatchPoint(
                        source_x=new_src_x,
                        source_y=new_src_y,
                        reference_x=new_ref_x,
                        reference_y=new_ref_y,
                        confidence=m.confidence,
                        is_inlier=m.is_inlier,
                        descriptor_distance=m.descriptor_distance,
                        grid_cell=m.grid_cell
                    ))
                else:
                    refined.append(m)
            except Exception:
                refined.append(m)

        return refined

    def _refine_single_match(self, src_img, ref_img,
                             src_x, src_y, ref_x, ref_y,
                             half_patch) -> Tuple[float, float, float, float, bool]:
        """Refine a single match point using phase correlation."""
        h_s, w_s = src_img.shape[:2]
        h_r, w_r = ref_img.shape[:2]

        # Extract patches
        sx1, sy1 = max(0, int(src_x) - half_patch), max(0, int(src_y) - half_patch)
        sx2, sy2 = min(w_s, sx1 + 2 * half_patch), min(h_s, sy1 + 2 * half_patch)
        rx1, ry1 = max(0, int(ref_x) - half_patch), max(0, int(ref_y) - half_patch)
        rx2, ry2 = min(w_r, rx1 + 2 * half_patch), min(h_r, ry1 + 2 * half_patch)

        if (sx2 - sx1) < 8 or (sy2 - sy1) < 8:
            return src_x, src_y, ref_x, ref_y, False

        src_patch = src_img[sy1:sy2, sx1:sx2].astype(np.float32)
        ref_patch = ref_img[ry1:ry2, rx1:rx2].astype(np.float32)

        if src_patch.size == 0 or ref_patch.size == 0:
            return src_x, src_y, ref_x, ref_y, False

        # Resize to same size
        target_size = (32, 32)
        src_patch = cv2.resize(src_patch, target_size)
        ref_patch = cv2.resize(ref_patch, target_size)

        # Phase correlation
        try:
            shift, response = cv2.phaseCorrelate(src_patch, ref_patch)

            if response > 0.1:  # Minimum confidence
                # Apply sub-pixel correction
                new_src_x = src_x + shift[0] * 0.5  # Scale back from resized
                new_src_y = src_y + shift[1] * 0.5
                return new_src_x, new_src_y, ref_x, ref_y, True
        except Exception:
            pass

        return src_x, src_y, ref_x, ref_y, False

    def quadratic_peak_fit(self, image: np.ndarray,
                           peak_x: float, peak_y: float,
                           window: int = 3) -> Tuple[float, float, bool]:
        """Refine a peak location using quadratic interpolation.

        Fits a parabola to the intensity values around the peak
        and returns the sub-pixel maximum location.
        """
        h, w = image.shape[:2]
        ix, iy = int(round(peak_x)), int(round(peak_y))

        if ix < 1 or ix >= w - 1 or iy < 1 or iy >= h - 1:
            return peak_x, peak_y, False

        # Fit parabola in x direction
        vals_x = image[iy, ix-1:ix+2].astype(np.float64)
        if len(vals_x) == 3 and vals_x[1] > vals_x[0] and vals_x[1] > vals_x[2]:
            denom = 2 * (vals_x[0] - 2 * vals_x[1] + vals_x[2])
            if abs(denom) > 1e-10:
                dx = (vals_x[0] - vals_x[2]) / denom
                peak_x = ix + np.clip(dx, -0.5, 0.5)

        # Fit parabola in y direction
        vals_y = image[iy-1:iy+2, ix].astype(np.float64)
        if len(vals_y) == 3 and vals_y[1] > vals_y[0] and vals_y[1] > vals_y[2]:
            denom = 2 * (vals_y[0] - 2 * vals_y[1] + vals_y[2])
            if abs(denom) > 1e-10:
                dy = (vals_y[0] - vals_y[2]) / denom
                peak_y = iy + np.clip(dy, -0.5, 0.5)

        return peak_x, peak_y, True
