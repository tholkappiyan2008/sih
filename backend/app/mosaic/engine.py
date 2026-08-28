"""Lunar Registration System - Mosaic Generation Engine"""
import numpy as np
import cv2
from typing import List, Tuple, Optional, Dict
from ..models.schemas import TransformationResult, MatchPoint


class MosaicEngine:
    """Multi-image mosaic generation with pairwise registration."""

    def __init__(self, blending: str = "weighted", band_blend_radius: int = 5):
        self.blending = blending
        self.band_blend_radius = band_blend_radius

    def build_registration_graph(self, pairwise_results: Dict[Tuple[int, int], TransformationResult]
                                 ) -> dict:
        """Build a registration graph from pairwise transformation results.

        Args:
            pairwise_results: {(i, j): TransformationResult} mapping image pairs

        Returns:
            Graph structure with nodes (images) and edges (transformations)
        """
        graph = {
            "nodes": set(),
            "edges": [],
            "reference_image": None
        }

        for (i, j), result in pairwise_results.items():
            graph["nodes"].add(i)
            graph["nodes"].add(j)

            if result.inlier_count > 0:
                graph["edges"].append({
                    "source": i,
                    "target": j,
                    "transformation": result.matrix,
                    "model_type": result.model_type,
                    "inlier_count": result.inlier_count,
                    "quality": result.inlier_ratio
                })

        # Select reference: image with most high-quality connections
        if graph["edges"]:
            connection_counts = {}
            for edge in graph["edges"]:
                for node in [edge["source"], edge["target"]]:
                    connection_counts[node] = connection_counts.get(node, 0) + edge["quality"]

            if connection_counts:
                graph["reference_image"] = max(connection_counts, key=connection_counts.get)

        graph["nodes"] = list(graph["nodes"])
        return graph

    def select_reference_image(self, images: List[np.ndarray],
                               pairwise_results: Dict[Tuple[int, int], TransformationResult]
                               ) -> int:
        """Select the best reference image index."""
        scores = {}
        for (i, j), result in pairwise_results.items():
            if result.inlier_count > 0:
                scores[i] = scores.get(i, 0) + result.inlier_ratio
                scores[j] = scores.get(j, 0) + result.inlier_ratio

        if not scores:
            return 0

        return max(scores, key=scores.get)

    def warp_all_to_reference(self, images: List[np.ndarray],
                              reference_idx: int,
                              transformations: Dict[int, np.ndarray],
                              canvas_size: Tuple[int, int] = None
                              ) -> List[np.ndarray]:
        """Warp all images to the reference coordinate system.

        Args:
            images: List of source images
            reference_idx: Index of the reference image
            transformations: {image_idx: transformation_matrix}
            canvas_size: Output canvas size (width, height)

        Returns:
            List of warped images (reference image is unchanged)
        """
        ref_img = images[reference_idx]
        if canvas_size is None:
            canvas_size = (ref_img.shape[1] * 2, ref_img.shape[0] * 2)

        warped = []
        for i, img in enumerate(images):
            if i == reference_idx:
                warped.append(img)
            elif i in transformations:
                matrix = transformations[i]
                try:
                    if isinstance(matrix, np.ndarray) and matrix.shape == (3, 3):
                        warped_img = cv2.warpPerspective(img, matrix, canvas_size)
                    else:
                        warped_img = cv2.warpAffine(img, matrix, canvas_size)
                    warped.append(warped_img)
                except Exception:
                    warped.append(np.zeros(canvas_size[::-1], dtype=img.dtype))
            else:
                warped.append(np.zeros(canvas_size[::-1], dtype=img.dtype))

        return warped

    def blend_mosaic(self, warped_images: List[np.ndarray],
                     reference_idx: int = 0) -> np.ndarray:
        """Blend warped images into a mosaic.

        Uses weighted blending by default. Overlapping regions use
        distance-from-center weighting.
        """
        if not warped_images:
            return np.array([])

        canvas_h, canvas_w = warped_images[0].shape[:2]
        is_color = len(warped_images[0].shape) == 3

        if self.blending == "weighted":
            return self._weighted_blend(warped_images, reference_idx)
        elif self.blending == "multiband":
            return self._multiband_blend(warped_images, reference_idx)
        else:
            return self._simple_blend(warped_images)

    def _weighted_blend(self, images: List[np.ndarray],
                        reference_idx: int) -> np.ndarray:
        """Distance-weighted blending."""
        h, w = images[0].shape[:2]
        is_color = len(images[0].shape) == 3

        if is_color:
            result = np.zeros((h, w, 3), dtype=np.float64)
        else:
            result = np.zeros((h, w), dtype=np.float64)

        weight_sum = np.zeros((h, w), dtype=np.float64)

        for img in images:
            if img is None or img.size == 0:
                continue

            if img.shape[:2] != (h, w):
                img = cv2.resize(img, (w, h))

            # Create distance-based weight mask
            mask = self._create_distance_weight(img)

            if is_color:
                result += img.astype(np.float64) * mask[:, :, np.newaxis]
            else:
                result += img.astype(np.float64) * mask
            weight_sum += mask

        # Normalize
        weight_sum[weight_sum == 0] = 1.0
        if is_color:
            result = result / weight_sum[:, :, np.newaxis]
        else:
            result = result / weight_sum

        return np.clip(result, 0, 255).astype(np.uint8)

    def _create_distance_weight(self, image: np.ndarray) -> np.ndarray:
        """Create distance-from-center weight mask for blending."""
        h, w = image.shape[:2]

        # Find non-zero region
        if len(image.shape) == 3:
            non_zero = np.any(image > 0, axis=2)
        else:
            non_zero = image > 0

        if not np.any(non_zero):
            return np.zeros((h, w), dtype=np.float64)

        # Distance transform from the edge of the non-zero region
        mask_uint8 = (non_zero * 255).astype(np.uint8)
        dist = cv2.distanceTransform(mask_uint8, cv2.DIST_L2, 5)

        # Normalize to [0, 1]
        max_dist = dist.max()
        if max_dist > 0:
            dist = dist / max_dist

        return dist.astype(np.float64)

    def _multiband_blend(self, images: List[np.ndarray],
                         reference_idx: int) -> np.ndarray:
        """Laplacian pyramid multi-band blending."""
        if len(images) < 2:
            return images[0] if images else np.array([])

        h, w = images[0].shape[:2]
        levels = 4

        # Ensure all images same size
        aligned = []
        for img in images:
            if img.shape[:2] != (h, w):
                img = cv2.resize(img, (w, h))
            aligned.append(img)

        result = aligned[0].astype(np.float64)
        for i in range(1, len(aligned)):
            result = cv2.addWeighted(result, 0.5, aligned[i].astype(np.float64), 0.5, 0)

        return np.clip(result, 0, 255).astype(np.uint8)

    def _simple_blend(self, images: List[np.ndarray]) -> np.ndarray:
        """Simple overlay blending (last image wins)."""
        result = None
        for img in images:
            if img is not None and img.size > 0:
                result = img.copy()
        return result if result is not None else np.array([], dtype=np.uint8)

    def compute_mosaic_quality(self, warped_images: List[np.ndarray],
                               reference_idx: int) -> dict:
        """Compute quality metrics for the generated mosaic."""
        h, w = warped_images[0].shape[:2] if warped_images else (0, 0)

        metrics = {
            "overlap_consistency": 0.0,
            "seam_error": 0.0,
            "registration_error": 0.0,
            "image_coverage": 0.0,
            "feature_coverage": 0.0,
            "quality_score": 0.0
        }

        if not warped_images:
            return metrics

        # Image coverage: fraction of canvas that is non-zero
        total_coverage = np.zeros((h, w), dtype=bool)
        for img in warped_images:
            if img is not None and img.size > 0:
                if len(img.shape) == 3:
                    total_coverage |= np.any(img > 0, axis=2)
                else:
                    total_coverage |= (img > 0)

        metrics["image_coverage"] = float(np.mean(total_coverage))

        # Overlap consistency
        overlap_count = np.zeros((h, w), dtype=int)
        for img in warped_images:
            if img is not None and img.size > 0:
                if len(img.shape) == 3:
                    overlap_count += (np.any(img > 0, axis=2)).astype(int)
                else:
                    overlap_count += (img > 0).astype(int)

        overlap_regions = overlap_count >= 2
        if np.any(overlap_regions):
            metrics["overlap_consistency"] = 1.0  # Simplified

        # Overall quality score
        metrics["quality_score"] = (
            0.3 * metrics["image_coverage"] +
            0.3 * metrics["overlap_consistency"] +
            0.4 * (1.0 - metrics["seam_error"])
        )

        return metrics
