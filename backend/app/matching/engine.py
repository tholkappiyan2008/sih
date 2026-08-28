"""Lunar Registration System - Correspondence Matching Engine"""
import numpy as np
import cv2
from typing import List, Tuple, Optional
from ..features.base import Keypoint, FeatureExtractor, create_extractor
from ..models.schemas import MatchPoint, CorrespondenceSet, MatchingMethod
from ..core.config import get_config


class CorrespondenceMatcher:
    """Unified correspondence matching with multiple strategies."""

    def __init__(self, config=None):
        self.config = config or get_config().matching

    def match_classical(self,
                        source_keypoints: List[Keypoint],
                        source_descriptors: np.ndarray,
                        reference_keypoints: List[Keypoint],
                        reference_descriptors: np.ndarray,
                        method: str = "sift") -> List[MatchPoint]:
        """Classical descriptor-based matching with ratio test and mutual check."""
        if source_descriptors is None or reference_descriptors is None:
            return []
        if len(source_keypoints) == 0 or len(reference_keypoints) == 0:
            return []
        if len(source_descriptors) == 0 or len(reference_descriptors) == 0:
            return []

        # Choose matcher based on descriptor type
        is_binary = method.lower() in ("orb", "akaze")

        if is_binary:
            matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        else:
            matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)

        # KNN matching for ratio test
        try:
            raw_matches = matcher.knnMatch(
                source_descriptors.astype(np.float32),
                reference_descriptors.astype(np.float32),
                k=2
            )
        except cv2.error:
            return []

        ratio_threshold = self.config.classical.ratio_threshold
        candidates = []

        for match_pair in raw_matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < ratio_threshold * n.distance:
                    candidates.append(m)

        # Mutual nearest neighbor check
        if self.config.classical.mutual_check:
            candidates = self._mutual_check(
                candidates, source_descriptors, reference_descriptors, is_binary
            )

        # Convert to MatchPoint format
        matches = []
        for m in candidates:
            src_idx = m.queryIdx
            ref_idx = m.trainIdx
            confidence = 1.0 - (m.distance / max(
                np.linalg.norm(source_descriptors[src_idx].astype(np.float64)),
                np.linalg.norm(reference_descriptors[ref_idx].astype(np.float64)),
                1e-10
            ))
            confidence = max(0.0, min(1.0, confidence))

            match_point = MatchPoint(
                source_x=float(source_keypoints[src_idx].x),
                source_y=float(source_keypoints[src_idx].y),
                reference_x=float(reference_keypoints[ref_idx].x),
                reference_y=float(reference_keypoints[ref_idx].y),
                confidence=confidence,
                descriptor_distance=float(m.distance)
            )
            matches.append(match_point)

        return matches

    def _mutual_check(self, matches, src_desc, ref_desc, is_binary):
        """Apply mutual nearest neighbor consistency check."""
        if is_binary:
            matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        else:
            matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)

        try:
            reverse_matches = matcher.knnMatch(
                ref_desc.astype(np.float32),
                src_desc.astype(np.float32),
                k=1
            )
        except cv2.error:
            return matches

        # Build reverse map: for each reference point, what's its best source match?
        reverse_best = {}
        for i, match_list in enumerate(reverse_matches):
            if len(match_list) > 0:
                reverse_best[i] = match_list[0].trainIdx

        mutual = []
        for m in matches:
            ref_idx = m.trainIdx
            if ref_idx in reverse_best and reverse_best[ref_idx] == m.queryIdx:
                mutual.append(m)

        return mutual

    def filter_spatial_distribution(self,
                                    matches: List[MatchPoint],
                                    image_width: int,
                                    image_height: int,
                                    grid_rows: int = None,
                                    grid_cols: int = None
                                    ) -> Tuple[List[MatchPoint], float]:
        """Filter matches for spatial distribution across the image.

        Returns:
            Tuple of (filtered_matches, coverage_score)
        """
        config = get_config().spatial_distribution
        grid_rows = grid_rows or config.grid_rows
        grid_cols = grid_cols or config.grid_cols

        if not matches:
            return [], 0.0

        cell_w = image_width / grid_cols
        cell_h = image_height / grid_rows

        # Group matches by grid cell
        grid = {}
        for i, m in enumerate(matches):
            # Use source image coordinates for grid assignment
            col = min(int(m.source_x / cell_w), grid_cols - 1)
            row = min(int(m.source_y / cell_h), grid_rows - 1)
            cell_key = f"{row}_{col}"
            m.grid_cell = cell_key

            if cell_key not in grid:
                grid[cell_key] = []
            grid[cell_key].append((i, m))

        # Calculate coverage
        total_cells = grid_rows * grid_cols
        occupied_cells = len(grid)
        coverage = occupied_cells / total_cells

        # Keep best matches per cell (sorted by confidence)
        filtered = []
        min_per_cell = config.min_matches_per_cell
        for cell_key, cell_matches in grid.items():
            cell_matches.sort(key=lambda x: x[1].confidence, reverse=True)
            # Keep at least min_per_cell, but prefer spatial distribution
            keep = max(min_per_cell, len(cell_matches) // max(1, len(grid) // total_cells))
            for _, match in cell_matches[:keep]:
                filtered.append(match)

        return filtered, coverage

    def compute_spatial_coverage(self, matches: List[MatchPoint],
                                 image_width: int,
                                 image_height: int,
                                 grid_rows: int = 4,
                                 grid_cols: int = 4) -> float:
        """Compute spatial coverage score [0, 1]."""
        if not matches:
            return 0.0

        cell_w = image_width / grid_cols
        cell_h = image_height / grid_rows
        occupied = set()

        for m in matches:
            col = min(int(m.source_x / cell_w), grid_cols - 1)
            row = min(int(m.source_y / cell_h), grid_rows - 1)
            occupied.add(f"{row}_{col}")

        return len(occupied) / (grid_rows * grid_cols)

    def auto_match(self,
                   source_image: np.ndarray,
                   reference_image: np.ndarray,
                   source_keypoints: List[Keypoint],
                   source_descriptors: np.ndarray,
                   reference_keypoints: List[Keypoint],
                   reference_descriptors: np.ndarray,
                   detector_name: str = "sift") -> CorrespondenceSet:
        """Auto matching strategy: classical first, then evaluate quality."""
        config = get_config().matching

        # Run classical matching
        matches = self.match_classical(
            source_keypoints, source_descriptors,
            reference_keypoints, reference_descriptors,
            method=detector_name
        )

        # Evaluate quality
        threshold = config.classical_threshold
        sufficient = len(matches) >= threshold

        method_used = "classical"

        # If not sufficient and deep fallback is enabled
        if not sufficient and config.fallback_to_deep:
            # TODO: Try deep matcher when models are available
            method_used = "classical_fallback"

        return CorrespondenceSet(
            matches=matches,
            total_candidate_matches=len(matches),
            inlier_count=0,  # Will be set after RANSAC
            used_method=method_used
        )
