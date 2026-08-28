"""Lunar Registration System - Evaluation Engine"""
import numpy as np
from typing import List, Optional
from ..models.schemas import MatchPoint, EvaluationMetrics
from ..core.config import get_config


class EvaluationEngine:
    """Compute registration quality metrics."""

    def __init__(self, config=None):
        self.config = config or get_config().evaluation

    def evaluate(self, matches: List[MatchPoint],
                 inlier_mask: List[bool],
                 residuals: List[float],
                 image_width: int,
                 image_height: int,
                 runtime_seconds: float = 0.0) -> EvaluationMetrics:
        """Compute all evaluation metrics."""
        metrics = EvaluationMetrics(runtime_seconds=runtime_seconds)

        if not matches:
            return metrics

        total = len(matches)
        inlier_count = sum(1 for m in inlier_mask if m) if inlier_mask else 0

        metrics.inlier_count = inlier_count
        metrics.inlier_ratio = inlier_count / max(total, 1)

        # RMSE
        if residuals and self.config.compute_rmse:
            metrics.rmse = float(np.sqrt(np.mean(np.array(residuals) ** 2)))
            metrics.registration_residual = float(np.mean(np.abs(residuals)))

        # MAE
        if residuals and self.config.compute_mae:
            metrics.mae = float(np.mean(np.abs(residuals)))

        # Average confidence
        inlier_matches = [m for m, is_in in zip(matches, inlier_mask) if is_in] if inlier_mask else matches
        if inlier_matches:
            metrics.match_confidence_avg = float(np.mean([m.confidence for m in inlier_matches]))

        # Spatial coverage
        if self.config.compute_coverage:
            metrics.spatial_coverage = self._compute_spatial_coverage(
                matches, image_width, image_height
            )

        return metrics

    def _compute_spatial_coverage(self, matches: List[MatchPoint],
                                  width: int, height: int,
                                  grid_rows: int = 4, grid_cols: int = 4) -> float:
        """Compute what fraction of image grid cells contain at least one match."""
        if not matches:
            return 0.0

        cell_w = width / grid_cols
        cell_h = height / grid_rows
        occupied = set()

        for m in matches:
            col = min(int(m.source_x / cell_w), grid_cols - 1)
            row = min(int(m.source_y / cell_h), grid_rows - 1)
            occupied.add((row, col))

        return len(occupied) / (grid_rows * grid_cols)

    def compute_rmse_from_correspondences(self,
                                          predicted: List[tuple],
                                          ground_truth: List[tuple]) -> float:
        """Compute RMSE between predicted and ground-truth correspondences."""
        if not predicted or not ground_truth or len(predicted) != len(ground_truth):
            return float('inf')

        errors = []
        for pred, gt in zip(predicted, ground_truth):
            err = np.sqrt((pred[0] - gt[0]) ** 2 + (pred[1] - gt[1]) ** 2)
            errors.append(err)

        return float(np.sqrt(np.mean(np.array(errors) ** 2)))

    def benchmark_scale_invariance(self, results_by_scale: dict) -> dict:
        """Evaluate registration quality across different scale ratios.

        Args:
            results_by_scale: {scale_ratio: EvaluationMetrics}
        """
        chart_data = {
            "scale_ratios": [],
            "rmse_values": [],
            "inlier_ratios": []
        }

        for scale, metrics in sorted(results_by_scale.items()):
            chart_data["scale_ratios"].append(scale)
            chart_data["rmse_values"].append(metrics.rmse)
            chart_data["inlier_ratios"].append(metrics.inlier_ratio)

        return chart_data

    def benchmark_illumination(self, results_by_illumination: dict) -> dict:
        """Evaluate registration quality across illumination changes."""
        chart_data = {
            "illumination_factors": [],
            "rmse_values": [],
            "inlier_ratios": []
        }

        for factor, metrics in sorted(results_by_illumination.items()):
            chart_data["illumination_factors"].append(factor)
            chart_data["rmse_values"].append(metrics.rmse)
            chart_data["inlier_ratios"].append(metrics.inlier_ratio)

        return chart_data
