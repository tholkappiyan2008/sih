"""Lunar Registration System - Geometric Registration Engine"""
import numpy as np
import cv2
from typing import Tuple, Optional, List
from ..models.schemas import MatchPoint, TransformationResult, RegistrationModel
from ..core.config import get_config


class RegistrationEngine:
    """Geometric registration with multiple transformation models and RANSAC."""

    def __init__(self, config=None):
        self.config = config or get_config().ransac

    def estimate_transformation(self,
                                matches: List[MatchPoint],
                                model: str = "auto",
                                image_width: int = None,
                                image_height: int = None
                                ) -> TransformationResult:
        """Estimate geometric transformation from matches.

        Args:
            matches: List of correspondence points
            model: Transformation model (auto, translation, similarity, affine, homography)
            image_width/height: For spatial coverage computation

        Returns:
            TransformationResult with matrix, inliers, and statistics
        """
        if len(matches) < 2:
            return TransformationResult(
                model_type="none",
                matrix=[[1, 0, 0], [0, 1, 0]],
                inlier_count=0,
                inlier_ratio=0.0
            )

        src_pts = np.array([[m.source_x, m.source_y] for m in matches], dtype=np.float32)
        ref_pts = np.array([[m.reference_x, m.reference_y] for m in matches], dtype=np.float32)

        if model == "auto":
            return self._auto_select_model(src_pts, ref_pts, matches)
        elif model == "translation":
            return self._estimate_translation(src_pts, ref_pts, matches)
        elif model == "similarity":
            return self._estimate_similarity(src_pts, ref_pts, matches)
        elif model == "affine":
            return self._estimate_affine(src_pts, ref_pts, matches)
        elif model == "homography":
            return self._estimate_homography(src_pts, ref_pts, matches)
        else:
            return self._estimate_homography(src_pts, ref_pts, matches)

    def _auto_select_model(self, src_pts, ref_pts, matches):
        """Automatically select the most appropriate transformation model."""
        results = {}

        # Try simpler models first
        if len(src_pts) >= 2:
            results["translation"] = self._estimate_translation(src_pts, ref_pts, matches)
        if len(src_pts) >= 3:
            results["similarity"] = self._estimate_similarity(src_pts, ref_pts, matches)
        if len(src_pts) >= 3:
            results["affine"] = self._estimate_affine(src_pts, ref_pts, matches)
        if len(src_pts) >= 4:
            results["homography"] = self._estimate_homography(src_pts, ref_pts, matches)

        reg_config = get_config().registration
        best_result = None
        best_score = -1

        for model_name, result in results.items():
            if result.inlier_count < 2:
                continue

            # Score = inlier_ratio * (1 - penalty for complexity)
            complexity_penalty = {
                "translation": 0.0,
                "similarity": 0.1,
                "affine": 0.2,
                "homography": 0.3
            }.get(model_name, 0.0)

            score = result.inlier_ratio * (1.0 - complexity_penalty)

            # Bonus for simpler models if similar performance
            if reg_config.prefer_simpler and best_result is not None:
                if (result.inlier_ratio >= best_result.inlier_ratio * 0.95 and
                        result.rmse is not None and
                        best_result.rmse is not None and
                        result.rmse <= best_result.rmse * 1.1):
                    # Prefer the simpler model
                    prev_complexity = {
                        "translation": 0, "similarity": 1,
                        "affine": 2, "homography": 3
                    }
                    curr_complexity = {
                        "translation": 0, "similarity": 1,
                        "affine": 2, "homography": 3
                    }
                    if curr_complexity.get(model_name, 9) < prev_complexity.get(best_result.model_type, 9):
                        best_result = result
                        best_score = score
                        continue

            if score > best_score:
                best_score = score
                best_result = result

        return best_result or TransformationResult(
            model_type="none",
            matrix=[[1, 0, 0], [0, 1, 0]],
            inlier_count=0, inlier_ratio=0.0
        )

    def _estimate_translation(self, src_pts, ref_pts, matches):
        """Estimate pure translation using RANSAC."""
        if len(src_pts) < 2:
            return TransformationResult(
                model_type="translation", matrix=[[1, 0, 0], [0, 1, 0]],
                inlier_count=0, inlier_ratio=0.0
            )

        best_tx, best_ty = 0, 0
        best_inliers = []
        threshold = self.config.threshold
        max_iter = self.config.max_iterations

        for _ in range(min(max_iter, len(src_pts) * 10)):
            idx = np.random.choice(len(src_pts), 2, replace=False)
            tx = ref_pts[idx[0], 0] - src_pts[idx[0], 0]
            ty = ref_pts[idx[0], 1] - src_pts[idx[0], 1]

            transformed = src_pts + np.array([tx, ty])
            errors = np.linalg.norm(transformed - ref_pts, axis=1)
            inliers = np.where(errors < threshold)[0]

            if len(inliers) > len(best_inliers):
                best_inliers = inliers
                best_tx, best_ty = tx, ty

        # Refine with inlier mean
        if len(best_inliers) > 0:
            diffs = ref_pts[best_inliers] - src_pts[best_inliers]
            best_tx = np.mean(diffs[:, 0])
            best_ty = np.mean(diffs[:, 1])

        matrix = np.array([
            [1, 0, best_tx],
            [0, 1, best_ty]
        ])

        return self._build_result("translation", matrix, src_pts, ref_pts, best_inliers, matches)

    def _estimate_similarity(self, src_pts, ref_pts, matches):
        """Estimate similarity transform (translation + rotation + uniform scale)."""
        if len(src_pts) < 3:
            return TransformationResult(
                model_type="similarity", matrix=[[1, 0, 0], [0, 1, 0]],
                inlier_count=0, inlier_ratio=0.0
            )

        best_inliers = []
        best_matrix = np.eye(2, 3)
        threshold = self.config.threshold
        max_iter = self.config.max_iterations

        for _ in range(min(max_iter, len(src_pts) * 10)):
            idx = np.random.choice(len(src_pts), 3, replace=False)

            try:
                matrix, inliers_mask = self._fit_similarity(
                    src_pts[idx], ref_pts[idx], src_pts, ref_pts, threshold
                )
                inlier_indices = np.where(inliers_mask)[0]
                if len(inlier_indices) > len(best_inliers):
                    best_inliers = inlier_indices
                    best_matrix = matrix
            except Exception:
                continue

        return self._build_result("similarity", best_matrix, src_pts, ref_pts, best_inliers, matches)

    def _estimate_affine(self, src_pts, ref_pts, matches):
        """Estimate affine transformation using RANSAC."""
        best_inliers = []
        best_matrix = np.eye(2, 3)
        threshold = self.config.threshold
        max_iter = self.config.max_iterations

        for _ in range(min(max_iter, len(src_pts) * 10)):
            idx = np.random.choice(len(src_pts), 3, replace=False)
            try:
                matrix = cv2.getAffineTransform(src_pts[idx], ref_pts[idx])
                transformed = cv2.transform(src_pts.reshape(1, -1, 2), matrix)[0]
                errors = np.linalg.norm(transformed - ref_pts, axis=1)
                inlier_indices = np.where(errors < threshold)[0]

                if len(inlier_indices) > len(best_inliers):
                    best_inliers = inlier_indices
                    best_matrix = matrix
            except Exception:
                continue

        # Refine with all inliers
        if len(best_inliers) >= 3:
            try:
                best_matrix = cv2.getAffineTransform(
                    src_pts[best_inliers[:3]], ref_pts[best_inliers[:3]]
                )
            except Exception:
                pass

        return self._build_result("affine", best_matrix, src_pts, ref_pts, best_inliers, matches)

    def _estimate_homography(self, src_pts, ref_pts, matches):
        """Estimate homography using RANSAC."""
        if len(src_pts) < 4:
            return TransformationResult(
                model_type="homography", matrix=[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                inlier_count=0, inlier_ratio=0.0
            )

        src = src_pts.reshape(-1, 1, 2).astype(np.float64)
        ref = ref_pts.reshape(-1, 1, 2).astype(np.float64)

        try:
            matrix, mask = cv2.findHomography(
                src, ref,
                cv2.USAC_MAGSAC,
                ransacReprojThreshold=self.config.threshold,
                maxIters=self.config.max_iterations,
                confidence=self.config.confidence
            )
        except cv2.error:
            # Fallback to standard RANSAC
            try:
                matrix, mask = cv2.findHomography(
                    src, ref,
                    cv2.RANSAC,
                    ransacReprojThreshold=self.config.threshold,
                    maxIters=self.config.max_iterations
                )
            except cv2.error:
                return TransformationResult(
                    model_type="homography",
                    matrix=[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                    inlier_count=0, inlier_ratio=0.0
                )

        if matrix is None:
            return TransformationResult(
                model_type="homography",
                matrix=[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                inlier_count=0, inlier_ratio=0.0
            )

        inlier_indices = np.where(mask.ravel())[0] if mask is not None else []
        matrix_list = matrix.tolist() if matrix is not None else [[1, 0, 0], [0, 1, 0], [0, 0, 1]]

        return self._build_result(
            "homography", np.array(matrix_list), src_pts, ref_pts,
            inlier_indices, matches
        )

    def _fit_similarity(self, src_sample, ref_sample, all_src, all_ref, threshold):
        """Fit similarity transform from 3 points."""
        # Center points
        src_c = np.mean(src_sample, axis=0)
        ref_c = np.mean(ref_sample, axis=0)

        src_d = src_sample - src_c
        ref_d = ref_sample - ref_c

        # Compute rotation using procrustes
        H = src_d.T @ ref_d
        U, S, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T

        # Handle reflection
        if np.linalg.det(R) < 0:
            Vt[-1, :] *= -1
            R = Vt.T @ U.T

        # Compute scale
        src_scale = np.sqrt(np.sum(src_d ** 2))
        ref_scale = np.sqrt(np.sum(ref_d ** 2))
        scale = ref_scale / max(src_scale, 1e-10)

        # Build matrix
        tx = ref_c[0] - scale * (R[0, 0] * src_c[0] + R[0, 1] * src_c[1])
        ty = ref_c[1] - scale * (R[1, 0] * src_c[0] + R[1, 1] * src_c[1])

        matrix = np.array([
            [scale * R[0, 0], scale * R[0, 1], tx],
            [scale * R[1, 0], scale * R[1, 1], ty]
        ])

        # Evaluate
        transformed = cv2.transform(all_src.reshape(1, -1, 2), matrix)[0]
        errors = np.linalg.norm(transformed - all_ref, axis=1)
        inlier_mask = errors < threshold

        return matrix, inlier_mask

    def _build_result(self, model_type, matrix, src_pts, ref_pts, inlier_indices, matches):
        """Build TransformationResult with statistics."""
        inlier_mask = np.zeros(len(matches), dtype=bool)
        if len(inlier_indices) > 0:
            inlier_mask[inlier_indices] = True

        # Compute residuals for inliers
        residuals = []
        if matrix is not None and len(inlier_indices) > 0:
            if matrix.shape == (2, 3):
                transformed = cv2.transform(
                    src_pts[inlier_indices].reshape(1, -1, 2), matrix
                )[0]
            elif matrix.shape == (3, 3):
                src_h = np.hstack([
                    src_pts[inlier_indices],
                    np.ones((len(inlier_indices), 1))
                ])
                transformed_h = (matrix @ src_h.T).T
                transformed = transformed_h[:, :2] / (transformed_h[:, 2:3] + 1e-10)
            else:
                transformed = src_pts[inlier_indices]

            errors = np.linalg.norm(transformed - ref_pts[inlier_indices], axis=1)
            residuals = errors.tolist()

        inlier_ratio = len(inlier_indices) / max(len(matches), 1)
        rmse = float(np.sqrt(np.mean(np.array(residuals) ** 2))) if residuals else None
        matrix_list = matrix.tolist() if isinstance(matrix, np.ndarray) else matrix

        return TransformationResult(
            model_type=model_type,
            matrix=matrix_list,
            inlier_mask=inlier_mask.tolist(),
            residuals=residuals,
            inlier_count=len(inlier_indices),
            inlier_ratio=inlier_ratio,
            rmse=rmse,
            num_params={
                "translation": 2, "similarity": 4,
                "affine": 6, "homography": 8
            }.get(model_type, 0)
        )

    def warp_image(self, image: np.ndarray, matrix: np.ndarray,
                   output_shape: Tuple[int, int] = None,
                   model_type: str = "homography") -> np.ndarray:
        """Warp image using estimated transformation."""
        if output_shape is None:
            output_shape = (image.shape[1], image.shape[0])  # (width, height)

        if model_type == "homography" and isinstance(matrix, np.ndarray) and matrix.shape == (3, 3):
            return cv2.warpPerspective(image, matrix, output_shape)
        else:
            # Affine or 2x3 matrix
            if isinstance(matrix, np.ndarray):
                if matrix.shape == (3, 3):
                    matrix = matrix[:2, :]
            return cv2.warpAffine(image, matrix, output_shape)
