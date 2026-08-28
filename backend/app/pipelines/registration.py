"""Lunar Registration System - Registration Pipeline Orchestrator"""
import numpy as np
import cv2
import time
import json
import os
from typing import Optional, List, Tuple
from ..models.schemas import (
    RegistrationJob, RegistrationResult, CorrespondenceSet,
    TransformationResult, EvaluationMetrics, PipelineStage,
    MatchingMethod, RegistrationModel, SensorType
)
from ..preprocessing.engine import PreprocessingEngine
from ..features.base import create_extractor
from ..matching.engine import CorrespondenceMatcher
from ..registration.engine import RegistrationEngine
from ..refinement.engine import SubpixelRefiner
from ..evaluation.engine import EvaluationEngine
from ..services.sensor import get_sensor_processor, auto_detect_sensor
from ..core.config import get_config


class RegistrationPipeline:
    """End-to-end image registration pipeline.

    Orchestrates: preprocessing → feature extraction → matching → RANSAC
    → transformation → refinement → registration → evaluation
    """

    def __init__(self, config=None):
        self.config = config or get_config()
        self.preprocessor = PreprocessingEngine(self.config.preprocessing)
        self.matcher = CorrespondenceMatcher(self.config.matching)
        self.registration_engine = RegistrationEngine(self.config.ransac)
        self.refiner = SubpixelRefiner(self.config.subpixel)
        self.evaluator = EvaluationEngine(self.config.evaluation)

    def run(self, source_image: np.ndarray,
            reference_image: np.ndarray,
            job: RegistrationJob,
            source_metadata=None,
            reference_metadata=None,
            progress_callback=None) -> RegistrationResult:
        """Execute the full registration pipeline.

        Args:
            source_image: Source image as numpy array
            reference_image: Reference image as numpy array
            job: Registration job configuration
            source_metadata: Optional source image metadata
            reference_metadata: Optional reference image metadata
            progress_callback: Optional callback for progress updates

        Returns:
            RegistrationResult with all outputs
        """
        start_time = time.time()
        pipeline_log = []

        def log_stage(name, status="completed", message=""):
            pipeline_log.append({
                "stage": name,
                "status": status,
                "message": message,
                "timestamp": time.time()
            })
            if progress_callback:
                progress_callback(name, status)

        result = RegistrationResult(
            job_id=job.job_id,
            status="processing",
            source_metadata=source_metadata,
            reference_metadata=reference_metadata
        )

        try:
            # Stage 1: Sensor-aware preprocessing
            log_stage("sensor_detection", "running", "Detecting sensor type...")
            sensor_type = job.sensor_type
            if sensor_type == SensorType.UNKNOWN:
                sensor_type = auto_detect(source_metadata)
            sensor_processor = get_sensor_processor(sensor_type)
            log_stage("sensor_detection", "completed",
                      f"Sensor: {sensor_type.value}")

            # Stage 2: Preprocess source image
            log_stage("source_preprocessing", "running", "Preprocessing source...")
            processed_source, source_info = sensor_processor.process(source_image)
            log_stage("source_preprocessing", "completed",
                      f"Steps: {', '.join(source_info.get('steps', []))}")

            # Stage 3: Preprocess reference image
            log_stage("reference_preprocessing", "running", "Preprocessing reference...")
            processed_reference, ref_info = sensor_processor.process(reference_image)
            log_stage("reference_preprocessing", "completed",
                      f"Steps: {', '.join(ref_info.get('steps', []))}")

            # Stage 4: Feature extraction
            log_stage("feature_extraction", "running", "Extracting features...")
            detector_name = self.config.matching.classical.detector
            extractor = create_extractor(detector_name)

            source_kp, source_desc = extractor.detect_and_compute(processed_source)
            reference_kp, reference_desc = extractor.detect_and_compute(processed_reference)
            log_stage("feature_extraction", "completed",
                      f"Detector: {detector_name}, "
                      f"Source: {len(source_kp)} keypoints, "
                      f"Reference: {len(reference_kp)} keypoints")

            if len(source_kp) < 4 or len(reference_kp) < 4:
                raise ValueError(
                    f"Insufficient keypoints for registration. "
                    f"Source: {len(source_kp)}, Reference: {len(reference_kp)}. "
                    f"Minimum required: 4. "
                    f"Try: different preprocessing, another reference image, "
                    f"or Deep Matching mode."
                )

            # Stage 5: Correspondence matching
            log_stage("correspondence_matching", "running", "Finding correspondences...")
            method = job.matching_method.value

            if method == "auto":
                correspondences = self.matcher.auto_match(
                    processed_source, processed_reference,
                    source_kp, source_desc,
                    reference_kp, reference_desc,
                    detector_name=detector_name
                )
            else:
                matches = self.matcher.match_classical(
                    source_kp, source_desc,
                    reference_kp, reference_desc,
                    method=detector_name
                )
                correspondences = CorrespondenceSet(
                    matches=matches,
                    total_candidate_matches=len(matches),
                    used_method=method
                )

            log_stage("correspondence_matching", "completed",
                      f"Found {len(correspondences.matches)} correspondences "
                      f"(method: {correspondences.used_method})")

            if len(correspondences.matches) < 4:
                raise ValueError(
                    f"Only {len(correspondences.matches)} reliable correspondences found. "
                    f"At least 4 spatially distributed correspondences are required. "
                    f"Try: another reference image, Deep Matching mode, "
                    f"different preprocessing."
                )

            # Stage 6: Spatial distribution filtering
            log_stage("spatial_filtering", "running", "Filtering for spatial distribution...")
            h, w = processed_source.shape[:2]
            filtered_matches, coverage = self.matcher.filter_spatial_distribution(
                correspondences.matches, w, h
            )
            correspondences.matches = filtered_matches
            correspondences.spatial_coverage = coverage
            correspondences.coverage_score = coverage
            log_stage("spatial_filtering", "completed",
                      f"Coverage: {coverage:.2%}, "
                      f"Filtered to {len(filtered_matches)} matches")

            # Stage 7: Geometric registration (RANSAC)
            log_stage("ransac", "running", "Estimating transformation...")
            model = job.registration_model.value
            transformation = self.registration_engine.estimate_transformation(
                filtered_matches, model=model, image_width=w, image_height=h
            )
            result.transformation = transformation
            log_stage("ransac", "completed",
                      f"Model: {transformation.model_type}, "
                      f"Inliers: {transformation.inlier_count}/{len(filtered_matches)} "
                      f"({transformation.inlier_ratio:.1%}), "
                      f"RMSE: {transformation.rmse:.3f}" if transformation.rmse else "")

            # Update inlier flags
            for i, match in enumerate(correspondences.matches):
                if i < len(transformation.inlier_mask):
                    match.is_inlier = transformation.inlier_mask[i]

            correspondences.inlier_count = transformation.inlier_count
            correspondences.inlier_ratio = transformation.inlier_ratio

            # Stage 8: Sub-pixel refinement
            if self.config.subpixel.enabled:
                log_stage("subpixel_refinement", "running",
                          "Refining match coordinates...")
                refined_matches = self.refiner.refine_matches(
                    processed_source, processed_reference,
                    filtered_matches
                )
                correspondences.matches = refined_matches
                log_stage("subpixel_refinement", "completed",
                          "Sub-pixel refinement applied")
            else:
                log_stage("subpixel_refinement", "skipped",
                          "Sub-pixel refinement disabled")

            # Stage 9: Warp/register source to reference
            log_stage("warping", "running", "Warping source image...")
            matrix = np.array(transformation.matrix)
            registered = self.registration_engine.warp_image(
                processed_source, matrix,
                output_shape=(processed_reference.shape[1], processed_reference.shape[0]),
                model_type=transformation.model_type
            )
            log_stage("warping", "completed", "Source warped to reference frame")

            # Stage 10: Generate visualizations
            log_stage("visualization", "running", "Generating visualizations...")
            overlay = self.preprocessor.create_overlay(processed_reference, registered)
            difference = self.preprocessor.create_difference_image(processed_reference, registered)
            checkerboard = self.preprocessor.create_checkerboard(processed_reference, registered)
            match_viz = self._visualize_matches(
                processed_source, processed_reference, correspondences.matches
            )
            log_stage("visualization", "completed", "All visualizations generated")

            # Stage 11: Evaluation
            log_stage("evaluation", "running", "Computing metrics...")
            metrics = self.evaluator.evaluate(
                correspondences.matches,
                transformation.inlier_mask,
                transformation.residuals,
                w, h,
                runtime_seconds=time.time() - start_time
            )
            result.metrics = metrics
            log_stage("evaluation", "completed",
                      f"RMSE: {metrics.rmse:.3f}, MAE: {metrics.mae:.3f}" if metrics.rmse else "No ground truth")

            # Store output files
            result.output_files = {
                "registered": registered,
                "overlay": overlay,
                "difference": difference,
                "checkerboard": checkerboard,
                "match_visualization": match_viz,
                "source_processed": processed_source,
                "reference_processed": processed_reference
            }

            result.correspondences = correspondences
            result.status = "completed"
            result.pipeline_log = pipeline_log

        except Exception as e:
            result.status = "failed"
            result.pipeline_log = pipeline_log
            log_stage("error", "failed", str(e))
            raise

        finally:
            elapsed = time.time() - start_time
            result.metrics.runtime_seconds = elapsed

        return result

    def _visualize_matches(self, source: np.ndarray,
                           reference: np.ndarray,
                           matches: list) -> np.ndarray:
        """Create side-by-side match visualization."""
        h1, w1 = source.shape[:2]
        h2, w2 = reference.shape[:2]

        # Resize to same height
        target_h = max(h1, h2)
        if h1 != target_h:
            scale = target_h / h1
            source = cv2.resize(source, (int(w1 * scale), target_h))
        if h2 != target_h:
            scale = target_h / h2
            reference = cv2.resize(reference, (int(w2 * scale), target_h))

        # Convert to color
        if len(source.shape) == 2:
            source = cv2.cvtColor(source, cv2.COLOR_GRAY2BGR)
        if len(reference.shape) == 2:
            reference = cv2.cvtColor(reference, cv2.COLOR_GRAY2BGR)

        # Create side-by-side image with gap
        gap = 20
        canvas_w = source.shape[1] + reference.shape[1] + gap
        canvas = np.zeros((target_h, canvas_w, 3), dtype=np.uint8)
        canvas[:target_h, :source.shape[1]] = source
        canvas[:target_h, source.shape[1] + gap:] = reference

        # Draw match lines
        for m in matches:
            src_x = int(m.source_x * (source.shape[1] / w1))
            src_y = int(m.source_y * (source.shape[0] / h1))
            ref_x = int(m.reference_x * (reference.shape[1] / w2)) + source.shape[1] + gap
            ref_y = int(m.reference_y * (reference.shape[0] / h2))

            if m.is_inlier:
                color = (0, 255, 0)  # Green for inliers
            else:
                color = (0, 0, 255)  # Red for outliers

            cv2.line(canvas, (src_x, src_y), (ref_x, ref_y), color, 1, cv2.LINE_AA)
            cv2.circle(canvas, (src_x, src_y), 3, color, -1)
            cv2.circle(canvas, (ref_x, ref_y), 3, color, -1)

        return canvas


class BenchmarkPipeline:
    """Pipeline for running benchmarks comparing different methods."""

    def __init__(self):
        self.config = get_config()

    def run_benchmark(self, source_image: np.ndarray,
                      reference_image: np.ndarray,
                      methods: List[str] = None) -> dict:
        """Run benchmark comparing multiple feature extraction methods."""
        if methods is None:
            methods = ["sift", "orb", "akaze"]

        preprocessor = PreprocessingEngine(self.config.preprocessing)
        results = {}

        # Preprocess once
        processed_source, _ = preprocessor.preprocess_for_matching(source_image)
        processed_reference, _ = preprocessor.preprocess_for_matching(reference_image)
        h, w = processed_source.shape[:2]

        for method in methods:
            start_time = time.time()
            try:
                # Feature extraction
                extractor = create_extractor(method)
                src_kp, src_desc = extractor.detect_and_compute(processed_source)
                ref_kp, ref_desc = extractor.detect_and_compute(processed_reference)

                # Matching
                matcher = CorrespondenceMatcher(self.config.matching)
                matches = matcher.match_classical(
                    src_kp, src_desc, ref_kp, ref_desc, method=method
                )

                # Spatial filtering
                filtered, coverage = matcher.filter_spatial_distribution(matches, w, h)

                # Registration
                reg_engine = RegistrationEngine(self.config.ransac)
                transformation = reg_engine.estimate_transformation(
                    filtered, model="auto"
                )

                elapsed = time.time() - start_time

                results[method] = {
                    "rmse": transformation.rmse,
                    "inlier_count": transformation.inlier_count,
                    "inlier_ratio": transformation.inlier_ratio,
                    "coverage": coverage,
                    "runtime_seconds": elapsed,
                    "model_type": transformation.model_type,
                    "num_matches": len(matches),
                    "num_filtered": len(filtered)
                }

            except Exception as e:
                results[method] = {
                    "error": str(e),
                    "runtime_seconds": time.time() - start_time
                }

        return results
