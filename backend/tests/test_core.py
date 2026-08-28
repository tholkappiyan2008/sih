"""Lunar Registration System - Core Tests"""
import os
import sys
import numpy as np
import cv2
import pytest

# Add parent directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from app.preprocessing.engine import PreprocessingEngine
from app.features.base import SIFTExtractor, ORBExtractor, AKAZEExtractor, create_extractor
from app.features.deep import DeepFeatureAdapter
from app.matching.engine import CorrespondenceMatcher
from app.registration.engine import RegistrationEngine
from app.refinement.engine import SubpixelRefiner
from app.evaluation.engine import EvaluationEngine
from app.mosaic.engine import MosaicEngine
from app.services.sensor import (
    OHRCProcessor, TMCProcessor, IIRSProcessor, GenericLunarProcessor,
    get_sensor_processor, auto_detect_sensor
)
from app.models.schemas import MatchPoint, SensorType
from app.core.config import AppConfig


class TestPreprocessing:
    """Tests for the preprocessing engine."""

    def setup_method(self):
        self.engine = PreprocessingEngine()
        self.test_image = np.random.randint(0, 256, (256, 256), dtype=np.uint8)

    def test_normalize_minmax(self):
        result = self.engine.normalize_intensity(self.test_image.astype(np.float64), method="minmax")
        assert result.min() >= 0.0
        assert result.max() <= 1.0

    def test_normalize_zscore(self):
        result = self.engine.normalize_intensity(self.test_image.astype(np.float64), method="zscore")
        assert abs(result.mean()) < 0.5  # Should be near 0

    def test_normalize_percentile(self):
        result = self.engine.normalize_intensity(self.test_image.astype(np.float64), method="percentile")
        assert result.min() >= 0.0
        assert result.max() <= 1.0

    def test_clahe(self):
        result = self.engine.apply_clahe(self.test_image)
        assert result.shape == self.test_image.shape
        assert result.dtype == np.uint8

    def test_handle_invalid_values(self):
        img = self.test_image.copy()
        img[0, 0] = 0
        img[1, 1] = 0
        cleaned, mask = self.engine.handle_invalid_values(img, invalid_values=[0])
        assert cleaned[0, 0] != 0  # Should be replaced
        assert mask[0, 0] == 0  # Should be marked invalid
        assert mask[2, 2] == 1  # Valid pixel

    def test_build_pyramid(self):
        pyramid = self.engine.build_pyramid(self.test_image, levels=3)
        assert len(pyramid) >= 2
        # Each level should be smaller
        for i in range(1, len(pyramid)):
            assert pyramid[i].shape[0] <= pyramid[i-1].shape[0]

    def test_overlay(self):
        ref = self.test_image
        reg = cv2.resize(self.test_image, (200, 200))
        overlay = self.engine.create_overlay(ref, reg)
        assert overlay is not None

    def test_checkerboard(self):
        ref = self.test_image
        reg = self.test_image.copy()
        checker = self.engine.create_checkerboard(ref, reg)
        assert checker.shape == ref.shape

    def test_difference(self):
        ref = self.test_image
        reg = self.test_image.copy()
        diff = self.engine.create_difference_image(ref, reg)
        assert diff.shape == ref.shape
        assert diff.max() == 0  # Same image → zero difference


class TestFeatureExtraction:
    """Tests for feature extraction."""

    def setup_method(self):
        # Create a test image with clear features
        self.test_image = np.zeros((256, 256), dtype=np.uint8)
        # Add circles as features
        for i in range(5):
            center = (50 + i * 40, 128)
            cv2.circle(self.test_image, center, 15, 200, -1)
        # Add some texture
        noise = np.random.randint(0, 50, (256, 256), dtype=np.uint8)
        self.test_image = cv2.add(self.test_image, noise)

    def test_sift_detection(self):
        extractor = SIFTExtractor(nfeatures=100)
        kps, desc = extractor.detect_and_compute(self.test_image)
        assert isinstance(kps, list)
        assert len(kps) > 0
        assert desc is not None
        assert desc.shape[0] == len(kps)
        assert desc.shape[1] == 128  # SIFT descriptor size

    def test_orb_detection(self):
        extractor = ORBExtractor(nfeatures=100)
        kps, desc = extractor.detect_and_compute(self.test_image)
        assert isinstance(kps, list)
        assert desc is not None
        assert desc.shape[1] == 32  # ORB descriptor size

    def test_akaze_detection(self):
        extractor = AKAZEExtractor()
        kps, desc = extractor.detect_and_compute(self.test_image)
        assert isinstance(kps, list)
        if len(kps) > 0:
            assert desc is not None

    def test_factory(self):
        sift = create_extractor("sift")
        assert isinstance(sift, SIFTExtractor)
        orb = create_extractor("orb")
        assert isinstance(orb, ORBExtractor)
        akaze = create_extractor("akaze")
        assert isinstance(akaze, AKAZEExtractor)

    def test_grayscale_input(self):
        extractor = SIFTExtractor(nfeatures=50)
        # Ensure input is single channel
        gray = self.test_image.copy()
        kps, desc = extractor.detect_and_compute(gray)
        assert isinstance(kps, list)


class TestMatching:
    """Tests for correspondence matching."""

    def setup_method(self):
        self.matcher = CorrespondenceMatcher()

    def test_classical_matching(self):
        # Create two similar images
        img1 = np.zeros((100, 100), dtype=np.uint8)
        img2 = img1.copy()
        cv2.circle(img1, (30, 30), 10, 200, -1)
        cv2.circle(img2, (35, 35), 10, 200, -1)  # Slightly shifted

        extractor = create_extractor("sift")
        kp1, desc1 = extractor.detect_and_compute(img1)
        kp2, desc2 = extractor.detect_and_compute(img2)

        if len(kp1) > 0 and len(kp2) > 0:
            matches = self.matcher.match_classical(kp1, desc1, kp2, desc2)
            assert isinstance(matches, list)

    def test_empty_matches(self):
        # Empty inputs
        matches = self.matcher.match_classical([], None, [], None)
        assert matches == []

    def test_spatial_coverage(self):
        matches = [
            MatchPoint(source_x=10, source_y=10, reference_x=10, reference_y=10),
            MatchPoint(source_x=90, source_y=10, reference_x=90, reference_y=10),
            MatchPoint(source_x=10, source_y=90, reference_x=10, reference_y=90),
            MatchPoint(source_x=90, source_y=90, reference_x=90, reference_y=90),
        ]
        coverage = self.matcher.compute_spatial_coverage(matches, 100, 100, 2, 2)
        assert coverage == 1.0  # All 4 cells occupied

    def test_spatial_distribution_filter(self):
        # All matches in one corner
        matches = [
            MatchPoint(source_x=10, source_y=10, reference_x=10, reference_y=10, confidence=0.9),
            MatchPoint(source_x=15, source_y=15, reference_x=15, reference_y=15, confidence=0.8),
            MatchPoint(source_x=20, source_y=20, reference_x=20, reference_y=20, confidence=0.7),
        ]
        filtered, coverage = self.matcher.filter_spatial_distribution(
            matches, 100, 100, grid_rows=2, grid_cols=2
        )
        assert coverage <= 0.25  # Only 1 of 4 cells


class TestRegistration:
    """Tests for geometric registration."""

    def setup_method(self):
        self.engine = RegistrationEngine()

    def _make_matches(self, n=20, noise=1.0):
        """Create synthetic matches with known transformation."""
        src = np.random.uniform(50, 200, (n, 2))
        # Apply known translation
        ref = src + np.array([30.0, 20.0])
        # Add noise
        ref += np.random.randn(n, 2) * noise

        return [
            MatchPoint(
                source_x=float(src[i, 0]), source_y=float(src[i, 1]),
                reference_x=float(ref[i, 0]), reference_y=float(ref[i, 1])
            )
            for i in range(n)
        ]

    def test_translation_estimation(self):
        matches = self._make_matches(10, noise=0.1)
        result = self.engine.estimate_transformation(matches, model="translation")
        assert result.model_type == "translation"
        assert result.inlier_count >= 8

    def test_auto_model_selection(self):
        matches = self._make_matches(20, noise=0.5)
        result = self.engine.estimate_transformation(matches, model="auto")
        assert result.model_type in ("translation", "similarity", "affine", "homography")
        assert result.inlier_count > 0

    def test_insufficient_matches(self):
        matches = [MatchPoint(source_x=0, source_y=0, reference_x=1, reference_y=1)]
        result = self.engine.estimate_transformation(matches, model="homography")
        assert result.inlier_count == 0

    def test_warp_image(self):
        img = np.zeros((100, 100), dtype=np.uint8)
        cv2.circle(img, (50, 50), 20, 255, -1)
        matrix = np.array([[1, 0, 10], [0, 1, 5]], dtype=np.float64)
        warped = self.engine.warp_image(img, matrix, (100, 100), "affine")
        assert warped.shape == (100, 100)


class TestEvaluation:
    """Tests for evaluation metrics."""

    def setup_method(self):
        self.evaluator = EvaluationEngine()

    def test_compute_metrics(self):
        matches = [
            MatchPoint(source_x=i*10, source_y=i*10,
                      reference_x=i*10, reference_y=i*10,
                      confidence=0.9)
            for i in range(10)
        ]
        inlier_mask = [True] * 10
        residuals = [0.5] * 10

        metrics = self.evaluator.evaluate(matches, inlier_mask, residuals, 100, 100, 1.0)
        assert metrics.inlier_count == 10
        assert metrics.inlier_ratio == 1.0
        assert metrics.rmse is not None
        assert metrics.rmse < 1.0
        assert metrics.mae is not None
        assert metrics.spatial_coverage > 0

    def test_rmse_known_values(self):
        predicted = [(1, 1), (2, 2), (3, 3)]
        ground_truth = [(1, 1), (2, 2), (3, 3)]
        rmse = self.evaluator.compute_rmse_from_correspondences(predicted, ground_truth)
        assert rmse == 0.0


class TestSensorProcessors:
    """Tests for sensor-specific processing."""

    def test_ohrc_processor(self):
        processor = OHRCProcessor()
        img = np.random.randint(0, 65535, (100, 100), dtype=np.uint16)
        processed, info = processor.process(img)
        assert processed.dtype == np.uint8
        assert len(info["steps"]) > 0

    def test_tmc_processor(self):
        processor = TMCProcessor()
        img = np.random.randint(0, 256, (100, 100), dtype=np.uint8)
        processed, info = processor.process(img)
        assert processed is not None

    def test_iirs_single_band(self):
        processor = IIRSProcessor()
        img = np.random.randint(0, 65535, (100, 100), dtype=np.uint16)
        processed, info = processor.process(img)
        assert processed is not None

    def test_generic_processor(self):
        processor = GenericLunarProcessor()
        img = np.random.randint(0, 65535, (100, 100), dtype=np.uint16)
        processed, info = processor.process(img)
        assert processed.dtype == np.uint8

    def test_auto_detect_sensor(self):
        assert auto_detect_sensor(filename="OHRC_001.tif") == SensorType.OHRC
        assert auto_detect_sensor(filename="TMC_image.png") == SensorType.TMC2
        assert auto_detect_sensor(filename="IIRS_data.tif") == SensorType.IIRS
        assert auto_detect_sensor(filename="unknown.png") == SensorType.UNKNOWN


class TestMosaicEngine:
    """Tests for mosaic generation."""

    def test_build_registration_graph(self):
        from app.models.schemas import TransformationResult
        engine = MosaicEngine()

        results = {
            (0, 1): TransformationResult(
                model_type="homography",
                matrix=[[1, 0, 10], [0, 1, 5], [0, 0, 1]],
                inlier_count=50, inlier_ratio=0.8
            ),
            (1, 2): TransformationResult(
                model_type="homography",
                matrix=[[1, 0, 20], [0, 1, 10], [0, 0, 1]],
                inlier_count=40, inlier_ratio=0.7
            ),
        }

        graph = engine.build_registration_graph(results)
        assert len(graph["nodes"]) == 3
        assert len(graph["edges"]) == 2
        assert graph["reference_image"] is not None

    def test_weighted_blend(self):
        engine = MosaicEngine(blending="weighted")
        img1 = np.ones((100, 100), dtype=np.uint8) * 100
        img2 = np.ones((100, 100), dtype=np.uint8) * 200

        # Add some non-zero content
        cv2.circle(img1, (50, 50), 30, 150, -1)
        cv2.circle(img2, (50, 50), 30, 220, -1)

        mosaic = engine.blend_mosaic([img1, img2], reference_idx=0)
        assert mosaic is not None
        assert mosaic.size > 0


class TestSubpixelRefiner:
    """Tests for sub-pixel refinement."""

    def test_quadratic_peak_fit(self):
        refiner = SubpixelRefiner()

        # Create a 2D Gaussian peak
        x = np.arange(-10, 11)
        y = np.arange(-10, 11)
        X, Y = np.meshgrid(x, y)
        image = np.exp(-(X**2 + Y**2) / 8.0).astype(np.float64)

        # The peak should be near (10, 10) in image coordinates
        peak_x, peak_y, success = refiner.quadratic_peak_fit(image, 10.0, 10.0)
        assert success
        assert abs(peak_x - 10.0) < 0.5
        assert abs(peak_y - 10.0) < 0.5


class TestConfig:
    """Tests for configuration."""

    def test_default_config(self):
        config = AppConfig()
        assert config.matching.method == "auto"
        assert config.ransac.threshold == 3.0

    def test_config_from_yaml(self):
        config = AppConfig.from_yaml()
        assert config is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
