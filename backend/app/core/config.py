"""Lunar Registration System - Core Configuration"""
import os
from pathlib import Path
from typing import Optional
import yaml
from pydantic import BaseModel, Field
from functools import lru_cache


class ServerConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 4
    max_upload_size_mb: int = 500


class StorageConfig(BaseModel):
    upload_dir: str = "data/uploads"
    results_dir: str = "data/results"
    temp_dir: str = "data/temp"
    max_files: int = 100


class ClassicalMatchingConfig(BaseModel):
    detector: str = "sift"
    nfeatures: int = 5000
    ratio_threshold: float = 0.75
    mutual_check: bool = True


class DeepMatchingConfig(BaseModel):
    model: str = "superpoint"
    confidence_threshold: float = 0.5


class MatchingConfig(BaseModel):
    method: str = "auto"
    classical: ClassicalMatchingConfig = ClassicalMatchingConfig()
    deep: DeepMatchingConfig = DeepMatchingConfig()
    classical_threshold: int = 100
    fallback_to_deep: bool = True


class RANSACConfig(BaseModel):
    method: str = "cv2"
    threshold: float = 3.0
    max_iterations: int = 5000
    confidence: float = 0.999
    min_samples: dict = Field(default_factory=lambda: {
        "translation": 2, "similarity": 3, "affine": 3, "homography": 4
    })


class RegistrationConfig(BaseModel):
    model: str = "auto"
    prefer_simpler: bool = True
    min_inlier_ratio: float = 0.3
    max_rmse_threshold: float = 5.0


class NormalizationConfig(BaseModel):
    method: str = "percentile"
    percentile_low: float = 1.0
    percentile_high: float = 99.0


class ContrastConfig(BaseModel):
    clahe: bool = True
    clahe_clip_limit: float = 2.0
    clahe_grid_size: int = 8
    gamma_correction: bool = False
    gamma_value: float = 1.0


class DenoisingConfig(BaseModel):
    enabled: bool = False
    method: str = "gaussian"
    strength: float = 1.0


class PreprocessingConfig(BaseModel):
    normalization: NormalizationConfig = NormalizationConfig()
    contrast: ContrastConfig = ContrastConfig()
    denoising: DenoisingConfig = DenoisingConfig()


class PyramidConfig(BaseModel):
    enabled: bool = True
    levels: int = 4
    scale_factor: float = 0.5
    coarse_to_fine: bool = True


class SubpixelConfig(BaseModel):
    enabled: bool = True
    method: str = "phase_correlation"
    patch_size: int = 32
    max_iterations: int = 20
    convergence_threshold: float = 0.01


class SpatialDistributionConfig(BaseModel):
    enabled: bool = True
    grid_rows: int = 4
    grid_cols: int = 4
    min_matches_per_cell: int = 1
    coverage_threshold: float = 0.5


class MosaicConfig(BaseModel):
    enabled: bool = True
    blending: str = "weighted"
    band_blend_radius: int = 5
    output_format: str = "geotiff"


class EvaluationConfig(BaseModel):
    compute_rmse: bool = True
    compute_mae: bool = True
    compute_coverage: bool = True
    ground_truth_available: bool = False
    synthetic_evaluation: bool = False


class AppConfig(BaseModel):
    server: ServerConfig = ServerConfig()
    storage: StorageConfig = StorageConfig()
    matching: MatchingConfig = MatchingConfig()
    ransac: RANSACConfig = RANSACConfig()
    registration: RegistrationConfig = RegistrationConfig()
    preprocessing: PreprocessingConfig = PreprocessingConfig()
    pyramid: PyramidConfig = PyramidConfig()
    subpixel: SubpixelConfig = SubpixelConfig()
    spatial_distribution: SpatialDistributionConfig = SpatialDistributionConfig()
    mosaic: MosaicConfig = MosaicConfig()
    evaluation: EvaluationConfig = EvaluationConfig()

    @classmethod
    def from_yaml(cls, path: str = None) -> "AppConfig":
        if path is None:
            # Try standard locations
            candidates = [
                "configs/default.yaml",
                "../configs/default.yaml",
                "lunar-registration/configs/default.yaml",
            ]
            for candidate in candidates:
                if os.path.exists(candidate):
                    path = candidate
                    break
        if path and os.path.exists(path):
            with open(path, 'r') as f:
                data = yaml.safe_load(f)
            return cls(**data) if data else cls()
        return cls()


@lru_cache()
def get_config() -> AppConfig:
    return AppConfig.from_yaml()
