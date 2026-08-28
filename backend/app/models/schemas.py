"""Lunar Registration System - Data Models"""
import uuid
from datetime import datetime
from typing import Optional, List
from pydantic import BaseModel, Field
from enum import Enum


class SensorType(str, Enum):
    OHRC = "ohrc"
    TMC2 = "tmc2"
    IIRS = "iirs"
    UNKNOWN = "unknown"


class JobStatus(str, Enum):
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class MatchingMethod(str, Enum):
    AUTO = "auto"
    CLASSICAL = "classical"
    DEEP = "deep"


class RegistrationModel(str, Enum):
    AUTO = "auto"
    TRANSLATION = "translation"
    SIMILARITY = "similarity"
    AFFINE = "affine"
    HOMOGRAPHY = "homography"


# --- Upload Models ---

class ImageMetadata(BaseModel):
    filename: str
    width: int
    height: int
    channels: int
    bit_depth: int
    data_type: str
    sensor: SensorType = SensorType.UNKNOWN
    spatial_resolution: Optional[float] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    sun_azimuth: Optional[float] = None
    sun_elevation: Optional[float] = None
    acquisition_info: Optional[str] = None
    has_geospatial_metadata: bool = False
    geotransform: Optional[List[float]] = None
    crs: Optional[str] = None


# --- Correspondence Models ---

class MatchPoint(BaseModel):
    source_x: float
    source_y: float
    reference_x: float
    reference_y: float
    confidence: float = 1.0
    is_inlier: bool = False
    descriptor_distance: float = 0.0
    grid_cell: Optional[str] = None


class CorrespondenceSet(BaseModel):
    matches: List[MatchPoint] = []
    total_candidate_matches: int = 0
    inlier_count: int = 0
    inlier_ratio: float = 0.0
    spatial_coverage: float = 0.0
    coverage_score: float = 0.0
    used_method: str = "classical"


# --- Transformation Models ---

class TransformationResult(BaseModel):
    model_type: str  # translation, similarity, affine, homography
    matrix: List[List[float]]
    inlier_mask: List[bool] = []
    residuals: List[float] = []
    inlier_count: int = 0
    inlier_ratio: float = 0.0
    rmse: Optional[float] = None
    num_params: int = 0


# --- Evaluation Models ---

class EvaluationMetrics(BaseModel):
    rmse: Optional[float] = None
    mae: Optional[float] = None
    inlier_count: int = 0
    inlier_ratio: float = 0.0
    spatial_coverage: float = 0.0
    registration_residual: Optional[float] = None
    match_confidence_avg: float = 0.0
    scale_ratio: Optional[float] = None
    illumination_delta: Optional[float] = None
    runtime_seconds: float = 0.0


# --- Job Models ---

class RegistrationJobCreate(BaseModel):
    source_image_id: str
    reference_image_id: str
    sensor_type: SensorType = SensorType.UNKNOWN
    matching_method: MatchingMethod = MatchingMethod.AUTO
    registration_model: RegistrationModel = RegistrationModel.AUTO
    enable_subpixel: bool = True
    generate_mosaic: bool = False
    custom_config: Optional[dict] = None


class RegistrationJob(BaseModel):
    job_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    status: JobStatus = JobStatus.QUEUED
    progress: int = 0
    stage: str = "queued"
    source_image_id: str
    reference_image_id: str
    sensor_type: SensorType = SensorType.UNKNOWN
    matching_method: MatchingMethod = MatchingMethod.AUTO
    registration_model: RegistrationModel = RegistrationModel.AUTO
    enable_subpixel: bool = True
    generate_mosaic: bool = False
    created_at: datetime = Field(default_factory=datetime.utcnow)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    runtime_seconds: Optional[float] = None
    error_message: Optional[str] = None
    result_location: Optional[str] = None


class ImageUpload(BaseModel):
    image_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    filename: str
    original_filename: str
    file_path: str
    file_size: int
    metadata: Optional[ImageMetadata] = None
    sensor_type: SensorType = SensorType.UNKNOWN
    uploaded_at: datetime = Field(default_factory=datetime.utcnow)


# --- Result Models ---

class RegistrationResult(BaseModel):
    job_id: str
    status: JobStatus
    source_metadata: Optional[ImageMetadata] = None
    reference_metadata: Optional[ImageMetadata] = None
    correspondences: CorrespondenceSet = CorrespondenceSet()
    transformation: Optional[TransformationResult] = None
    metrics: EvaluationMetrics = EvaluationMetrics()
    output_files: dict = {}
    pipeline_log: List[dict] = []


# --- Pipeline Stage ---

class PipelineStage(BaseModel):
    name: str
    status: str = "pending"  # pending, running, completed, failed
    progress: int = 0
    message: Optional[str] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
