"""Lunar Registration System - Job Management Service"""
import os
import json
import uuid
import time
import threading
import cv2
import numpy as np
from typing import Optional, Dict
from datetime import datetime
from ..models.schemas import (
    RegistrationJob, RegistrationResult, JobStatus,
    RegistrationJobCreate, ImageUpload, ImageMetadata
)
from ..pipelines.registration import RegistrationPipeline, BenchmarkPipeline
from ..core.config import get_config


class JobManager:
    """Manages registration jobs with async processing."""

    def __init__(self):
        self.jobs: Dict[str, RegistrationJob] = {}
        self.results: Dict[str, RegistrationResult] = {}
        self.images: Dict[str, ImageUpload] = {}
        self._lock = threading.Lock()
        self.config = get_config()

        # Ensure directories exist
        os.makedirs(self.config.storage.upload_dir, exist_ok=True)
        os.makedirs(self.config.storage.results_dir, exist_ok=True)
        os.makedirs(self.config.storage.temp_dir, exist_ok=True)

    def create_image_upload(self, filename: str, file_content: bytes,
                            sensor_type: str = "unknown") -> ImageUpload:
        """Save uploaded image and create metadata."""
        image_id = str(uuid.uuid4())
        file_ext = os.path.splitext(filename)[1].lower()

        # Validate extension
        allowed = [".tif", ".tiff", ".png", ".jpg", ".jpeg", ".fits"]
        if file_ext not in allowed:
            raise ValueError(f"Unsupported file format: {file_ext}")

        # Save file
        safe_filename = f"{image_id}{file_ext}"
        file_path = os.path.join(self.config.storage.upload_dir, safe_filename)

        with open(file_path, "wb") as f:
            f.write(file_content)

        # Extract metadata
        metadata = self._extract_metadata(file_path, filename)

        upload = ImageUpload(
            image_id=image_id,
            filename=safe_filename,
            original_filename=filename,
            file_path=file_path,
            file_size=len(file_content),
            metadata=metadata,
            sensor_type=sensor_type
        )

        with self._lock:
            self.images[image_id] = upload

        return upload

    def _extract_metadata(self, file_path: str, original_filename: str
                          ) -> ImageMetadata:
        """Extract image metadata."""
        try:
            # Try reading with rasterio for GeoTIFF
            try:
                import rasterio
                with rasterio.open(file_path) as src:
                    return ImageMetadata(
                        filename=original_filename,
                        width=src.width,
                        height=src.height,
                        channels=src.count,
                        bit_depth=src.dtypes[0] if src.dtypes else 8,
                        data_type=str(src.dtypes[0]) if src.dtypes else "uint8",
                        has_geospatial_metadata=src.crs is not None,
                        crs=str(src.crs) if src.crs else None,
                        geotransform=list(src.transform) if src.transform else None,
                    )
            except ImportError:
                pass

            # Fallback to OpenCV
            img = cv2.imread(file_path, cv2.IMREAD_UNCHANGED)
            if img is None:
                raise ValueError(f"Cannot read image: {file_path}")

            h, w = img.shape[:2]
            channels = 1 if len(img.shape) == 2 else img.shape[2]

            bit_depth = 8
            if img.dtype == np.uint16:
                bit_depth = 16
            elif img.dtype == np.float32 or img.dtype == np.float64:
                bit_depth = 32

            return ImageMetadata(
                filename=original_filename,
                width=w,
                height=h,
                channels=channels,
                bit_depth=bit_depth,
                data_type=str(img.dtype),
            )

        except Exception as e:
            return ImageMetadata(
                filename=original_filename,
                width=0,
                height=0,
                channels=0,
                bit_depth=8,
                data_type="unknown",
            )

    def create_job(self, request: RegistrationJobCreate) -> RegistrationJob:
        """Create a new registration job."""
        job = RegistrationJob(
            source_image_id=request.source_image_id,
            reference_image_id=request.reference_image_id,
            sensor_type=request.sensor_type,
            matching_method=request.matching_method,
            registration_model=request.registration_model,
            enable_subpixel=request.enable_subpixel,
            generate_mosaic=request.generate_mosaic,
        )

        with self._lock:
            self.jobs[job.job_id] = job

        return job

    def start_job(self, job_id: str) -> bool:
        """Start processing a job in a background thread."""
        with self._lock:
            job = self.jobs.get(job_id)
            if not job or job.status != JobStatus.QUEUED:
                return False
            job.status = JobStatus.PROCESSING
            job.started_at = datetime.utcnow()
            job.progress = 0
            job.stage = "loading_images"

        thread = threading.Thread(target=self._process_job, args=(job_id,))
        thread.daemon = True
        thread.start()
        return True

    def _process_job(self, job_id: str):
        """Process a registration job."""
        with self._lock:
            job = self.jobs.get(job_id)

        if not job:
            return

        try:
            # Load images
            source_upload = self.images.get(job.source_image_id)
            reference_upload = self.images.get(job.reference_image_id)

            if not source_upload or not reference_upload:
                self._fail_job(job_id, "Image not found")
                return

            source_image = cv2.imread(source_upload.file_path, cv2.IMREAD_UNCHANGED)
            reference_image = cv2.imread(reference_upload.file_path, cv2.IMREAD_UNCHANGED)

            if source_image is None or reference_image is None:
                self._fail_job(job_id, "Failed to load images")
                return

            # Run pipeline
            pipeline = RegistrationPipeline()

            def progress_callback(stage, status):
                with self._lock:
                    job.stage = stage
                    stages = [
                        "sensor_detection", "source_preprocessing",
                        "reference_preprocessing", "feature_extraction",
                        "correspondence_matching", "spatial_filtering",
                        "ransac", "subpixel_refinement", "warping",
                        "visualization", "evaluation"
                    ]
                    if stage in stages:
                        idx = stages.index(stage)
                        job.progress = int((idx + 1) / len(stages) * 100)

            result = pipeline.run(
                source_image, reference_image,
                job,
                source_metadata=source_upload.metadata,
                reference_metadata=reference_upload.metadata,
                progress_callback=progress_callback
            )

            # Save results
            result_dir = os.path.join(self.config.storage.results_dir, job_id)
            os.makedirs(result_dir, exist_ok=True)

            self._save_results(result, result_dir)

            with self._lock:
                job.status = JobStatus.COMPLETED
                job.completed_at = datetime.utcnow()
                job.progress = 100
                job.stage = "completed"
                job.runtime_seconds = (job.completed_at - job.started_at).total_seconds()
                job.result_location = result_dir
                self.results[job_id] = result

        except Exception as e:
            self._fail_job(job_id, str(e))

    def _fail_job(self, job_id: str, error: str):
        with self._lock:
            job = self.jobs.get(job_id)
            if job:
                job.status = JobStatus.FAILED
                job.error_message = error
                job.completed_at = datetime.utcnow()
                if job.started_at:
                    job.runtime_seconds = (job.completed_at - job.started_at).total_seconds()

    def _save_results(self, result: RegistrationResult, result_dir: str):
        """Save registration results to disk."""
        # Save images
        for key, image in result.output_files.items():
            if isinstance(image, np.ndarray):
                path = os.path.join(result_dir, f"{key}.png")
                cv2.imwrite(path, image)

        # Save metrics as JSON
        metrics_path = os.path.join(result_dir, "metrics.json")
        with open(metrics_path, "w") as f:
            json.dump(result.metrics.model_dump(), f, indent=2, default=str)

        # Save matches as CSV
        matches_path = os.path.join(result_dir, "matches.csv")
        with open(matches_path, "w") as f:
            f.write("source_x,source_y,reference_x,reference_y,confidence,is_inlier\n")
            for m in result.correspondences.matches:
                f.write(f"{m.source_x:.4f},{m.source_y:.4f},"
                        f"{m.reference_x:.4f},{m.reference_y:.4f},"
                        f"{m.confidence:.4f},{m.is_inlier}\n")

        # Save transformation
        if result.transformation:
            trans_path = os.path.join(result_dir, "transformation.json")
            with open(trans_path, "w") as f:
                json.dump(result.transformation.model_dump(), f, indent=2, default=str)

        # Save pipeline report
        report = {
            "job_id": result.job_id,
            "status": result.status,
            "source_metadata": result.source_metadata.model_dump() if result.source_metadata else None,
            "reference_metadata": result.reference_metadata.model_dump() if result.reference_metadata else None,
            "correspondences": {
                "total": result.correspondences.total_candidate_matches,
                "inliers": result.correspondences.inlier_count,
                "inlier_ratio": result.correspondences.inlier_ratio,
                "coverage": result.correspondences.spatial_coverage,
                "method": result.correspondences.used_method,
            },
            "transformation": result.transformation.model_dump() if result.transformation else None,
            "metrics": result.metrics.model_dump(),
            "pipeline_log": result.pipeline_log,
        }

        report_path = os.path.join(result_dir, "registration_report.json")
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2, default=str)

    def get_job(self, job_id: str) -> Optional[RegistrationJob]:
        return self.jobs.get(job_id)

    def get_result(self, job_id: str) -> Optional[RegistrationResult]:
        return self.results.get(job_id)

    def get_dashboard_stats(self) -> dict:
        """Get dashboard statistics."""
        total = len(self.jobs)
        completed = sum(1 for j in self.jobs.values() if j.status == JobStatus.COMPLETED)
        failed = sum(1 for j in self.jobs.values() if j.status == JobStatus.FAILED)

        rmse_values = []
        inlier_ratios = []
        for r in self.results.values():
            if r.metrics.rmse is not None:
                rmse_values.append(r.metrics.rmse)
            inlier_ratios.append(r.metrics.inlier_ratio)

        return {
            "total_registrations": total,
            "successful_registrations": completed,
            "failed_registrations": failed,
            "average_rmse": float(np.mean(rmse_values)) if rmse_values else None,
            "average_inlier_ratio": float(np.mean(inlier_ratios)) if inlier_ratios else None,
            "recent_jobs": [
                {
                    "job_id": j.job_id,
                    "status": j.status,
                    "created_at": j.created_at.isoformat() if j.created_at else None,
                    "runtime_seconds": j.runtime_seconds,
                }
                for j in sorted(self.jobs.values(),
                                key=lambda x: x.created_at or datetime.min,
                                reverse=True)[:10]
            ]
        }


# Singleton
_job_manager: Optional[JobManager] = None


def get_job_manager() -> JobManager:
    global _job_manager
    if _job_manager is None:
        _job_manager = JobManager()
    return _job_manager
