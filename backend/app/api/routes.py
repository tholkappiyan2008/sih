"""Lunar Registration System - API Routes"""
import os
import json
from typing import Optional
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse, JSONResponse
from ..models.schemas import (
    RegistrationJobCreate, RegistrationJob, JobStatus,
    MatchingMethod, RegistrationModel, SensorType, ImageUpload
)
from ..services.job_manager import get_job_manager
from ..pipelines.registration import BenchmarkPipeline

router = APIRouter()


@router.post("/api/upload")
async def upload_image(
    file: UploadFile = File(...),
    sensor_type: str = Form("unknown")
) -> dict:
    """Upload an image for registration."""
    # Validate file size
    content = await file.read()
    max_size = 500 * 1024 * 1024  # 500MB
    if len(content) > max_size:
        raise HTTPException(413, "File too large. Maximum size: 500MB")

    try:
        manager = get_job_manager()
        upload = manager.create_image_upload(
            file.filename, content, sensor_type
        )
        return {
            "image_id": upload.image_id,
            "filename": upload.original_filename,
            "metadata": upload.metadata.model_dump() if upload.metadata else None,
            "sensor_type": upload.sensor_type.value,
            "file_size": upload.file_size,
        }
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(500, f"Upload failed: {str(e)}")


@router.post("/api/register")
async def create_registration(
    request: RegistrationJobCreate,
    background_tasks: BackgroundTasks
) -> dict:
    """Create and start a registration job."""
    manager = get_job_manager()

    # Validate images exist
    if request.source_image_id not in manager.images:
        raise HTTPException(404, "Source image not found")
    if request.reference_image_id not in manager.images:
        raise HTTPException(404, "Reference image not found")

    job = manager.create_job(request)
    manager.start_job(job.job_id)

    return {
        "job_id": job.job_id,
        "status": job.status.value,
        "message": "Registration job started"
    }


@router.post("/api/register/multi")
async def create_multi_image_registration(
    background_tasks: BackgroundTasks
) -> dict:
    """Create a multi-image registration job for mosaic generation."""
    # Placeholder for multi-image registration
    return {"message": "Multi-image registration endpoint", "status": "not_implemented"}


@router.get("/api/job/{job_id}")
async def get_job_status(job_id: str) -> dict:
    """Get registration job status and progress."""
    manager = get_job_manager()
    job = manager.get_job(job_id)

    if not job:
        raise HTTPException(404, "Job not found")

    return {
        "job_id": job.job_id,
        "status": job.status.value,
        "progress": job.progress,
        "stage": job.stage,
        "created_at": job.created_at.isoformat() if job.created_at else None,
        "runtime_seconds": job.runtime_seconds,
        "error_message": job.error_message,
    }


@router.get("/api/result/{job_id}")
async def get_result(job_id: str) -> dict:
    """Get registration results."""
    manager = get_job_manager()
    result = manager.get_result(job_id)

    if not result:
        job = manager.get_job(job_id)
        if job and job.status == JobStatus.PROCESSING:
            return {"status": "processing", "message": "Job still processing"}
        raise HTTPException(404, "Result not found")

    # Return without binary image data
    return {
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
        "output_files": {k: f"/api/result/{job_id}/image/{k}"
                         for k in result.output_files.keys()
                         if isinstance(result.output_files[k], __import__("numpy").ndarray)},
    }


@router.get("/api/result/{job_id}/image/{image_key}")
async def get_result_image(job_id: str, image_key: str):
    """Get a result image file."""
    manager = get_job_manager()
    result = manager.get_result(job_id)

    if not result:
        raise HTTPException(404, "Result not found")

    if image_key not in result.output_files:
        raise HTTPException(404, f"Image '{image_key}' not found")

    import cv2
    import numpy as np
    import tempfile

    image = result.output_files[image_key]
    if not isinstance(image, np.ndarray):
        raise HTTPException(400, "Not an image")

    # Save to temp file
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        cv2.imwrite(f.name, image)
        return FileResponse(f.name, media_type="image/png",
                            filename=f"{image_key}.png")


@router.get("/api/result/{job_id}/matches")
async def get_matches(job_id: str) -> dict:
    """Get match points as JSON."""
    manager = get_job_manager()
    result = manager.get_result(job_id)

    if not result:
        raise HTTPException(404, "Result not found")

    matches = [m.model_dump() for m in result.correspondences.matches]
    return {
        "job_id": job_id,
        "total_matches": len(matches),
        "inliers": sum(1 for m in matches if m["is_inlier"]),
        "matches": matches
    }


@router.get("/api/result/{job_id}/metrics")
async def get_metrics(job_id: str) -> dict:
    """Get evaluation metrics."""
    manager = get_job_manager()
    result = manager.get_result(job_id)

    if not result:
        raise HTTPException(404, "Result not found")

    return result.metrics.model_dump()


@router.get("/api/result/{job_id}/download")
async def download_results(job_id: str):
    """Download all results as a zip."""
    manager = get_job_manager()
    result_dir = os.path.join(manager.config.storage.results_dir, job_id)

    if not os.path.exists(result_dir):
        raise HTTPException(404, "Results not found")

    import zipfile
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tmp:
        with zipfile.ZipFile(tmp.name, 'w', zipfile.ZIP_DEFLATED) as zf:
            for root, dirs, files in os.walk(result_dir):
                for file in files:
                    file_path = os.path.join(root, file)
                    arcname = os.path.relpath(file_path, result_dir)
                    zf.write(file_path, arcname)

        return FileResponse(tmp.name, media_type="application/zip",
                            filename=f"registration_{job_id}.zip")


@router.post("/api/benchmark")
async def run_benchmark(
    source_image_id: str = Form(...),
    reference_image_id: str = Form(...),
    methods: str = Form("sift,orb,akaze")
) -> dict:
    """Run a benchmark comparing multiple feature extraction methods."""
    manager = get_job_manager()

    source_upload = manager.images.get(source_image_id)
    reference_upload = manager.images.get(reference_image_id)

    if not source_upload or not reference_upload:
        raise HTTPException(404, "Images not found")

    import cv2
    source_image = cv2.imread(source_upload.file_path, cv2.IMREAD_UNCHANGED)
    reference_image = cv2.imread(reference_upload.file_path, cv2.IMREAD_UNCHANGED)

    if source_image is None or reference_image is None:
        raise HTTPException(400, "Failed to load images")

    method_list = [m.strip() for m in methods.split(",")]
    benchmark = BenchmarkPipeline()
    results = benchmark.run_benchmark(source_image, reference_image, method_list)

    return {
        "source_image": source_upload.original_filename,
        "reference_image": reference_upload.original_filename,
        "methods": method_list,
        "results": results
    }


@router.get("/api/dashboard")
async def get_dashboard():
    """Get dashboard statistics."""
    manager = get_job_manager()
    return manager.get_dashboard_stats()
