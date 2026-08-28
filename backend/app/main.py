"""Lunar Registration System - FastAPI Application"""
import os
import sys
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from .api.routes import router
from .core.config import get_config

config = get_config()

app = FastAPI(
    title="Lunar Registration System",
    description="Multi-modal, Sun angle and scale invariant image correspondence "
                "using Chandrayaan-2 optical images",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:3001"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# API routes
app.include_router(router)

# Serve result files
results_dir = config.storage.results_dir
os.makedirs(results_dir, exist_ok=True)


@app.get("/")
async def root():
    return {
        "name": "Lunar Registration System",
        "version": "1.0.0",
        "docs": "/docs",
        "endpoints": {
            "upload": "POST /api/upload",
            "register": "POST /api/register",
            "job_status": "GET /api/job/{job_id}",
            "result": "GET /api/result/{job_id}",
            "matches": "GET /api/result/{job_id}/matches",
            "metrics": "GET /api/result/{job_id}/metrics",
            "download": "GET /api/result/{job_id}/download",
            "benchmark": "POST /api/benchmark",
            "dashboard": "GET /api/dashboard",
        }
    }


@app.get("/health")
async def health():
    return {"status": "healthy"}
