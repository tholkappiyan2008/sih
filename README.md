# 🌙 Lunar Registration System

## Multi-modal, Sun angle and scale invariant image correspondence using Chandrayaan-2 optical images

**Smart India Hackathon 2026**

---

## Problem Statement

Build a generic software solution that accepts two or more lunar images acquired from different Chandrayaan-2 sensors or different acquisition conditions, automatically finds corresponding physical points/features, geometrically registers the images, and produces an aligned lunar mosaic/map while reporting quantitative accuracy metrics.

### Why Lunar Registration is Difficult

- **Extreme illumination variation**: Sun angle differences create dramatically different shadows and highlights on the same terrain
- **Scale differences**: OHRC (0.3m/px) vs TMC-2 (5m/px) vs IIRS (80m/px) represent vastly different resolutions
- **Sensor modality**: Panchromatic (OHRC, TMC-2) vs Hyperspectral (IIRS) produce fundamentally different data
- **Featureless terrain**: Large areas of lunar surface lack distinctive features
- **Extreme dynamic range**: Crater interiors in shadow vs sunlit surfaces

### Chandrayaan-2 Sensors

| Sensor | Resolution | Type | Use Case |
|--------|-----------|------|----------|
| **OHRC** | 0.3 m/px | Panchromatic | High-resolution crater/terrain detail |
| **TMC-2** | 5 m/px | Panchromatic | Terrain mapping, stereo pairs |
| **IIRS** | 80 m/px | Hyperspectral (256 bands) | Mineral composition, spectral analysis |

---

## Architecture

```
           CHANDRAYAAN-2 IMAGES
                    │
       ┌────────────┼────────────┐
       ↓            ↓            ↓
     OHRC          TMC          IIRS
       │            │            │
       └────────────┼────────────┘
                    ↓
              PREPROCESSING
                    ↓
             MULTI-SCALE DATA
                    ↓
          FEATURE REPRESENTATION
                    ↓
        MULTI-MODAL CORRESPONDENCE
                    ↓
             MATCH CONFIDENCE
                    ↓
           SPATIAL DISTRIBUTION
                    ↓
                 RANSAC
                    ↓
          GEOMETRIC REGISTRATION
                    ↓
            SUB-PIXEL REFINEMENT
                    ↓
             REGISTERED IMAGES
                    ↓
            MULTI-IMAGE MOSAIC
                    ↓
             LUNAR REFERENCE MAP
```

### Backend Pipeline Stages

1. **Image Ingestion** - Upload, validation, metadata extraction
2. **Sensor Detection** - Auto-detect OHRC/TMC-2/IIRS or manual override
3. **Sensor-Specific Preprocessing** - Different pipelines per sensor
4. **Preprocessing Engine** - Normalization, CLAHE, denoising, invalid value handling
5. **Multi-Scale Pyramid** - Gaussian/Laplacian pyramids for coarse-to-fine matching
6. **Feature Extraction** - SIFT, ORB, AKAZE (classical) + SuperPoint, LoFTR (deep)
7. **Correspondence Matching** - Descriptor matching with ratio test and mutual check
8. **Spatial Distribution Filtering** - Grid-based match selection for uniform coverage
9. **Geometric Registration** - RANSAC with translation/similarity/affine/homography models
10. **Sub-pixel Refinement** - Phase correlation and quadratic peak fitting
11. **Image Warping** - Transform source to reference frame
12. **Visualization Generation** - Overlay, checkerboard, difference, match lines
13. **Evaluation** - RMSE, MAE, inlier ratio, spatial coverage metrics
14. **Export** - GeoTIFF, PNG, CSV, JSON, comprehensive report

---

## Classical Baseline Pipeline

```
SIFT/ORB/AKAZE
  → descriptor matching (BFMatcher + KNN)
  → Lowe's ratio test
  → mutual nearest-neighbor check
  → spatial distribution filtering
  → RANSAC geometric verification
  → auto-select best transformation model
  → sub-pixel refinement
  → image warping
  → evaluation metrics
```

## Advanced Pipeline (Future)

```
Multi-scale preprocessing
  → learned feature extraction (SuperPoint/LoFTR)
  → learned correspondence matching (SuperGlue/LightGlue)
  → confidence filtering
  → geometric verification
  → transformation estimation
  → local refinement
  → sub-pixel refinement
  → registration
  → mosaic generation
```

---

## Sun-Angle Robustness

The system explicitly handles illumination variation through:
- **Intensity normalization** (min-max, z-score, percentile clipping)
- **CLAHE** (Contrast Limited Adaptive Histogram Equalization)
- **Gamma correction**
- **Per-sensor normalization** (16-bit to 8-bit conversion, invalid value masking)

## Scale Robustness

- **Multi-scale Gaussian pyramid** for coarse-to-fine matching
- **Auto-detection** of scale ratio between images
- **Scale-aware matching** with feature size normalization

---

## Sub-pixel Refinement

After coarse RANSAC-based registration, the system refines match coordinates using:
- **Phase correlation** on local patches
- **Quadratic peak fitting** for sub-pixel maxima
- **Modular interface** for future learned refinement

---

## Mosaic Generation

For multiple overlapping images:
1. **Pairwise matching** between all image pairs
2. **Registration graph** construction
3. **Reference image selection** (most connected/overlap)
4. **Global transformation estimation**
5. **Weighted blending** with distance-based weights
6. **Quality assessment** (overlap consistency, seam error, coverage)

---

## Installation

### Backend

```bash
cd backend
pip install -r requirements.txt
```

### Frontend

```bash
cd frontend
npm install
```

---

## Running Locally

### Backend

```bash
cd backend
uvicorn app.main:app --reload --port 8000
```

### Frontend

```bash
cd frontend
npm run dev
```

The frontend runs on `http://localhost:3000` and proxies API calls to the backend on `http://localhost:8000`.

### Generate Sample Data

```bash
cd lunar-registration
python scripts/generate_synthetic_data.py data/samples
```

---

## Running with Docker

```bash
cd docker
docker-compose up --build
```

---

## Running with GPU

Install CUDA-enabled PyTorch:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

The system automatically detects GPU availability and uses it when available.

---

## API Documentation

Once the backend is running, visit:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

### Key Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/upload` | Upload an image |
| POST | `/api/register` | Start a registration job |
| GET | `/api/job/{id}` | Get job status and progress |
| GET | `/api/result/{id}` | Get registration results |
| GET | `/api/result/{id}/matches` | Get match points |
| GET | `/api/result/{id}/metrics` | Get evaluation metrics |
| GET | `/api/result/{id}/download` | Download all results as ZIP |
| POST | `/api/benchmark` | Run benchmark comparison |
| GET | `/api/dashboard` | Get dashboard statistics |

---

## Configuration

All parameters are configurable via `configs/default.yaml`:

```yaml
matching:
  method: auto
  classical:
    detector: sift
    ratio_threshold: 0.75
ransac:
  threshold: 3.0
  max_iterations: 5000
preprocessing:
  normalization:
    method: percentile
  contrast:
    clahe: true
subpixel:
  enabled: true
  method: phase_correlation
```

---

## Project Structure

```
lunar-registration/
├── frontend/              # Next.js + React + TypeScript + Tailwind
│   ├── app/               # Pages (Dashboard, Register, Results, Benchmark)
│   ├── components/        # Reusable UI components
│   └── lib/               # Utility functions
├── backend/               # Python + FastAPI
│   ├── app/
│   │   ├── api/           # API routes
│   │   ├── core/          # Configuration
│   │   ├── models/        # Pydantic schemas
│   │   ├── preprocessing/ # Image preprocessing
│   │   ├── features/      # Feature extraction (classical + deep)
│   │   ├── matching/      # Correspondence matching
│   │   ├── registration/  # Geometric registration + RANSAC
│   │   ├── refinement/    # Sub-pixel refinement
│   │   ├── mosaic/        # Multi-image mosaic generation
│   │   ├── evaluation/    # Quality metrics
│   │   ├── services/      # Job management, sensor processing
│   │   └── utils/         # Export utilities
│   └── tests/             # Unit tests
├── ml/                    # ML training pipeline (future)
├── data/                  # Data storage
├── configs/               # YAML configuration
├── docker/                # Docker deployment
├── scripts/               # Utility scripts
└── docs/                  # Documentation
```

---

## Future Improvements

1. **Deep Feature Integration**: SuperPoint + SuperGlue/LightGlue for learned matching
2. **LoFTR Integration**: Detector-free dense matching
3. **Multi-modal encoders**: Separate encoders per sensor → shared feature space
4. **Bundle adjustment**: Global optimization for multi-image mosaics
5. **GeoTIFF full support**: Complete geospatial metadata preservation
6. **PDS4 support**: Chandrayaan-2 native format parsing
7. **PDF report generation**: Automated scientific reports
8. **Real-time preview**: WebSocket-based processing updates
9. **Batch processing**: Multi-pair registration pipeline
10. **Cloud deployment**: AWS/GCP with GPU instances

---

## Testing

```bash
cd backend
pytest tests/ -v
```

---

## Scientific Honesty

This system:
- **Never fabricates** RMSE, accuracy, match counts, or metadata
- Labels synthetic evaluation results clearly
- Does not claim sub-pixel accuracy unless measurements support it
- Reports both successes and failures transparently
- Shows actual transformation parameters (not just "registration complete")

---

## License

Built for Smart India Hackathon 2026.
