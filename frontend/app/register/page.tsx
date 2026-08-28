'use client'

import { useState, useCallback } from 'react'

interface ImageUpload {
  image_id: string
  filename: string
  metadata: any
  sensor_type: string
}

interface JobStatus {
  job_id: string
  status: string
  progress: number
  stage: string
  error_message?: string
}

const STAGES = [
  'sensor_detection',
  'source_preprocessing',
  'reference_preprocessing',
  'feature_extraction',
  'correspondence_matching',
  'spatial_filtering',
  'ransac',
  'subpixel_refinement',
  'warping',
  'visualization',
  'evaluation'
]

const STAGE_LABELS: Record<string, string> = {
  sensor_detection: 'Sensor Detection',
  source_preprocessing: 'Source Preprocessing',
  reference_preprocessing: 'Reference Preprocessing',
  feature_extraction: 'Feature Extraction',
  correspondence_matching: 'Correspondence Matching',
  spatial_filtering: 'Spatial Distribution Filter',
  ransac: 'RANSAC + Transformation Estimation',
  subpixel_refinement: 'Sub-pixel Refinement',
  warping: 'Image Warping',
  visualization: 'Visualization Generation',
  evaluation: 'Evaluation & Metrics',
}

export default function RegisterPage() {
  const [sourceImage, setSourceImage] = useState<ImageUpload | null>(null)
  const [referenceImage, setReferenceImage] = useState<ImageUpload | null>(null)
  const [sensorType, setSensorType] = useState('unknown')
  const [matchingMethod, setMatchingMethod] = useState('auto')
  const [registrationModel, setRegistrationModel] = useState('auto')
  const [enableSubpixel, setEnableSubpixel] = useState(true)
  const [generatingMosaic, setGeneratingMosaic] = useState(false)
  const [job, setJob] = useState<JobStatus | null>(null)
  const [result, setResult] = useState<any>(null)
  const [uploading, setUploading] = useState(false)

  const uploadFile = useCallback(async (file: File): Promise<ImageUpload | null> => {
    setUploading(true)
    try {
      const formData = new FormData()
      formData.append('file', file)
      formData.append('sensor_type', sensorType)

      const res = await fetch('/api/upload', {
        method: 'POST',
        body: formData,
      })
      if (!res.ok) throw new Error('Upload failed')
      return await res.json()
    } catch (e) {
      console.error('Upload error:', e)
      return null
    } finally {
      setUploading(false)
    }
  }, [sensorType])

  const handleFileSelect = useCallback(async (e: React.ChangeEvent<HTMLInputElement>, type: 'source' | 'reference') => {
    const file = e.target.files?.[0]
    if (!file) return

    const upload = await uploadFile(file)
    if (upload) {
      if (type === 'source') setSourceImage(upload)
      else setReferenceImage(upload)
    }
  }, [uploadFile])

  const startRegistration = async () => {
    if (!sourceImage || !referenceImage) return

    const res = await fetch('/api/register', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        source_image_id: sourceImage.image_id,
        reference_image_id: referenceImage.image_id,
        sensor_type: sensorType,
        matching_method: matchingMethod,
        registration_model: registrationModel,
        enable_subpixel: enableSubpixel,
        generate_mosaic: generatingMosaic,
      }),
    })

    const data = await res.json()
    setJob({ job_id: data.job_id, status: 'processing', progress: 0, stage: '' })
    setResult(null)

    // Poll for status
    pollJobStatus(data.job_id)
  }

  const pollJobStatus = async (jobId: string) => {
    const interval = setInterval(async () => {
      try {
        const res = await fetch(`/api/job/${jobId}`)
        const data = await res.json()
        setJob(data)

        if (data.status === 'completed' || data.status === 'failed') {
          clearInterval(interval)
          if (data.status === 'completed') {
            const resultRes = await fetch(`/api/result/${jobId}`)
            setResult(await resultRes.json())
          }
        }
      } catch {
        clearInterval(interval)
      }
    }, 1000)
  }

  const FileDropZone = ({ label, image, onUpload }: {
    label: string; image: ImageUpload | null; onUpload: (e: React.ChangeEvent<HTMLInputElement>) => void
  }) => (
    <div className={`card ${image ? 'border-accent-green/50' : ''}`}>
      <div className="card-header">{label}</div>
      {image ? (
        <div className="space-y-2">
          <div className="text-sm text-moonlight font-mono truncate">{image.filename}</div>
          {image.metadata && (
            <div className="text-xs text-lunar-400 space-y-1">
              <div>{image.metadata.width} × {image.metadata.height} px</div>
              <div>{image.metadata.channels} ch, {image.metadata.bit_depth}-bit {image.metadata.data_type}</div>
              {image.metadata.has_geospatial_metadata && (
                <div className="badge badge-info">GeoTIFF</div>
              )}
            </div>
          )}
          <button onClick={() => {}} className="text-xs text-accent-red hover:underline">
            Remove
          </button>
        </div>
      ) : (
        <label className="block border-2 border-dashed border-lunar-600 rounded-lg p-6 text-center cursor-pointer hover:border-lunar-400 transition-colors">
          <input type="file" className="hidden" accept=".tif,.tiff,.png,.jpg,.jpeg" onChange={onUpload} />
          <div className="text-sm text-lunar-400">
            {uploading ? 'Uploading...' : 'Drop image or click to upload'}
          </div>
          <div className="text-xs text-lunar-500 mt-1">TIFF, PNG, JPEG up to 500MB</div>
        </label>
      )}
    </div>
  )

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-semibold text-moonlight">New Registration</h1>
        <p className="text-sm text-lunar-400 mt-1">Upload source and reference images to register</p>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <FileDropZone label="Source Image" image={sourceImage}
          onUpload={(e) => handleFileSelect(e, 'source')} />
        <FileDropZone label="Reference Image" image={referenceImage}
          onUpload={(e) => handleFileSelect(e, 'reference')} />
      </div>

      <div className="card">
        <div className="card-header">Configuration</div>
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
          <div>
            <label className="text-xs text-lunar-400 block mb-1">Sensor Type</label>
            <select value={sensorType} onChange={e => setSensorType(e.target.value)} className="select">
              <option value="unknown">Auto-detect</option>
              <option value="ohrc">OHRC</option>
              <option value="tmc2">TMC-2</option>
              <option value="iirs">IIRS</option>
            </select>
          </div>
          <div>
            <label className="text-xs text-lunar-400 block mb-1">Matching Method</label>
            <select value={matchingMethod} onChange={e => setMatchingMethod(e.target.value)} className="select">
              <option value="auto">Auto (Best Available)</option>
              <option value="classical">Classical (SIFT/ORB/AKAZE)</option>
              <option value="deep">Deep (SuperPoint/LoFTR)</option>
            </select>
          </div>
          <div>
            <label className="text-xs text-lunar-400 block mb-1">Registration Model</label>
            <select value={registrationModel} onChange={e => setRegistrationModel(e.target.value)} className="select">
              <option value="auto">Auto-select</option>
              <option value="translation">Translation</option>
              <option value="similarity">Similarity</option>
              <option value="affine">Affine</option>
              <option value="homography">Homography</option>
            </select>
          </div>
          <div>
            <label className="text-xs text-lunar-400 block mb-1">Options</label>
            <div className="space-y-2 mt-1">
              <label className="flex items-center gap-2 text-xs text-lunar-300">
                <input type="checkbox" checked={enableSubpixel}
                  onChange={e => setEnableSubpixel(e.target.checked)}
                  className="rounded border-lunar-500" />
                Sub-pixel refinement
              </label>
              <label className="flex items-center gap-2 text-xs text-lunar-300">
                <input type="checkbox" checked={generatingMosaic}
                  onChange={e => setGeneratingMosaic(e.target.checked)}
                  className="rounded border-lunar-500" />
                Generate mosaic
              </label>
            </div>
          </div>
        </div>
      </div>

      <button
        onClick={startRegistration}
        disabled={!sourceImage || !referenceImage || !!job}
        className="w-full btn-primary py-3 text-lg"
      >
        {job?.status === 'processing' ? 'Processing...' : 'REGISTER IMAGES'}
      </button>

      {job && (
        <div className="card">
          <div className="card-header">Processing Pipeline</div>
          <div className="space-y-1">
            {STAGES.map(stage => {
              const stageIdx = STAGES.indexOf(stage)
              const currentIdx = STAGES.indexOf(job.stage)
              let status = 'pending'
              if (stageIdx < currentIdx) status = 'completed'
              else if (stageIdx === currentIdx) status = job.status === 'completed' ? 'completed' : 'running'
              else if (job.status === 'failed' && stageIdx === currentIdx) status = 'failed'

              return (
                <div key={stage} className={`pipeline-stage ${status}`}>
                  <span className={`w-5 h-5 rounded-full flex items-center justify-center text-xs ${
                    status === 'completed' ? 'bg-accent-green text-lunar-900' :
                    status === 'running' ? 'bg-accent-blue text-lunar-900' :
                    status === 'failed' ? 'bg-accent-red text-lunar-900' :
                    'bg-lunar-700 text-lunar-400'
                  }`}>
                    {status === 'completed' ? '✓' : status === 'running' ? '●' : status === 'failed' ? '✗' : '○'}
                  </span>
                  <span className={`text-sm ${status === 'running' ? 'text-moonlight' : status === 'completed' ? 'text-lunar-300' : 'text-lunar-500'}`}>
                    {STAGE_LABELS[stage] || stage}
                  </span>
                </div>
              )
            })}
          </div>
          {job.status === 'processing' && (
            <div className="mt-3">
              <div className="w-full bg-lunar-800 rounded-full h-1.5">
                <div className="bg-accent-blue h-1.5 rounded-full transition-all duration-500"
                  style={{ width: `${job.progress}%` }} />
              </div>
              <div className="text-xs text-lunar-400 mt-1">{job.progress}% complete</div>
            </div>
          )}
          {job.error_message && (
            <div className="mt-3 p-3 bg-accent-red/10 border border-accent-red/30 rounded-lg text-sm text-accent-red">
              {job.error_message}
            </div>
          )}
        </div>
      )}

      {result && (
        <div className="space-y-4">
          <h2 className="text-lg font-semibold text-moonlight">Results</h2>

          <div className="stat-grid">
            <div className="card">
              <div className="metric-label">Matches</div>
              <div className="metric-value">{result.correspondences?.total ?? 0}</div>
            </div>
            <div className="card">
              <div className="metric-label">Inliers</div>
              <div className="metric-value">{result.correspondences?.inliers ?? 0}</div>
            </div>
            <div className="card">
              <div className="metric-label">Inlier Ratio</div>
              <div className="metric-value">
                {((result.correspondences?.inlier_ratio ?? 0) * 100).toFixed(1)}%
              </div>
            </div>
            <div className="card">
              <div className="metric-label">RMSE</div>
              <div className="metric-value">
                {result.metrics?.rmse !== null ? (result.metrics?.rmse ?? 0).toFixed(3) : 'N/A'}
              </div>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-4">
            {result.transformation && (
              <div className="card">
                <div className="card-header">Transformation</div>
                <div className="text-xs text-lunar-300 font-mono space-y-1">
                  <div>Model: {result.transformation.model_type}</div>
                  <div>Inliers: {result.transformation.inlier_count}</div>
                  <div>RMSE: {result.transformation.rmse?.toFixed(3) ?? 'N/A'}</div>
                </div>
              </div>
            )}
            <div className="card">
              <div className="card-header">Coverage</div>
              <div className="text-xs text-lunar-300 font-mono space-y-1">
                <div>Spatial Coverage: {((result.correspondences?.coverage ?? 0) * 100).toFixed(1)}%</div>
                <div>Method: {result.correspondences?.method}</div>
                <div>Runtime: {result.metrics?.runtime_seconds?.toFixed(2) ?? 'N/A'}s</div>
              </div>
            </div>
          </div>

          {result.output_files && (
            <div className="card">
              <div className="card-header">Output Images</div>
              <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
                {Object.entries(result.output_files).map(([key, url]) => (
                  <div key={key} className="viewer-container">
                    <img src={url as string} alt={key}
                      className="w-full h-32 object-cover" />
                    <div className="text-xs text-center py-1 text-lunar-400 capitalize">
                      {key.replace(/_/g, ' ')}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

          <div className="flex gap-3">
            <a href={`/api/result/${job?.job_id}/download`}
              className="btn-primary">Download Results</a>
            <a href={`/api/result/${job?.job_id}/matches`}
              className="btn-secondary">Export Matches (JSON)</a>
          </div>
        </div>
      )}
    </div>
  )
}
