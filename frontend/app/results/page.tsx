'use client'

import { useState, useEffect } from 'react'

interface Job {
  job_id: string
  status: string
  created_at: string | null
  runtime_seconds: number | null
  progress: number
  stage: string
  error_message?: string
}

export default function ResultsPage() {
  const [jobs, setJobs] = useState<Job[]>([])
  const [selectedJob, setSelectedJob] = useState<string | null>(null)
  const [result, setResult] = useState<any>(null)
  const [matches, setMatches] = useState<any>(null)

  useEffect(() => {
    fetch('/api/dashboard')
      .then(r => r.json())
      .then(data => setJobs(data.recent_jobs || []))
      .catch(() => {})
  }, [])

  useEffect(() => {
    if (!selectedJob) return
    Promise.all([
      fetch(`/api/result/${selectedJob}`).then(r => r.json()),
      fetch(`/api/result/${selectedJob}/matches`).then(r => r.json()).catch(() => null),
    ]).then(([r, m]) => {
      setResult(r)
      setMatches(m)
    }).catch(() => {})
  }, [selectedJob])

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-semibold text-moonlight">Registration Results</h1>
        <p className="text-sm text-lunar-400 mt-1">View past registration jobs and their results</p>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <div className="card md:col-span-1">
          <div className="card-header">Jobs</div>
          <div className="space-y-2 max-h-[600px] overflow-y-auto scrollbar-thin">
            {jobs.length === 0 ? (
              <div className="text-sm text-lunar-400 text-center py-4">No jobs yet</div>
            ) : jobs.map(job => (
              <button
                key={job.job_id}
                onClick={() => setSelectedJob(job.job_id)}
                className={`w-full text-left p-3 rounded-lg border transition-colors ${
                  selectedJob === job.job_id
                    ? 'border-accent-blue bg-accent-blue/10'
                    : 'border-lunar-700 bg-lunar-800/50 hover:bg-lunar-800'
                }`}
              >
                <div className="flex items-center justify-between">
                  <span className={`badge ${
                    job.status === 'completed' ? 'badge-success' :
                    job.status === 'failed' ? 'badge-error' : 'badge-warning'
                  }`}>
                    {job.status}
                  </span>
                  <span className="text-xs text-lunar-400 font-mono">
                    {job.job_id.slice(0, 8)}
                  </span>
                </div>
                <div className="text-xs text-lunar-300 mt-1">
                  {job.created_at ? new Date(job.created_at).toLocaleString() : '—'}
                </div>
                {job.runtime_seconds && (
                  <div className="text-xs text-lunar-500 mt-0.5">
                    {job.runtime_seconds.toFixed(1)}s
                  </div>
                )}
              </button>
            ))}
          </div>
        </div>

        <div className="card md:col-span-2">
          {selectedJob && result ? (
            <div className="space-y-4">
              <div className="card-header">
                Result: {selectedJob.slice(0, 8)}
              </div>

              {result.status === 'completed' ? (
                <>
                  <div className="stat-grid">
                    <div className="bg-lunar-800/50 p-3 rounded-lg">
                      <div className="metric-label">Matches</div>
                      <div className="metric-value text-lg">{result.correspondences?.total ?? 0}</div>
                    </div>
                    <div className="bg-lunar-800/50 p-3 rounded-lg">
                      <div className="metric-label">Inliers</div>
                      <div className="metric-value text-lg">{result.correspondences?.inliers ?? 0}</div>
                    </div>
                    <div className="bg-lunar-800/50 p-3 rounded-lg">
                      <div className="metric-label">Inlier Ratio</div>
                      <div className="metric-value text-lg">
                        {((result.correspondences?.inlier_ratio ?? 0) * 100).toFixed(1)}%
                      </div>
                    </div>
                    <div className="bg-lunar-800/50 p-3 rounded-lg">
                      <div className="metric-label">RMSE</div>
                      <div className="metric-value text-lg">
                        {result.metrics?.rmse !== null ? (result.metrics?.rmse ?? 0).toFixed(3) : 'N/A'}
                      </div>
                    </div>
                  </div>

                  {result.output_files && (
                    <div>
                      <div className="text-sm font-medium text-moonlight mb-2">Output Images</div>
                      <div className="grid grid-cols-2 gap-3">
                        {Object.entries(result.output_files).map(([key, url]) => (
                          <div key={key} className="viewer-container">
                            <img src={url as string} alt={key}
                              className="w-full h-40 object-cover" />
                            <div className="text-xs text-center py-1.5 text-lunar-400 capitalize bg-lunar-900">
                              {key.replace(/_/g, ' ')}
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                  {result.transformation && (
                    <div>
                      <div className="text-sm font-medium text-moonlight mb-2">Transformation Matrix</div>
                      <pre className="bg-lunar-800 p-3 rounded-lg text-xs text-lunar-300 font-mono overflow-x-auto">
                        {JSON.stringify(result.transformation.matrix, null, 2)}
                      </pre>
                    </div>
                  )}

                  {matches && matches.matches && (
                    <div>
                      <div className="text-sm font-medium text-moonlight mb-2">
                        Match Points ({matches.matches.length})
                      </div>
                      <div className="max-h-48 overflow-y-auto scrollbar-thin bg-lunar-800 rounded-lg">
                        <table className="w-full text-xs">
                          <thead className="sticky top-0 bg-lunar-800">
                            <tr className="text-lunar-400 text-left">
                              <th className="p-2">Src X</th>
                              <th className="p-2">Src Y</th>
                              <th className="p-2">Ref X</th>
                              <th className="p-2">Ref Y</th>
                              <th className="p-2">Conf</th>
                              <th className="p-2">Inlier</th>
                            </tr>
                          </thead>
                          <tbody>
                            {matches.matches.slice(0, 50).map((m: any, i: number) => (
                              <tr key={i} className="border-t border-lunar-700">
                                <td className="p-2 font-mono">{m.source_x.toFixed(1)}</td>
                                <td className="p-2 font-mono">{m.source_y.toFixed(1)}</td>
                                <td className="p-2 font-mono">{m.reference_x.toFixed(1)}</td>
                                <td className="p-2 font-mono">{m.reference_y.toFixed(1)}</td>
                                <td className="p-2 font-mono">{m.confidence.toFixed(3)}</td>
                                <td className="p-2">
                                  <span className={m.is_inlier ? 'text-accent-green' : 'text-accent-red'}>
                                    {m.is_inlier ? '●' : '○'}
                                  </span>
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  )}

                  <div className="flex gap-3">
                    <a href={`/api/result/${selectedJob}/download`}
                      className="btn-primary">Download All</a>
                    <a href={`/api/result/${selectedJob}/matches`}
                      className="btn-secondary">Matches JSON</a>
                    <a href={`/api/result/${selectedJob}/metrics`}
                      className="btn-secondary">Metrics JSON</a>
                  </div>
                </>
              ) : (
                <div className="text-center py-8">
                  <div className="badge badge-error">Failed</div>
                  <div className="text-sm text-accent-red mt-2">
                    {result.error_message || 'Registration failed'}
                  </div>
                </div>
              )}
            </div>
          ) : (
            <div className="text-center py-16 text-lunar-400 text-sm">
              Select a job to view its results
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
