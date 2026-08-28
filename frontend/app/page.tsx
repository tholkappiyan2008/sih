'use client'

import { useState, useEffect } from 'react'

interface DashboardStats {
  total_registrations: number
  successful_registrations: number
  failed_registrations: number
  average_rmse: number | null
  average_inlier_ratio: number | null
  recent_jobs: Array<{
    job_id: string
    status: string
    created_at: string | null
    runtime_seconds: number | null
  }>
}

export default function Dashboard() {
  const [stats, setStats] = useState<DashboardStats | null>(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    fetch('/api/dashboard')
      .then(r => r.json())
      .then(setStats)
      .catch(() => setStats({
        total_registrations: 0,
        successful_registrations: 0,
        failed_registrations: 0,
        average_rmse: null,
        average_inlier_ratio: null,
        recent_jobs: []
      }))
      .finally(() => setLoading(false))
  }, [])

  const StatCard = ({ label, value, sub }: { label: string; value: string | number; sub?: string }) => (
    <div className="card">
      <div className="metric-label">{label}</div>
      <div className="metric-value mt-1">{value}</div>
      {sub && <div className="text-xs text-lunar-400 mt-1">{sub}</div>}
    </div>
  )

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-semibold text-moonlight">Dashboard</h1>
        <p className="text-sm text-lunar-400 mt-1">
          Chandrayaan-2 Multi-Modal Image Registration System
        </p>
      </div>

      <div className="stat-grid">
        <StatCard
          label="Total Registrations"
          value={stats?.total_registrations ?? 0}
        />
        <StatCard
          label="Successful"
          value={stats?.successful_registrations ?? 0}
          sub={stats?.failed_registrations ? `${stats.failed_registrations} failed` : undefined}
        />
        <StatCard
          label="Avg RMSE"
          value={stats?.average_rmse !== null ? (stats?.average_rmse ?? 0).toFixed(3) : 'N/A'}
          sub="pixels"
        />
        <StatCard
          label="Avg Inlier Ratio"
          value={stats?.average_inlier_ratio !== null
            ? ((stats?.average_inlier_ratio ?? 0) * 100).toFixed(1) + '%'
            : 'N/A'}
        />
      </div>

      <div className="card">
        <div className="card-header">Recent Jobs</div>
        {stats?.recent_jobs && stats.recent_jobs.length > 0 ? (
          <div className="space-y-2">
            {stats.recent_jobs.map(job => (
              <div key={job.job_id} className="flex items-center justify-between py-2 px-3 bg-lunar-800/50 rounded-lg">
                <div className="flex items-center gap-3">
                  <span className={`badge ${
                    job.status === 'completed' ? 'badge-success' :
                    job.status === 'failed' ? 'badge-error' : 'badge-warning'
                  }`}>
                    {job.status}
                  </span>
                  <span className="text-xs text-lunar-300 font-mono">{job.job_id.slice(0, 8)}</span>
                </div>
                <div className="text-xs text-lunar-400">
                  {job.created_at ? new Date(job.created_at).toLocaleString() : '—'}
                  {job.runtime_seconds ? ` (${job.runtime_seconds.toFixed(1)}s)` : ''}
                </div>
              </div>
            ))}
          </div>
        ) : (
          <div className="text-center py-8 text-lunar-400 text-sm">
            No registrations yet. Upload images to get started.
          </div>
        )}
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <div className="card">
          <div className="card-header">System Overview</div>
          <div className="space-y-3 text-sm">
            <div className="flex justify-between">
              <span className="text-lunar-400">Backend API</span>
              <span className="badge badge-success">Running</span>
            </div>
            <div className="flex justify-between">
              <span className="text-lunar-400">Feature Detectors</span>
              <span className="text-moonlight">SIFT, ORB, AKAZE</span>
            </div>
            <div className="flex justify-between">
              <span className="text-lunar-400">Registration Models</span>
              <span className="text-moonlight">Translation, Similarity, Affine, Homography</span>
            </div>
            <div className="flex justify-between">
              <span className="text-lunar-400">Sensors Supported</span>
              <span className="text-moonlight">OHRC, TMC-2, IIRS, Generic</span>
            </div>
            <div className="flex justify-between">
              <span className="text-lunar-400">Deep Features</span>
              <span className="badge badge-info">Adapter Ready</span>
            </div>
          </div>
        </div>

        <div className="card">
          <div className="card-header">Quick Actions</div>
          <div className="space-y-3">
            <a href="/register" className="block w-full btn-primary text-center">
              New Registration
            </a>
            <a href="/benchmark" className="block w-full btn-secondary text-center">
              Run Benchmark
            </a>
            <a href="/results" className="block w-full btn-secondary text-center">
              View All Results
            </a>
          </div>
        </div>
      </div>

      <div className="card">
        <div className="card-header">Pipeline Architecture</div>
        <div className="overflow-x-auto">
          <div className="flex items-center gap-2 py-2 text-xs font-mono text-lunar-300 min-w-max">
            {[
              'Upload', 'Preprocess', 'Feature Extract', 'Match',
              'RANSAC', 'Register', 'Evaluate', 'Export'
            ].map((stage, i) => (
              <div key={stage} className="flex items-center gap-2">
                <div className="px-3 py-1.5 bg-lunar-800 rounded border border-lunar-600">
                  {stage}
                </div>
                {i < 7 && <span className="text-lunar-500">→</span>}
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  )
}
