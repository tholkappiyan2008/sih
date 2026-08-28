'use client'

import { useState, useCallback } from 'react'

interface BenchmarkResult {
  rmse: number | null
  inlier_count: number
  inlier_ratio: number
  coverage: number
  runtime_seconds: number
  model_type: string
  num_matches: number
  error?: string
}

export default function BenchmarkPage() {
  const [sourceId, setSourceId] = useState<string | null>(null)
  const [refId, setRefId] = useState<string | null>(null)
  const [sourceName, setSourceName] = useState('')
  const [refName, setRefName] = useState('')
  const [methods, setMethods] = useState(['sift', 'orb', 'akaze'])
  const [results, setResults] = useState<Record<string, BenchmarkResult> | null>(null)
  const [running, setRunning] = useState(false)

  const uploadFile = async (file: File): Promise<string | null> => {
    const formData = new FormData()
    formData.append('file', file)
    const res = await fetch('/api/upload', { method: 'POST', body: formData })
    if (!res.ok) return null
    const data = await res.json()
    return data.image_id
  }

  const handleUpload = async (e: React.ChangeEvent<HTMLInputElement>, type: 'source' | 'reference') => {
    const file = e.target.files?.[0]
    if (!file) return
    const id = await uploadFile(file)
    if (id) {
      if (type === 'source') { setSourceId(id); setSourceName(file.name) }
      else { setRefId(id); setRefName(file.name) }
    }
  }

  const runBenchmark = async () => {
    if (!sourceId || !refId) return
    setRunning(true)
    setResults(null)

    try {
      const formData = new FormData()
      formData.append('source_image_id', sourceId)
      formData.append('reference_image_id', refId)
      formData.append('methods', methods.join(','))

      const res = await fetch('/api/benchmark', { method: 'POST', body: formData })
      const data = await res.json()
      setResults(data.results)
    } catch (e) {
      console.error('Benchmark failed:', e)
    } finally {
      setRunning(false)
    }
  }

  const toggleMethod = (method: string) => {
    setMethods(prev =>
      prev.includes(method)
        ? prev.filter(m => m !== method)
        : [...prev, method]
    )
  }

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-semibold text-moonlight">Benchmark</h1>
        <p className="text-sm text-lunar-400 mt-1">
          Compare feature extraction methods on the same image pair
        </p>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <div className="card">
          <div className="card-header">Source Image</div>
          <label className="block border-2 border-dashed border-lunar-600 rounded-lg p-6 text-center cursor-pointer hover:border-lunar-400 transition-colors">
            <input type="file" className="hidden" accept=".tif,.tiff,.png,.jpg,.jpeg"
              onChange={e => handleUpload(e, 'source')} />
            <div className="text-sm text-lunar-400">{sourceName || 'Upload source'}</div>
          </label>
        </div>
        <div className="card">
          <div className="card-header">Reference Image</div>
          <label className="block border-2 border-dashed border-lunar-600 rounded-lg p-6 text-center cursor-pointer hover:border-lunar-400 transition-colors">
            <input type="file" className="hidden" accept=".tif,.tiff,.png,.jpg,.jpeg"
              onChange={e => handleUpload(e, 'reference')} />
            <div className="text-sm text-lunar-400">{refName || 'Upload reference'}</div>
          </label>
        </div>
      </div>

      <div className="card">
        <div className="card-header">Methods to Compare</div>
        <div className="flex flex-wrap gap-3">
          {['sift', 'orb', 'akaze'].map(method => (
            <label key={method} className={`px-4 py-2 rounded-lg border cursor-pointer transition-colors ${
              methods.includes(method)
                ? 'border-accent-blue bg-accent-blue/10 text-accent-blue'
                : 'border-lunar-600 text-lunar-400 hover:border-lunar-400'
            }`}>
              <input type="checkbox" className="hidden"
                checked={methods.includes(method)}
                onChange={() => toggleMethod(method)} />
              {method.toUpperCase()}
            </label>
          ))}
        </div>
      </div>

      <button onClick={runBenchmark}
        disabled={!sourceId || !refId || running || methods.length === 0}
        className="w-full btn-primary py-3">
        {running ? 'Running Benchmark...' : 'RUN BENCHMARK'}
      </button>

      {results && (
        <div className="card">
          <div className="card-header">Results</div>
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="text-lunar-400 text-left border-b border-lunar-700">
                  <th className="p-3">Method</th>
                  <th className="p-3 text-right">RMSE</th>
                  <th className="p-3 text-right">Inliers</th>
                  <th className="p-3 text-right">Inlier Ratio</th>
                  <th className="p-3 text-right">Coverage</th>
                  <th className="p-3 text-right">Runtime (s)</th>
                  <th className="p-3">Model</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(results).map(([method, data]) => (
                  <tr key={method} className="border-b border-lunar-800 hover:bg-lunar-800/50">
                    <td className="p-3 font-medium text-moonlight">{method.toUpperCase()}</td>
                    <td className="p-3 text-right font-mono">
                      {data.error ? (
                        <span className="text-accent-red">Error</span>
                      ) : data.rmse !== null ? (
                        data.rmse.toFixed(3)
                      ) : 'N/A'}
                    </td>
                    <td className="p-3 text-right font-mono">{data.inlier_count ?? 0}</td>
                    <td className="p-3 text-right font-mono">
                      {((data.inlier_ratio ?? 0) * 100).toFixed(1)}%
                    </td>
                    <td className="p-3 text-right font-mono">
                      {((data.coverage ?? 0) * 100).toFixed(1)}%
                    </td>
                    <td className="p-3 text-right font-mono">
                      {data.runtime_seconds?.toFixed(2) ?? '—'}
                    </td>
                    <td className="p-3 text-lunar-400">{data.model_type ?? '—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  )
}
