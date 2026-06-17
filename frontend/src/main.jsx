import React from 'react'
import { createRoot } from 'react-dom/client'
import { Activity, Download, Gauge, ImagePlus, Layers3, Loader2, SlidersHorizontal, Sparkles } from 'lucide-react'
import './styles.css'

const API_BASE = import.meta.env.VITE_API_BASE || ''

function App() {
  const [file, setFile] = React.useState(null)
  const [batchFiles, setBatchFiles] = React.useState([])
  const [preview, setPreview] = React.useState(null)
  const [result, setResult] = React.useState(null)
  const [mode, setMode] = React.useState('auto')
  const [strength, setStrength] = React.useState(1)
  const [showSaliency, setShowSaliency] = React.useState(false)
  const [split, setSplit] = React.useState(50)
  const [status, setStatus] = React.useState(null)
  const [loading, setLoading] = React.useState(false)
  const [batchLoading, setBatchLoading] = React.useState(false)
  const [error, setError] = React.useState('')

  React.useEffect(() => {
    fetch(`${API_BASE}/health`)
      .then((res) => res.json())
      .then(setStatus)
      .catch(() => setStatus({ ok: false, device: 'offline', weight_loaded: false }))
  }, [])

  const onFile = (event) => {
    const selected = event.target.files?.[0]
    if (!selected) return
    setFile(selected)
    setResult(null)
    setError('')
    setPreview(URL.createObjectURL(selected))
  }

  const enhance = async () => {
    if (!file) return
    setLoading(true)
    setError('')
    const body = new FormData()
    body.append('file', file)
    body.append('mode', mode)
    body.append('strength', String(strength))
    body.append('return_saliency', 'true')
    body.append('return_metrics', 'true')
    try {
      const res = await fetch(`${API_BASE}/api/enhance`, { method: 'POST', body })
      const data = await res.json()
      if (!res.ok) throw new Error(data.detail || 'enhance failed')
      setResult(data)
      setSplit(50)
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  const batchEnhance = async () => {
    if (!batchFiles.length) return
    setBatchLoading(true)
    setError('')
    const body = new FormData()
    batchFiles.forEach((item) => body.append('files', item))
    body.append('mode', mode)
    body.append('strength', String(strength))
    try {
      const res = await fetch(`${API_BASE}/api/batch`, { method: 'POST', body })
      if (!res.ok) {
        const data = await res.json()
        throw new Error(data.detail || 'batch failed')
      }
      const blob = await res.blob()
      const url = URL.createObjectURL(blob)
      const a = document.createElement('a')
      a.href = url
      a.download = 'aquasage_batch_results.zip'
      a.click()
      URL.revokeObjectURL(url)
    } catch (err) {
      setError(err.message)
    } finally {
      setBatchLoading(false)
    }
  }

  const enhancedSrc = result?.images?.enhanced ? `data:image/png;base64,${result.images.enhanced}` : null
  const originalSrc = result?.images?.original ? `data:image/png;base64,${result.images.original}` : preview
  const saliencySrc = result?.images?.saliency ? `data:image/png;base64,${result.images.saliency}` : null
  const displaySrc = showSaliency && saliencySrc ? saliencySrc : enhancedSrc

  return (
    <main className="shell">
      <header className="topbar">
        <div>
          <p className="eyebrow">AquaSAGE UIE</p>
          <h1>水下图像显著性增强系统</h1>
        </div>
        <div className="status-strip">
          <span className={status?.ok ? 'dot live' : 'dot'} />
          <span>{status?.device || 'checking'}</span>
          <span>{status?.weight_loaded ? 'model ready' : 'classical fallback'}</span>
        </div>
      </header>

      <section className="workspace">
        <aside className="controls">
          <label className="upload-box">
            <ImagePlus size={24} />
            <span>{file ? file.name : '选择图像'}</span>
            <input type="file" accept="image/*" onChange={onFile} />
          </label>

          <div className="control-block">
            <div className="block-title">
              <SlidersHorizontal size={18} />
              <span>增强参数</span>
            </div>
            <div className="segmented">
              {['auto', 'model', 'classical'].map((item) => (
                <button key={item} className={mode === item ? 'active' : ''} onClick={() => setMode(item)}>
                  {item}
                </button>
              ))}
            </div>
            <label className="range-row">
              <span>强度</span>
              <input min="0" max="2" step="0.05" value={strength} type="range" onChange={(e) => setStrength(Number(e.target.value))} />
              <b>{strength.toFixed(2)}</b>
            </label>
            <button className="primary" onClick={enhance} disabled={!file || loading}>
              {loading ? <Loader2 className="spin" size={18} /> : <Sparkles size={18} />}
              <span>开始增强</span>
            </button>
          </div>

          <div className="control-block">
            <div className="block-title">
              <Layers3 size={18} />
              <span>批处理</span>
            </div>
            <label className="mini-upload">
              <span>{batchFiles.length ? `${batchFiles.length} 张图像` : '选择多张图像'}</span>
              <input type="file" accept="image/*" multiple onChange={(e) => setBatchFiles(Array.from(e.target.files || []))} />
            </label>
            <button className="secondary" disabled={!batchFiles.length || batchLoading} onClick={batchEnhance}>
              {batchLoading ? <Loader2 className="spin" size={18} /> : <Download size={18} />}
              <span>下载 ZIP</span>
            </button>
          </div>

          <div className="control-block">
            <div className="block-title">
              <Activity size={18} />
              <span>输出视图</span>
            </div>
            <label className="toggle">
              <input type="checkbox" checked={showSaliency} onChange={(e) => setShowSaliency(e.target.checked)} disabled={!saliencySrc} />
              <span>Saliency</span>
            </label>
          </div>
        </aside>

        <section className="stage">
          <div className="viewer">
            {originalSrc && displaySrc ? (
              <div className="compare" style={{ '--split': `${split}%` }}>
                <img src={displaySrc} className={showSaliency ? 'saliency-img' : ''} />
                <div className="before">
                  <img src={originalSrc} />
                </div>
                <input aria-label="comparison" type="range" min="0" max="100" value={split} onChange={(e) => setSplit(Number(e.target.value))} />
              </div>
            ) : originalSrc ? (
              <img className="single-preview" src={originalSrc} />
            ) : (
              <div className="empty-state">
                <ImagePlus size={42} />
                <span>AquaSAGE</span>
              </div>
            )}
          </div>

          <div className="result-row">
            <div className="metrics">
              <div className="metric-heading">
                <Gauge size={18} />
                <span>指标</span>
              </div>
              {result?.metrics ? (
                Object.entries(result.metrics).map(([key, value]) => (
                  <div className="metric" key={key}>
                    <span>{key}</span>
                    <b>{value}</b>
                  </div>
                ))
              ) : (
                <div className="metric muted">
                  <span>mode</span>
                  <b>{status?.weight_loaded ? 'model' : 'fallback'}</b>
                </div>
              )}
            </div>
            <div className="downloads">
              <a className={!enhancedSrc ? 'disabled' : ''} href={enhancedSrc || '#'} download="aquasage_enhanced.png">
                <Download size={18} />
                <span>增强图</span>
              </a>
              <a className={!saliencySrc ? 'disabled' : ''} href={saliencySrc || '#'} download="aquasage_saliency.png">
                <Download size={18} />
                <span>显著图</span>
              </a>
            </div>
          </div>
          {error && <p className="error">{error}</p>}
        </section>
      </section>
    </main>
  )
}

export default App
