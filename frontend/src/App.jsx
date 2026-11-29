import React, { useCallback, useEffect, useState } from 'react'
import { Cpu, ShieldAlert, Wifi, WifiOff } from 'lucide-react'
import { AnalyticsPanel } from './components/AnalyticsPanel.jsx'
import { MetricCards } from './components/MetricCards.jsx'
import { SidebarControls } from './components/SidebarControls.jsx'
import { VideoMonitor } from './components/VideoMonitor.jsx'
import { useCrowdRiskSocket } from './hooks/useCrowdRiskSocket.js'

export default function App() {
  const { metrics, history, connected } = useCrowdRiskSocket()

  const [health, setHealth] = useState(null)
  const [umnSequences, setUmnSequences] = useState([])
  const [bundledUmnAvailable, setBundledUmnAvailable] = useState(false)

  const [sourceMode, setSourceMode] = useState('bundled_umn')
  const [cameraIndex, setCameraIndex] = useState(0)
  const [umnSequenceId, setUmnSequenceId] = useState(9)
  const [useUmnBoundaries, setUseUmnBoundaries] = useState(true)

  const [stagedUploadName, setStagedUploadName] = useState(null)
  const [uploadInfo, setUploadInfo] = useState(null)
  const [uploading, setUploading] = useState(false)

  const [performanceMode, setPerformanceMode] = useState('original')
  const [alertMode, setAlertMode] = useState('raw')
  const [confirmDurationSec, setConfirmDurationSec] = useState(0.75)
  const [threshold, setThreshold] = useState(0.5)
  const [targetFps, setTargetFps] = useState(null)
  const [frameStride, setFrameStride] = useState(1)
  const [maxInferenceWidth, setMaxInferenceWidth] = useState(320)
  const [csrnetInterval, setCsrnetInterval] = useState(1)

  const [streamKey, setStreamKey] = useState(0)
  const [actionError, setActionError] = useState(null)

  useEffect(() => {
    Promise.all([
      fetch('/api/health').then((r) => r.json()),
      fetch('/api/status').then((r) => r.json()),
    ])
      .then(([h, st]) => {
        setHealth(h)
        setBundledUmnAvailable(Boolean(st.bundled_umn_available))
        setUmnSequences(st.umn_sequences || [])
        if (!st.bundled_umn_available) {
          setSourceMode('upload')
        }
        if (st.staged_upload_name) {
          setStagedUploadName(st.staged_upload_name)
        }
        if (st.state === 'RUNNING') {
          setStreamKey((k) => (k === 0 ? 1 : k))
        }
      })
      .catch(() => {
        setActionError('Unable to reach FastAPI backend on /api/health.')
      })
  }, [])

  const pushSettings = useCallback(async (patch) => {
    try {
      await fetch('/api/settings', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(patch),
      })
    } catch {
      // ignore transient settings error
    }
  }, [])

  const handlePerformanceModeChange = async (mode) => {
    setPerformanceMode(mode)
    if (mode === 'original') {
      setCsrnetInterval(1)
      setFrameStride(1)
      setMaxInferenceWidth(320)
      await pushSettings({
        performance_mode: 'original',
        csrnet_interval: 1,
        frame_stride: 1,
        max_inference_width: 320,
      })
    } else {
      setCsrnetInterval(2)
      setMaxInferenceWidth(320)
      await pushSettings({
        performance_mode: 'fast_demo',
        csrnet_interval: 2,
        max_inference_width: 320,
      })
    }
  }

  const handleSourceModeChange = async (nextMode) => {
    if (nextMode === sourceMode) return
    setSourceMode(nextMode)
    setActionError(null)
    try {
      await fetch('/api/stop', { method: 'POST' })
    } catch {
      // ignore
    }
  }

  const handleFileSelected = async (file) => {
    setActionError(null)
    setUploading(true)
    const form = new FormData()
    form.append('file', file)
    try {
      const res = await fetch('/api/upload', { method: 'POST', body: form })
      const data = await res.json()
      if (!res.ok) {
        setActionError(data.detail || 'Video upload failed.')
        return
      }
      setStagedUploadName(data.filename)
      setUploadInfo(data)
    } catch (err) {
      setActionError(`Upload failed: ${err.message}`)
    } finally {
      setUploading(false)
    }
  }

  const handleStart = async () => {
    setActionError(null)
    try {
      const res = await fetch('/api/start', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          source_mode: sourceMode,
          camera_index: cameraIndex,
          umn_sequence_id: umnSequenceId,
          use_umn_boundaries: sourceMode === 'upload' ? useUmnBoundaries : undefined,
          performance_mode: performanceMode,
          alert_mode: alertMode,
          confirm_duration_sec: confirmDurationSec,
          threshold,
          target_fps: targetFps,
          frame_stride: frameStride,
          max_inference_width: maxInferenceWidth,
          csrnet_interval: csrnetInterval,
        }),
      })
      const data = await res.json()
      if (!res.ok) {
        setActionError(data.detail || 'Could not start inference.')
        return
      }
      setStreamKey((k) => k + 1)
    } catch (err) {
      setActionError(`Start request failed: ${err.message}`)
    }
  }

  const handleStop = async () => {
    setActionError(null)
    try {
      await fetch('/api/stop', { method: 'POST' })
    } catch (err) {
      setActionError(`Stop request failed: ${err.message}`)
    }
  }

  const handleReset = async () => {
    setActionError(null)
    try {
      await fetch('/api/reset', { method: 'POST' })
      setStagedUploadName(null)
      setUploadInfo(null)
      setStreamKey(0)
    } catch (err) {
      setActionError(`Reset request failed: ${err.message}`)
    }
  }

  const statusStr = metrics?.status || 'STANDBY'
  const badgeClass =
    statusStr === 'RISK'
      ? 'badge-risk'
      : statusStr === 'NORMAL'
        ? 'badge-normal'
        : statusStr === 'INITIALIZING' || statusStr === 'MONITORING'
          ? 'badge-init'
          : 'badge-standby'

  const badgeLabel =
    statusStr === 'INITIALIZING'
      ? `INITIALIZING (${metrics?.buffer_len ?? 0}/${metrics?.window_size ?? 16})`
      : statusStr

  const isRunning = metrics?.state === 'RUNNING'

  return (
    <div className="app-shell">
      <header className="top-header">
        <div className="brand-group">
          <div className="brand-icon">
            <ShieldAlert size={20} />
          </div>
          <div>
            <h1 className="brand-title">CrowdRisk AI — Intelligent Crowd Monitoring System</h1>
            <p className="brand-subtitle">
              CSRNet ({health?.csrnet_variant || 'partA'}) + Farneback Optical Flow + RiskLSTM
            </p>
          </div>
        </div>

        <div className="header-pills">
          <span className="sys-pill">
            <Cpu size={13} />
            Device: <strong>{health?.device || metrics?.device || 'Loading...'}</strong>
          </span>
          <span className="sys-pill">
            Models:{' '}
            <strong>
              {health?.models_loaded ? `${health.csrnet_variant} + LSTM Ready` : 'Loading...'}
            </strong>
          </span>
          <span className="sys-pill">
            {connected ? <Wifi size={13} color="#4ade80" /> : <WifiOff size={13} color="#f87171" />}
            <strong>{metrics?.state || 'IDLE'}</strong>
          </span>
          <span className={`status-badge ${badgeClass}`}>{badgeLabel}</span>
        </div>
      </header>

      <div className="workspace-grid">
        <SidebarControls
          sourceMode={sourceMode}
          onSourceModeChange={handleSourceModeChange}
          stagedUploadName={stagedUploadName}
          uploading={uploading}
          uploadInfo={uploadInfo}
          onFileSelected={handleFileSelected}
          cameraIndex={cameraIndex}
          onCameraIndexChange={setCameraIndex}
          umnSequences={umnSequences}
          bundledUmnAvailable={bundledUmnAvailable}
          umnSequenceId={umnSequenceId}
          onUmnSequenceChange={setUmnSequenceId}
          useUmnBoundaries={useUmnBoundaries}
          onUseUmnBoundariesChange={setUseUmnBoundaries}
          performanceMode={performanceMode}
          onPerformanceModeChange={handlePerformanceModeChange}
          alertMode={alertMode}
          onAlertModeChange={(mode) => {
            setAlertMode(mode)
            const nextThr = mode === 'confirmed' && Math.abs(threshold - 0.5) < 0.005 ? 0.67 : threshold
            if (nextThr !== threshold) setThreshold(nextThr)
            pushSettings({ alert_mode: mode, threshold: nextThr, confirm_duration_sec: confirmDurationSec })
          }}
          confirmDurationSec={confirmDurationSec}
          onConfirmDurationChange={(val) => {
            setConfirmDurationSec(val)
            pushSettings({ confirm_duration_sec: val })
          }}
          threshold={threshold}
          onThresholdChange={(val) => {
            setThreshold(val)
            pushSettings({ threshold: val })
          }}
          targetFps={targetFps}
          onTargetFpsChange={(val) => {
            setTargetFps(val)
            pushSettings({ target_fps: val ?? 0 })
          }}
          frameStride={frameStride}
          onFrameStrideChange={(val) => {
            setFrameStride(val)
            pushSettings({ frame_stride: val })
          }}
          maxInferenceWidth={maxInferenceWidth}
          onMaxInferenceWidthChange={(val) => {
            setMaxInferenceWidth(val)
            pushSettings({ max_inference_width: val ?? 0 })
          }}
          csrnetInterval={csrnetInterval}
          onCsrnetIntervalChange={(val) => {
            setCsrnetInterval(val)
            pushSettings({
              csrnet_interval: val,
              performance_mode: val > 1 ? 'fast_demo' : performanceMode,
            })
            if (val > 1) setPerformanceMode('fast_demo')
          }}
          isRunning={isRunning}
          onStart={handleStart}
          onStop={handleStop}
          onReset={handleReset}
        />

        <main className="main-content">
          {(actionError || metrics?.error_message) && (
            <div className="error-banner">{actionError || metrics.error_message}</div>
          )}
          {metrics?.state === 'COMPLETED' && (
            <div className="info-banner">
              Completed processing video: <strong>{metrics.source_label}</strong>
            </div>
          )}

          <div className="monitor-row">
            <VideoMonitor
              streamKey={streamKey}
              state={metrics?.state || 'IDLE'}
              sourceLabel={metrics?.source_label}
              frameIndex={metrics?.frame_index}
              totalFrames={metrics?.total_frames}
              inferenceResolution={metrics?.inference_resolution}
              processingFps={metrics?.processing_fps}
              deliveryFps={metrics?.delivery_fps}
              sequenceId={metrics?.sequence_id}
              useUmnBoundaries={metrics?.use_umn_boundaries}
            />
            <MetricCards metrics={metrics} />
          </div>

          <AnalyticsPanel history={history} alerts={metrics?.alerts || []} />
        </main>
      </div>

      <footer className="app-footer">
        <span>
          Research prototype for crowd activity monitoring. Model predictions are not verified emergency warnings.
        </span>
        <span>
          UMN Offline Test (Part A, thr 0.50): Acc 83.05% | Recall 100% | Prec 46.06% | ROC-AUC 0.9895 (89 FP)
        </span>
      </footer>
    </div>
  )
}
