import React, { useRef } from 'react'
import {
  Camera,
  Film,
  FolderOpen,
  Play,
  RotateCcw,
  Sliders,
  Square,
  Upload,
} from 'lucide-react'

export function SidebarControls({
  sourceMode,
  onSourceModeChange,
  stagedUploadName,
  uploading,
  uploadInfo,
  onFileSelected,
  cameraIndex,
  onCameraIndexChange,
  umnSequences,
  bundledUmnAvailable,
  umnSequenceId,
  onUmnSequenceChange,
  useUmnBoundaries,
  onUseUmnBoundariesChange,
  performanceMode,
  onPerformanceModeChange,
  alertMode,
  onAlertModeChange,
  confirmDurationSec,
  onConfirmDurationChange,
  threshold,
  onThresholdChange,
  targetFps,
  onTargetFpsChange,
  frameStride,
  onFrameStrideChange,
  maxInferenceWidth,
  onMaxInferenceWidthChange,
  csrnetInterval,
  onCsrnetIntervalChange,
  isRunning,
  onStart,
  onStop,
  onReset,
}) {
  const fileInputRef = useRef(null)

  const handleDrop = (e) => {
    e.preventDefault()
    const f = e.dataTransfer?.files?.[0]
    if (f) onFileSelected(f)
  }

  return (
    <aside className="sidebar-panel">
      <div>
        <div className="section-label">Input Source</div>
        <div className="segmented">
          <button
            type="button"
            className={`seg-btn ${sourceMode === 'upload' ? 'active' : ''}`}
            onClick={() => onSourceModeChange('upload')}
          >
            <Film size={14} /> Upload
          </button>
          <button
            type="button"
            className={`seg-btn ${sourceMode === 'bundled_umn' ? 'active' : ''}`}
            onClick={() => onSourceModeChange('bundled_umn')}
            disabled={!bundledUmnAvailable}
            title={bundledUmnAvailable ? 'Use datasets/UMN/Crowd-Activity-All.avi' : 'UMN video missing'}
          >
            <FolderOpen size={14} /> UMN
          </button>
          <button
            type="button"
            className={`seg-btn ${sourceMode === 'webcam' ? 'active' : ''}`}
            onClick={() => onSourceModeChange('webcam')}
          >
            <Camera size={14} /> Webcam
          </button>
        </div>
      </div>

      {sourceMode === 'upload' && (
        <div>
          <div
            className="upload-dropzone"
            onClick={() => fileInputRef.current?.click()}
            onDragOver={(e) => e.preventDefault()}
            onDrop={handleDrop}
          >
            <Upload size={18} style={{ color: '#38bdf8', marginBottom: '0.25rem' }} />
            <div className="upload-title">
              {uploading ? 'Uploading & validating...' : stagedUploadName || 'Drop or click to upload video'}
            </div>
            <div className="upload-sub">
              {uploadInfo
                ? `${uploadInfo.resolution ? `${uploadInfo.resolution[0]}×${uploadInfo.resolution[1]} • ` : ''}${uploadInfo.total_frames ?? '?'} frames`
                : 'Supports MP4, AVI, MOV'}
            </div>
            <input
              ref={fileInputRef}
              type="file"
              accept=".mp4,.avi,.mov,video/*"
              style={{ display: 'none' }}
              onChange={(e) => {
                const f = e.target.files?.[0]
                if (f) onFileSelected(f)
                e.target.value = ''
              }}
            />
          </div>

          <label style={{ display: 'flex', alignItems: 'center', gap: '0.45rem', marginTop: '0.55rem', fontSize: '0.78rem', color: '#94a3b8' }}>
            <input
              type="checkbox"
              checked={useUmnBoundaries}
              onChange={(e) => onUseUmnBoundariesChange(e.target.checked)}
            />
            Auto-detect UMN sequence boundaries
          </label>
        </div>
      )}

      {sourceMode === 'bundled_umn' && (
        <div>
          <div className="section-label">UMN Sequence</div>
          <select
            className="control-select"
            value={umnSequenceId}
            onChange={(e) => onUmnSequenceChange(Number(e.target.value))}
          >
            {umnSequences.map((s) => (
              <option key={s.sequence_id} value={s.sequence_id}>
                Seq {String(s.sequence_id).padStart(2, '0')} — {s.scene} (frames {s.start_frame}–{s.end_frame})
              </option>
            ))}
          </select>
        </div>
      )}

      {sourceMode === 'webcam' && (
        <div>
          <div className="section-label">Camera Index</div>
          <input
            type="number"
            min={0}
            max={10}
            step={1}
            className="control-input"
            value={cameraIndex}
            onChange={(e) => onCameraIndexChange(Math.max(0, Number(e.target.value) || 0))}
          />
          <div style={{ fontSize: '0.72rem', color: '#64748b', marginTop: '0.25rem' }}>
            Default laptop webcam is index 0.
          </div>
        </div>
      )}

      <div className="action-row">
        <button
          type="button"
          className="btn btn-primary"
          onClick={onStart}
          disabled={uploading || (sourceMode === 'upload' && !stagedUploadName)}
        >
          <Play size={14} /> {isRunning ? 'Restart' : 'Start Inference'}
        </button>
        <button
          type="button"
          className="btn btn-danger"
          onClick={onStop}
          disabled={!isRunning}
        >
          <Square size={14} /> Stop
        </button>
      </div>

      <button type="button" className="btn btn-secondary" onClick={onReset}>
        <RotateCcw size={14} /> Reset Session
      </button>

      <div>
        <div className="section-label">Alert Policy</div>
        <div className="segmented-2">
          <button
            type="button"
            className={`seg-btn ${alertMode === 'raw' ? 'active' : ''}`}
            onClick={() => onAlertModeChange('raw')}
          >
            Original Raw
          </button>
          <button
            type="button"
            className={`seg-btn ${alertMode === 'confirmed' ? 'active-amber' : ''}`}
            onClick={() => onAlertModeChange('confirmed')}
          >
            Confirmed Alert
          </button>
        </div>
        {alertMode === 'confirmed' ? (
          <div className="slider-row">
            <div className="slider-head">
              <span>Confirmation Duration</span>
              <span>{confirmDurationSec.toFixed(2)}s</span>
            </div>
            <input
              type="range"
              min={0.25}
              max={2.0}
              step={0.25}
              value={confirmDurationSec}
              onChange={(e) => onConfirmDurationChange(Number(e.target.value))}
            />
            <div style={{ fontSize: '0.71rem', color: '#94a3b8' }}>
              Experimental: requires sustained score ≥ {threshold.toFixed(2)} for {confirmDurationSec.toFixed(2)}s (exit ≤ 0.45). Raw model status remains visible.
            </div>
          </div>
        ) : (
          <div style={{ fontSize: '0.72rem', color: '#64748b', marginTop: '0.35rem' }}>
            Triggers immediately when raw LSTM score ≥ threshold.
          </div>
        )}
      </div>

      <div>
        <div className="section-label">Operating Mode</div>
        <div className="segmented-2">
          <button
            type="button"
            className={`seg-btn ${performanceMode === 'original' ? 'active' : ''}`}
            onClick={() => onPerformanceModeChange('original')}
          >
            Original UMN
          </button>
          <button
            type="button"
            className={`seg-btn ${performanceMode === 'fast_demo' ? 'active-amber' : ''}`}
            onClick={() => onPerformanceModeChange('fast_demo')}
          >
            Fast Demo
          </button>
        </div>
        {performanceMode === 'fast_demo' ? (
          <div className="warn-callout" style={{ marginTop: '0.5rem' }}>
            <strong>Fast Demo Mode:</strong> Reuses recent CSRNet count on intermediate frames (interval {csrnetInterval}). Alters original feature sampling; not identical to evaluated UMN accuracy.
          </div>
        ) : (
          <div style={{ fontSize: '0.72rem', color: '#64748b', marginTop: '0.4rem' }}>
            Original UMN Pipeline: CSRNet every frame, 320px width, step 1, window 16, stride 4.
          </div>
        )}
      </div>

      <div>
        <div className="section-label" style={{ display: 'flex', alignItems: 'center', gap: '0.35rem' }}>
          <Sliders size={12} /> Advanced Settings
        </div>

        <div className="slider-row">
          <div className="slider-head">
            <span>RISK Threshold</span>
            <span>{threshold.toFixed(2)}</span>
          </div>
          <input
            type="range"
            min={0.1}
            max={0.95}
            step={0.01}
            value={threshold}
            onChange={(e) => onThresholdChange(Number(e.target.value))}
          />
          <div className="segmented-2" style={{ marginTop: '0.2rem' }}>
            <button
              type="button"
              className={`preset-btn ${Math.abs(threshold - 0.5) < 0.005 ? 'active' : ''}`}
              onClick={() => onThresholdChange(0.5)}
            >
              Default (0.50)
            </button>
            <button
              type="button"
              className={`preset-btn ${Math.abs(threshold - 0.67) < 0.005 ? 'active' : ''}`}
              onClick={() => onThresholdChange(0.67)}
            >
              Val Best-F1 (0.67)
            </button>
          </div>
        </div>

        <div className="slider-row">
          <div className="slider-head">
            <span>Inference Resolution</span>
            <span>{maxInferenceWidth ? `${maxInferenceWidth}px` : 'Original'}</span>
          </div>
          <select
            className="control-select"
            value={maxInferenceWidth ?? 0}
            onChange={(e) => {
              const v = Number(e.target.value)
              onMaxInferenceWidthChange(v === 0 ? null : v)
            }}
          >
            <option value={320}>320px width (UMN Native / Fastest)</option>
            <option value={480}>480px width (Balanced)</option>
            <option value={0}>Original Full Resolution</option>
          </select>
        </div>

        <div className="slider-row">
          <div className="slider-head">
            <span>CSRNet Interval</span>
            <span>Every {csrnetInterval}f</span>
          </div>
          <input
            type="range"
            min={1}
            max={4}
            step={1}
            value={csrnetInterval}
            onChange={(e) => onCsrnetIntervalChange(Number(e.target.value))}
          />
        </div>

        <div className="slider-row">
          <div className="slider-head">
            <span>Target Processing FPS</span>
            <span>{targetFps ? `${targetFps} FPS` : 'Uncapped'}</span>
          </div>
          <input
            type="range"
            min={0}
            max={30}
            step={1}
            value={targetFps ?? 0}
            onChange={(e) => {
              const v = Number(e.target.value)
              onTargetFpsChange(v === 0 ? null : v)
            }}
          />
        </div>

        <div className="slider-row">
          <div className="slider-head">
            <span>Uploaded Video Frame Step</span>
            <span>{frameStride}x</span>
          </div>
          <input
            type="range"
            min={1}
            max={10}
            step={1}
            value={frameStride}
            onChange={(e) => onFrameStrideChange(Number(e.target.value))}
          />
        </div>
      </div>
    </aside>
  )
}
