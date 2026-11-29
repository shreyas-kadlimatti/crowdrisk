import React from 'react'
import { Video } from 'lucide-react'

const MjpegStreamImage = React.memo(function MjpegStreamImage({ streamKey }) {
  return (
    <img
      key={streamKey}
      src={`/api/video-stream?run=${streamKey}`}
      alt="CrowdRisk AI Annotated Live Feed"
      className="video-stream-img"
    />
  )
})

export const VideoMonitor = React.memo(function VideoMonitor({
  streamKey,
  state,
  sourceLabel,
  frameIndex,
  totalFrames,
  inferenceResolution,
  processingFps,
  deliveryFps,
  sequenceId,
  useUmnBoundaries,
}) {
  const showStream = streamKey > 0 && state !== 'IDLE'
  const progressPct =
    totalFrames && frameIndex !== null && frameIndex !== undefined
      ? Math.min(100, Math.max(0, ((frameIndex + 1) / totalFrames) * 100))
      : null

  return (
    <div className="video-card">
      <div className="video-stage">
        {showStream ? (
          <MjpegStreamImage streamKey={streamKey} />
        ) : (
          <div className="video-placeholder">
            <Video size={36} style={{ color: '#38bdf8', marginBottom: '0.6rem' }} />
            <h3>Monitoring Feed Ready</h3>
            <p style={{ fontSize: '0.84rem', margin: 0, lineHeight: 1.45 }}>
              Choose <strong>Upload Video</strong>, <strong>Bundled UMN</strong>, or{' '}
              <strong>Live Webcam</strong> on the left and click <strong>Start Inference</strong>{' '}
              to begin MJPEG-streamed CSRNet-B density estimation, Farneback optical flow, and LSTM risk detection.
            </p>
          </div>
        )}
      </div>

      <div className="video-meta-bar">
        <span>
          {sourceLabel || 'No active source'}
          {frameIndex !== null && frameIndex !== undefined ? ` • Frame #${frameIndex}` : ''}
          {sequenceId ? ` • UMN Seq ${sequenceId}` : ''}
          {useUmnBoundaries ? ' • Boundary Guard ON' : ''}
        </span>
        <span>
          {inferenceResolution ? `Infer ${inferenceResolution[0]}×${inferenceResolution[1]} • ` : ''}
          Backend {processingFps ? processingFps.toFixed(1) : '0.0'} FPS • Stream{' '}
          {deliveryFps ? deliveryFps.toFixed(1) : '0.0'} FPS
        </span>
      </div>

      {progressPct !== null && (
        <div>
          <div className="progress-track">
            <div className="progress-fill" style={{ width: `${progressPct.toFixed(1)}%` }} />
          </div>
          <div style={{ fontSize: '0.73rem', color: '#94a3b8', marginTop: '0.3rem' }}>
            Video progress: frame {(frameIndex ?? 0) + 1} / {totalFrames} ({progressPct.toFixed(1)}%)
          </div>
        </div>
      )}
    </div>
  )
})
