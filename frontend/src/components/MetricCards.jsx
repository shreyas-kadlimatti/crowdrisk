import React from 'react'

export const MetricCards = React.memo(function MetricCards({ metrics }) {
  const status = metrics?.status || 'STANDBY'
  const rawStatus = metrics?.raw_status || status
  const confirmedStatus = metrics?.confirmed_status || status
  const alertMode = metrics?.alert_mode || 'raw'
  const isRisk = status === 'RISK'
  const isNormal = status === 'NORMAL'
  const isInit = status === 'INITIALIZING'
  const isMonitoring = status === 'MONITORING'

  const statusColor = isRisk
    ? '#f87171'
    : isNormal
      ? '#4ade80'
      : isInit || isMonitoring
        ? '#fbbf24'
        : '#94a3b8'

  const riskScoreText =
    metrics?.risk_score !== null && metrics?.risk_score !== undefined
      ? `${(metrics.risk_score * 100).toFixed(1)}%`
      : isInit
        ? `Init (${metrics?.buffer_len ?? 0}/${metrics?.window_size ?? 16})`
        : '--'

  const tsText =
    metrics?.video_timestamp_sec !== null && metrics?.video_timestamp_sec !== undefined
      ? `${metrics.video_timestamp_sec.toFixed(1)}s`
      : '--'

  return (
    <div className="metrics-stack">
      <div className="metric-card">
        <div className="metric-label">Estimated Crowd Count</div>
        <div className="metric-value">
          {metrics?.crowd_count !== null && metrics?.crowd_count !== undefined
            ? metrics.crowd_count.toFixed(1)
            : '--'}
        </div>
        <div className="metric-sub">CSRNet ({metrics?.csrnet_variant || 'partA'}) density sum</div>
      </div>

      <div className="metric-card">
        <div className="metric-label">Classification</div>
        <div className="metric-value" style={{ color: statusColor }}>
          {alertMode === 'confirmed' ? `${confirmedStatus} (Raw: ${rawStatus})` : rawStatus}
        </div>
        <div className="metric-sub">
          {alertMode === 'confirmed'
            ? `Confirmed Alert Mode • Threshold ≥ ${(metrics?.threshold ?? 0.5).toFixed(2)}`
            : `Original Raw Mode • Threshold ≥ ${(metrics?.threshold ?? 0.5).toFixed(2)}`}
        </div>
      </div>

      <div className="metric-card">
        <div className="metric-label">Model Risk Score (Raw)</div>
        <div className="metric-value" style={{ color: statusColor }}>
          {riskScoreText}
        </div>
        <div className="metric-sub">LSTM softmax score (16-frame window)</div>
      </div>

      <div className="metric-card">
        <div className="metric-label">Mean Motion Magnitude</div>
        <div className="metric-value">
          {metrics?.mean_magnitude !== null && metrics?.mean_magnitude !== undefined
            ? metrics.mean_magnitude.toFixed(3)
            : '--'}
        </div>
        <div className="metric-sub">
          {metrics?.spatial_coverage !== null && metrics?.spatial_coverage !== undefined
            ? `Grid cov ${(metrics.spatial_coverage * 100).toFixed(0)}% • Dir coh ${metrics.direction_consistency?.toFixed(2) ?? '0.00'} • Spike ${metrics.relative_motion_spike?.toFixed(1) ?? '1.0'}x`
            : 'Farneback dense optical flow'}
        </div>
      </div>

      <div className="metric-card">
        <div className="metric-label">Processing / Stream FPS</div>
        <div className="metric-value">
          {metrics?.processing_fps ? `${metrics.processing_fps.toFixed(1)} fps` : '--'}
        </div>
        <div className="metric-sub">
          MJPEG delivery: {metrics?.delivery_fps ? `${metrics.delivery_fps.toFixed(1)} fps` : '0.0 fps'}
        </div>
      </div>

      <div className="metric-card">
        <div className="metric-label">Elapsed / Frame / Video TS</div>
        <div className="metric-value" style={{ fontSize: '1.08rem' }}>
          {metrics?.elapsed_sec ? `${metrics.elapsed_sec.toFixed(1)}s` : '--'} |{' '}
          {metrics?.frame_index !== null && metrics?.frame_index !== undefined
            ? `#${metrics.frame_index}`
            : '--'}{' '}
          | {tsText}
        </div>
      </div>
    </div>
  )
})
