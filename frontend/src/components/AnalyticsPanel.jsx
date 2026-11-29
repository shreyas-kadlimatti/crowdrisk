import React from 'react'
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'

function TrendChart({ title, data, dataKey, stroke, domain }) {
  return (
    <div className="chart-card">
      <div className="card-title">{title}</div>
      {data.length > 0 ? (
        <div style={{ width: '100%', height: 185 }}>
          <ResponsiveContainer>
            <LineChart data={data} margin={{ top: 5, right: 10, left: -18, bottom: 0 }}>
              <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
              <XAxis dataKey="frame" stroke="#64748b" tick={{ fontSize: 11 }} />
              <YAxis stroke="#64748b" tick={{ fontSize: 11 }} domain={domain || ['auto', 'auto']} />
              <Tooltip
                contentStyle={{
                  backgroundColor: '#0f172a',
                  borderColor: '#334155',
                  fontSize: '0.76rem',
                }}
              />
              <Line
                type="monotone"
                dataKey={dataKey}
                stroke={stroke}
                strokeWidth={2}
                dot={false}
                isAnimationActive={false}
              />
            </LineChart>
          </ResponsiveContainer>
        </div>
      ) : (
        <div style={{ height: 185, display: 'flex', alignItems: 'center', justifyContent: 'center', color: '#64748b', fontSize: '0.82rem' }}>
          Waiting for frames...
        </div>
      )}
    </div>
  )
}

export const AnalyticsPanel = React.memo(function AnalyticsPanel({ history, alerts }) {
  const riskData = history.filter((pt) => pt.risk_score !== null && pt.risk_score !== undefined)

  return (
    <>
      <div className="charts-grid">
        <TrendChart
          title="Estimated Crowd Count vs Frame"
          data={history}
          dataKey="crowd_count"
          stroke="#38bdf8"
        />
        <TrendChart
          title="Model Risk Score (%) vs Frame"
          data={riskData}
          dataKey="risk_score"
          stroke="#f87171"
          domain={[0, 100]}
        />
        <TrendChart
          title="Mean Motion Magnitude vs Frame"
          data={history}
          dataKey="motion_magnitude"
          stroke="#34d399"
        />
      </div>

      <div className="alerts-card">
        <div className="card-title">
          <span>Risk Alert History (Transition-Triggered)</span>
          <span style={{ fontSize: '0.74rem', color: '#94a3b8' }}>{alerts?.length || 0} events</span>
        </div>
        {alerts && alerts.length > 0 ? (
          <div className="alerts-table-wrap">
            <table className="alerts-table">
              <thead>
                <tr>
                  <th>Alert Time</th>
                  <th>Frame</th>
                  <th>Video Time</th>
                  <th>Risk Score</th>
                  <th>Crowd Count</th>
                  <th>Motion Mag</th>
                </tr>
              </thead>
              <tbody>
                {alerts.map((a, idx) => (
                  <tr key={`${a.frame}-${idx}`}>
                    <td>{a.alert_time}</td>
                    <td>#{a.frame}</td>
                    <td>{a.video_time_s}</td>
                    <td style={{ color: '#f87171', fontWeight: 600 }}>{a.risk_score_pct}%</td>
                    <td>{a.crowd_count}</td>
                    <td>{a.motion_magnitude}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <div style={{ color: '#64748b', fontSize: '0.82rem' }}>
            No RISK episode transitions recorded in this session.
          </div>
        )}
      </div>
    </>
  )
})
