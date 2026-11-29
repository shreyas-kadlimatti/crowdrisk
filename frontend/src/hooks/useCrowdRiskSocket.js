import { useEffect, useRef, useState } from 'react'

export function useCrowdRiskSocket() {
  const [metrics, setMetrics] = useState(null)
  const [history, setHistory] = useState([])
  const [connected, setConnected] = useState(false)
  const wsRef = useRef(null)

  useEffect(() => {
    let active = true
    let reconnectTimer = null

    const connect = () => {
      if (!active) return
      const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
      const wsUrl = `${proto}//${window.location.host}/ws/metrics`
      const ws = new WebSocket(wsUrl)
      wsRef.current = ws

      ws.onopen = () => {
        if (active) setConnected(true)
      }

      ws.onmessage = (event) => {
        if (!active) return
        try {
          const data = JSON.parse(event.data)
          const { history: nextHistory, ...rest } = data
          setMetrics(rest)
          if (Array.isArray(nextHistory)) {
            setHistory(nextHistory)
          }
        } catch {
          // ignore malformed packet
        }
      }

      ws.onclose = () => {
        if (!active) return
        setConnected(false)
        reconnectTimer = setTimeout(connect, 1000)
      }

      ws.onerror = () => {
        ws.close()
      }
    }

    connect()

    return () => {
      active = false
      if (reconnectTimer) clearTimeout(reconnectTimer)
      if (wsRef.current) wsRef.current.close()
    }
  }, [])

  return { metrics, history, connected }
}
