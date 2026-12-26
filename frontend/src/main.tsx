import React, { useEffect, useState } from 'react';
import { createRoot } from 'react-dom/client';
import type { Candle, Forecast, Metric, Snapshot } from './types';
import './style.css';

const finite = (n: unknown): n is number => typeof n === 'number' && Number.isFinite(n);
const number = (n: unknown, d = 2) =>
  finite(n) ? n.toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d }) : '—';
const percent = (n: unknown, d = 1) => (finite(n) ? `${number(n * 100, d)}%` : '—');
const timestamp = (s?: string | null, full = false) => {
  if (!s) return '—';
  const d = new Date(s);
  return Number.isNaN(d.getTime())
    ? s
    : d.toLocaleString('en-GB', {
        timeZone: 'UTC',
        ...(full ? { day: '2-digit', month: 'short' } : {}),
        hour: '2-digit',
        minute: '2-digit',
        second: '2-digit',
        hour12: false,
      });
};
const displayStatus = (s?: string) => (s || 'CONNECTING').replaceAll('_', ' ');
function Icon({ name, size = 18 }: { name: string; size?: number }) {
  const paths: Record<string, React.ReactNode> = {
    chart: (
      <>
        <path d="M3 19h18M6 15V9m0-3v1m5 10V5m5 9V8m5 9V3" />
        <path d="M4 9h4v6H4zm5-4h4v8H9zm5 3h4v3h-4z" />
      </>
    ),
    pulse: <path d="M2 12h5l3-8 4 16 3-8h5" />,
    clock: (
      <>
        <circle cx="12" cy="12" r="9" />
        <path d="M12 6v6l4 2" />
      </>
    ),
    shield: (
      <>
        <path d="m12 3 8 3v5c0 5-8 10-8 10S4 16 4 11V6z" />
        <path d="m8 12 3 3 5-6" />
      </>
    ),
    play: <path d="m8 5 11 7-11 7z" />,
    pause: (
      <>
        <path d="M8 5v14M16 5v14" />
      </>
    ),
    reset: (
      <>
        <path d="M3 11a9 9 0 1 1 2 7M3 4v7h7" />
      </>
    ),
    arrow: <path d="m7 15 5-6 5 6M12 9v11" />,
    step: (
      <>
        <path d="m5 6 10 6-10 6zM19 6v12" />
      </>
    ),
    chevron: <path d="m9 5 7 7-7 7" />,
    external: (
      <>
        <path d="M13 4h7v7m0-7L10 14" />
        <path d="M9 4H4v16h16v-5" />
      </>
    ),
    database: (
      <>
        <ellipse cx="12" cy="5" rx="8" ry="3" />
        <path d="M4 5v14c0 4 16 4 16 0V5M4 12c0 4 16 4 16 0" />
      </>
    ),
    info: (
      <>
        <circle cx="12" cy="12" r="9" />
        <path d="M12 11v6m0-10v1" />
      </>
    ),
  };
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.5"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      {paths[name] || paths.info}
    </svg>
  );
}

function Candles({
  candles,
  opening,
  openingTime,
  replay,
}: {
  candles: Candle[];
  opening?: number;
  openingTime?: string;
  replay: boolean;
}) {
  const [hover, setHover] = useState<number | null>(null);
  const shown = candles.slice(-64);
  const W = 1000,
    H = 314,
    left = 12,
    right = 86,
    top = 26,
    bottom = 30;
  const values = shown.flatMap((c) => [c.high, c.low]).filter(finite);
  if (finite(opening)) values.push(opening);
  if (!values.length)
    return (
      <div className="chart-empty">
        <Icon name="chart" size={36} />
        <strong>Waiting for market history</strong>
        <span>Separate bid and ask bars are required to construct midpoint candles.</span>
      </div>
    );
  const low = Math.min(...values),
    high = Math.max(...values);
  const pad = Math.max((high - low) * 0.13, high * 0.0001);
  const min = low - pad,
    max = high + pad;
  const y = (v: number) => top + ((max - v) / (max - min)) * (H - top - bottom);
  const step = (W - left - right) / shown.length;
  const x = (i: number) => left + (i + 0.5) * step;
  const active = hover !== null ? shown[hover] : shown.at(-1);
  return (
    <div className="candle-wrap">
      <div className="ohlc">
        <span>{hover !== null ? timestamp(active?.time) : 'MIDPOINT OHLC'}</span>
        {(['open', 'high', 'low', 'close'] as const).map((k) => (
          <span key={k}>
            <i>{k[0].toUpperCase()}</i> {number(active?.[k])}
          </span>
        ))}
      </div>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        role="img"
        aria-label="Fifteen minute midpoint candlestick chart"
        onMouseLeave={() => setHover(null)}
        onMouseMove={(e) => {
          const r = e.currentTarget.getBoundingClientRect();
          const n = Math.floor((((e.clientX - r.left) / r.width) * W - left) / step);
          setHover(n >= 0 && n < shown.length ? n : null);
        }}
      >
        {Array.from({ length: 5 }, (_, i) => {
          const p = min + ((max - min) * i) / 4;
          return (
            <g key={i}>
              <line x1={left} x2={W - right + 4} y1={y(p)} y2={y(p)} className="chart-grid" />
              <text x={W - right + 17} y={y(p) + 4} className="axis">
                {number(p)}
              </text>
            </g>
          );
        })}
        {shown.map((c, i) => {
          const up = c.close >= c.open;
          return (
            <g key={c.time} className={up ? 'candle-up' : 'candle-down'} opacity={c.complete ? 0.92 : 1}>
              <line x1={x(i)} x2={x(i)} y1={y(c.high)} y2={y(c.low)} stroke="currentColor" />
              <rect
                x={x(i) - Math.max(1.5, step * 0.28)}
                y={Math.min(y(c.open), y(c.close))}
                width={Math.max(3, step * 0.56)}
                height={Math.max(1.2, Math.abs(y(c.open) - y(c.close)))}
                fill="currentColor"
              />
              {!c.complete && <circle cx={x(i)} cy={y(c.close)} r="3" fill="var(--gold)" />}
            </g>
          );
        })}
        {finite(opening) && (
          <g>
            <line x1={left} x2={W - right} y1={y(opening)} y2={y(opening)} className="opening-line" />
            <rect x={left + 4} y={y(opening) - 20} width="160" height="17" rx="3" fill="#212126" />
            <text x={left + 12} y={y(opening) - 8} className="open-label">
              CURRENT OPEN {number(opening)}
            </text>
          </g>
        )}
        {shown
          .filter((_, i) => i % Math.max(1, Math.floor(shown.length / 6)) === 0)
          .map((c) => {
            const i = shown.indexOf(c);
            return (
              <text key={c.time} x={x(i)} y={H - 7} textAnchor="middle" className="axis">
                {timestamp(c.time).slice(0, 5)}
              </text>
            );
          })}
        {hover !== null && (
          <g>
            <line x1={x(hover)} x2={x(hover)} y1={top} y2={H - bottom} className="crosshair" />
            <circle cx={x(hover)} cy={y(shown[hover].close)} r="4" fill="var(--text)" />
          </g>
        )}
      </svg>
      <div className="chart-caption">
        <span>
          <i className="tiny-dot gold" />{' '}
          {replay ? 'Replay forming range: minute endpoints' : 'Midpoint of separate bid / ask OHLC'}
        </span>
        <span>{openingTime ? `Active candle ${timestamp(openingTime)} UTC` : 'UTC time'}</span>
      </div>
    </div>
  );
}

function Probability({
  label,
  p,
  secondary = false,
}: {
  label: string;
  p?: number | null;
  secondary?: boolean;
}) {
  return (
    <div className={`probability ${secondary ? 'secondary' : ''}`}>
      <div className="prob-head">
        <span>{label}</span>
        <span className="model-tag">CALIBRATED</span>
      </div>
      <div className="prob-main">
        <div>
          <span className="prob-label positive">↑ UP</span>
          <strong className={secondary ? '' : 'positive'}>{percent(p)}</strong>
        </div>
        <div className="prob-divider" />
        <div>
          <span className="prob-label negative">↓ DOWN</span>
          <strong>{finite(p) ? percent(1 - p) : '—'}</strong>
        </div>
      </div>
      <div className="prob-bar">
        <span style={{ width: `${finite(p) ? p * 100 : 50}%`, opacity: finite(p) ? 1 : 0.15 }} />
        <i style={{ opacity: finite(p) ? 1 : 0.15 }} />
      </div>
      <div className="prob-foot">
        <span>0%</span>
        <span>
          {finite(p)
            ? `${p >= 0.5 ? 'Up' : 'Down'} classification · threshold 50%`
            : 'Forecast unavailable'}
        </span>
        <span>100%</span>
      </div>
    </div>
  );
}

function Calibration({ metric }: { metric?: Metric }) {
  const bins =
    metric?.calibration?.filter(
      (b) => finite(b.mean_probability) && finite(b.observed_frequency) && b.count > 0,
    ) || [];
  const x = (p: number) => 43 + p * 295,
    y = (p: number) => 210 - p * 178;
  return (
    <svg
      viewBox="0 0 376 246"
      className="calibration-svg"
      role="img"
      aria-label="Calibration chart comparing forecast probability and observed up frequency"
    >
      {[0, 0.25, 0.5, 0.75, 1].map((p) => (
        <g key={p}>
          <line x1="43" x2="338" y1={y(p)} y2={y(p)} className="chart-grid" />
          <text x="31" y={y(p) + 4} textAnchor="end" className="axis">
            {Math.round(p * 100)}
          </text>
          <text x={x(p)} y="231" textAnchor="middle" className="axis">
            {Math.round(p * 100)}%
          </text>
        </g>
      ))}
      <line x1={x(0)} y1={y(0)} x2={x(1)} y2={y(1)} className="ideal-line" />
      {bins.length > 1 && (
        <polyline
          points={bins.map((b) => `${x(b.mean_probability)},${y(b.observed_frequency)}`).join(' ')}
          fill="none"
          stroke="var(--gold)"
          strokeWidth="2"
        />
      )}
      {bins.map((b, i) => (
        <circle
          key={i}
          cx={x(b.mean_probability)}
          cy={y(b.observed_frequency)}
          r={Math.min(6, 3 + Math.sqrt(b.count) / 9)}
          fill="var(--gold)"
          stroke="var(--panel)"
          strokeWidth="2"
        >
          <title>
            {b.count} forecasts · predicted {percent(b.mean_probability)} · observed{' '}
            {percent(b.observed_frequency)}
          </title>
        </circle>
      ))}
      {!bins.length && (
        <text x="193" y="126" textAnchor="middle" className="empty-svg">
          Awaiting resolved forecasts
        </text>
      )}
      <text x="192" y="245" textAnchor="middle" className="axis-title">
        Predicted Up probability
      </text>
      <text x="12" y="121" textAnchor="middle" transform="rotate(-90 12 121)" className="axis-title">
        Observed Up frequency %
      </text>
    </svg>
  );
}

function HistoryTable({ history }: { history: Forecast[] }) {
  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            <th>CANDLE / UTC</th>
            <th>CHECKPOINT</th>
            <th>FORECAST</th>
            <th>UP PROB.</th>
            <th>ACTUAL</th>
            <th>RESULT</th>
            <th>AS OF / UTC</th>
          </tr>
        </thead>
        <tbody>
          {history.slice(0, 60).map((f, i) => (
            <tr key={`${f.candle_time}-${f.checkpoint}-${i}`}>
              <td>{timestamp(f.candle_time, true)}</td>
              <td>
                <span className={`checkpoint-pill ${[5, 10].includes(f.checkpoint) ? 'primary' : ''}`}>
                  {f.checkpoint} MIN
                </span>
              </td>
              <td className={f.direction === 'Up' ? 'positive' : 'negative'}>
                {f.direction === 'Up' ? '↑' : '↓'} {f.direction}
              </td>
              <td>{percent(f.p_up)}</td>
              <td>
                {f.actual ? (
                  <span className={f.actual === 'Up' ? 'positive' : 'negative'}>
                    {f.actual === 'Up' ? '↑' : '↓'} {f.actual}
                  </span>
                ) : (
                  <span className="muted">Pending close</span>
                )}
              </td>
              <td>
                {f.correct === null || f.correct === undefined ? (
                  <span className="muted">—</span>
                ) : (
                  <span className={`result ${f.correct ? 'correct' : 'incorrect'}`}>
                    {f.correct ? '✓ Correct' : '× Incorrect'}
                  </span>
                )}
              </td>
              <td className="muted">{timestamp(f.source_time)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {!history.length && (
        <div className="table-empty">
          Forecasts appear here after a completed checkpoint. Outcomes are recorded after the candle
          closes.
        </div>
      )}
    </div>
  );
}

function App() {
  const [state, setState] = useState<Snapshot | null>(null),
    [connected, setConnected] = useState(false),
    [error, setError] = useState(''),
    [busy, setBusy] = useState(false),
    [metricError, setMetricError] = useState('');
  const [checkpoint, setCheckpoint] = useState('5'),
    [start, setStart] = useState(''),
    [end, setEnd] = useState(''),
    [metrics, setMetrics] = useState<Metric[]>([]),
    [history, setHistory] = useState<Forecast[]>([]),
    [researchOpen, setResearchOpen] = useState(false);
  useEffect(() => {
    let stopped = false;
    let ws: WebSocket | undefined;
    let retry: ReturnType<typeof setTimeout>;
    const get = () =>
      fetch('/api/state')
        .then((r) => {
          if (!r.ok) throw new Error(`Backend returned ${r.status}`);
          return r.json();
        })
        .then((s: Snapshot) => {
          if (!stopped) {
            setState(s);
            setError('');
          }
        })
        .catch(() => {
          if (!stopped)
            setError('The local backend is unavailable. Start the Python service on port 8000.');
        });
    const connect = () => {
      ws = new WebSocket(`${location.protocol === 'https:' ? 'wss:' : 'ws:'}//${location.host}/ws`);
      ws.onopen = () => {
        setConnected(true);
        setError('');
      };
      ws.onmessage = (e) => {
        try {
          const data = JSON.parse(e.data);
          if (data.mode) setState(data);
        } catch {
          setError('Received an invalid backend update.');
        }
      };
      ws.onclose = () => {
        if (!stopped) {
          setConnected(false);
          retry = setTimeout(connect, 2500);
        }
      };
      ws.onerror = () => ws?.close();
    };
    void get();
    connect();
    const poll = setInterval(get, 10000);
    return () => {
      stopped = true;
      clearTimeout(retry);
      clearInterval(poll);
      ws?.close();
    };
  }, []);
  useEffect(() => {
    let cancelled = false;
    setMetrics([]);
    setHistory([]);
    setMetricError('');
    const query = new URLSearchParams({ checkpoint, mode: state?.mode || 'replay' });
    if (start) query.set('start', start);
    if (end) query.set('end', end);
    const update = () =>
      Promise.all([
        fetch(`/api/metrics?${query}`).then((r) => {
          if (!r.ok) throw new Error();
          return r.json();
        }),
        fetch(`/api/history?${query}`).then((r) => {
          if (!r.ok) throw new Error();
          return r.json();
        }),
      ])
        .then(([m, h]) => {
          if (!cancelled) {
            setMetrics(Array.isArray(m) ? m : []);
            setHistory(Array.isArray(h) ? h : []);
            setMetricError('');
          }
        })
        .catch(() => {
          if (!cancelled) setMetricError('Unable to refresh observed performance.');
        });
    void update();
    const timer = setInterval(update, 5000);
    return () => {
      cancelled = true;
      clearInterval(timer);
    };
  }, [checkpoint, start, end, state?.mode]);
  const control = async (action: string, speed?: number) => {
    setBusy(true);
    setError('');
    try {
      const r = await fetch('/api/replay', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ action, ...(speed ? { speed } : {}) }),
      });
      if (!r.ok) {
        const body = await r.json().catch(() => ({}));
        throw new Error(body.detail || `Replay request failed (${r.status})`);
      }
      const s = await fetch('/api/state').then((r) => r.json());
      setState(s);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Replay control failed.');
    } finally {
      setBusy(false);
    }
  };
  const synthetic = state?.model.version === 'demo';
  const replay = state?.mode !== 'live',
    latest = state?.latest,
    candle = state?.candle,
    quote = state?.quote;
  const seconds = Math.max(0, Math.floor(candle?.remaining_seconds || 0));
  const minute = String(Math.floor(seconds / 60)).padStart(2, '0'),
    second = String(seconds % 60).padStart(2, '0');
  const chosen = metrics.find((m) => String(m.checkpoint) === checkpoint);
  const healthGood =
    !!state &&
    !/INCOMPLETE|UNAVAILABLE|ERROR|BLOCKED|STALE|DISCONNECTED|CONNECTING/.test(
      state.status.toUpperCase(),
    );
  const fallbackTimeline = [1, 3, 5, 10, 14].map((k) => ({
    checkpoint: k,
    primary: [5, 10].includes(k),
    state: 'pending',
    forecast: null as Forecast | null,
  }));
  return (
    <div className="app-shell">
      <aside className="rail">
        <a className="brand-mark" href="#overview" aria-label="Aurum overview">
          <svg viewBox="0 0 32 32">
            <path d="m5 25 11-20 11 20h-7l-4-8-4 8z" fill="currentColor" />
          </svg>
        </a>
        <div className="rail-divider" />
        <a
          className="rail-item active"
          href="#overview"
          aria-label="Direction overview"
          title="Direction overview"
        >
          <Icon name="chart" size={21} />
        </a>
        <a
          className="rail-item"
          href="#performance"
          aria-label="Forecast monitoring"
          title="Forecast monitoring"
        >
          <Icon name="pulse" size={21} />
        </a>
        <a className="rail-item" href="#history" aria-label="Forecast journal" title="Forecast journal">
          <Icon name="database" size={21} />
        </a>
        <div className="rail-bottom">
          <Icon name="shield" size={21} />
          <span>LOCAL</span>
        </div>
      </aside>
      <div className="workspace">
        <header className="topbar">
          <div className="wordmark">
            AURUM<span>INTELLIGENCE TERMINAL</span>
          </div>
          <div className="topbar-center">
            <span className="tiny-dot gold" /> XAUUSD <span className="slash">/</span> DIRECTION ENGINE{' '}
            <span className="version">v{state?.model?.version || '1.0.0'}</span>
          </div>
          <div className="connection">
            <i className={`tiny-dot ${connected ? 'green' : 'amber'}`} />
            {connected ? 'Backend connected' : 'Reconnecting'}
            <span className="local-label">READ ONLY</span>
          </div>
        </header>
        <main id="overview">
          <div className="page-heading">
            <div>
              <div className="eyebrow">
                PRECIOUS METALS <span>/</span> 15-MINUTE HORIZON
              </div>
              <h1>
                XAUUSD <span>Direction Intelligence</span>
              </h1>
              <p>Will the active midpoint candle close at or above its open?</p>
            </div>
            <div className="mode-box">
              <span className={`mode-badge ${replay ? 'replay' : 'live'}`}>
                <i className="tiny-dot" />
                {synthetic ? 'SYNTHETIC REPLAY' : replay ? 'HISTORICAL REPLAY' : 'LIVE OBSERVATION'}
              </span>
              <span className="mode-note">
                {synthetic
                  ? 'Simulated quotes · temporary model'
                  : replay
                    ? 'Recorded bid / ask data · no live feed'
                    : 'Read-only MT5 market data'}
              </span>
            </div>
          </div>
          {(error || state?.reason) && (
            <div
              className={`notice ${error || !healthGood ? 'warning' : ''}`}
              role={error ? 'alert' : 'status'}
            >
              <Icon name="info" size={17} />
              <span>{error || state?.reason}</span>
            </div>
          )}
          <section className="summary-grid" aria-label="Market summary">
            <div className="summary-card price-card">
              <div className="small-label">
                GOLD / US DOLLAR <span className="chip">MID</span>
              </div>
              <div className="price-value">
                {number(quote?.mid ?? candle?.mid)}
                <span>USD</span>
              </div>
              <div className="quote-line">
                <span>
                  BID <b>{number(quote?.bid)}</b>
                </span>
                <span>
                  ASK <b>{number(quote?.ask)}</b>
                </span>
                <span>
                  SPREAD <b>{number(quote?.spread, 3)}</b>
                </span>
              </div>
            </div>
            <div className="summary-card">
              <div className="small-label">
                ACTIVE CANDLE <Icon name="chart" size={15} />
              </div>
              <div className="summary-value">
                {candle ? `${timestamp(candle.time).slice(0, 5)}` : '—'} <span>UTC</span>
              </div>
              <div className="summary-bottom">
                Opening midpoint <b>{number(candle?.open)}</b>
              </div>
            </div>
            <div className="summary-card">
              <div className="small-label">
                TIME TO CLOSE <Icon name="clock" size={15} />
              </div>
              <div className="summary-value countdown">
                {candle ? `${minute}:${second}` : '—:—'}
                <span>{replay ? 'REPLAY CLOCK' : 'REMAINING'}</span>
              </div>
              <div className="time-progress">
                <span style={{ width: `${candle ? Math.min(100, (900 - seconds) / 9) : 0}%` }} />
              </div>
            </div>
            <div className="summary-card health-card">
              <div className="small-label">
                MARKET DATA <Icon name="pulse" size={15} />
              </div>
              <div className={`health-value ${healthGood ? 'positive' : 'gold-text'}`}>
                <i className={`tiny-dot ${healthGood ? 'green' : 'amber'}`} />
                {displayStatus(state?.status)}
              </div>
              <div className="summary-bottom">
                {state?.symbol || 'XAUUSD'} <span>·</span>{' '}
                {quote ? `${timestamp(quote.timestamp)} UTC` : 'Awaiting feed'}
              </div>
            </div>
          </section>
          <div className="main-grid">
            <section className="panel chart-panel">
              <div className="panel-heading">
                <div>
                  <span className="panel-title">Price action</span>
                  <span className="panel-subtitle">MIDPOINT CANDLES</span>
                </div>
                <div className="segmented">
                  <span className="selected">15m</span>
                  <span>UTC</span>
                  <span className="chart-type">
                    <Icon name="chart" size={16} />
                  </span>
                </div>
              </div>
              <Candles
                candles={state?.chart || []}
                opening={candle?.open}
                openingTime={candle?.time}
                replay={replay}
              />
              <div className="timeline-section">
                <div className="timeline-heading">
                  <span className="small-label">FORECAST CHECKPOINTS</span>
                  <span className="primary-key">
                    <i /> Primary outputs
                  </span>
                </div>
                <div className="timeline">
                  {(state?.timeline?.length ? state.timeline : fallbackTimeline).map((t) => (
                    <div
                      key={t.checkpoint}
                      className={`timeline-item ${t.primary ? 'primary' : ''} ${t.forecast ? 'done' : ''}`}
                    >
                      <div className="timeline-track">
                        <div className="timeline-node">{t.forecast ? '✓' : t.checkpoint}</div>
                      </div>
                      <div className="timeline-label">
                        {t.checkpoint} MIN {t.primary && <span>PRIMARY</span>}
                      </div>
                      <strong
                        className={
                          t.forecast?.direction === 'Up' ? 'positive' : t.forecast ? 'negative' : ''
                        }
                      >
                        {t.forecast
                          ? `${t.forecast.direction === 'Up' ? '↑' : '↓'} ${percent(t.forecast.p_up)}`
                          : t.state === 'unavailable'
                            ? 'Unavailable'
                            : 'Pending'}
                      </strong>
                      <span className="timeline-time">
                        {t.forecast ? `${timestamp(t.forecast.source_time)} UTC` : 'Complete minutes'}
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            </section>
            <section className="panel forecast-panel">
              <div className="panel-heading">
                <span className="panel-title">Direction forecast</span>
                <span className="forecast-chip">
                  {latest ? `${latest.checkpoint} MIN SNAPSHOT` : 'AWAITING CHECKPOINT'}
                </span>
              </div>
              <Probability label="LightGBM" p={latest?.p_up} />
              <Probability label="Brownian baseline" p={latest?.p_brownian} secondary />
              <div className="forecast-stamp">
                <Icon name="clock" size={15} />
                <span>
                  Forecast as of <b>{latest ? `${timestamp(latest.source_time)} UTC` : '—'}</b>
                </span>
              </div>
              <p className="forecast-note">
                Probabilities update only at completed checkpoints. The live price and countdown update
                between forecasts.
              </p>
            </section>
          </div>
          <section id="performance" className="performance-section">
            <div className="section-heading">
              <div>
                <h2>Forecast monitoring</h2>
                <p>
                  {replay
                    ? 'Realized results from the current replay.'
                    : 'Realized results from live observed forecasts.'}{' '}
                  Outcomes include ties as Up.
                </p>
              </div>
              <span className="observation-label">
                <Icon name="database" size={14} />
                {replay ? 'REPLAY OBSERVED' : 'LIVE OBSERVED'}
              </span>
            </div>
            <div className="filterbar">
              <div className="checkpoint-filter">
                <span className="small-label">CHECKPOINT</span>
                {[1, 3, 5, 10, 14].map((k) => (
                  <button
                    key={k}
                    onClick={() => setCheckpoint(String(k))}
                    className={checkpoint === String(k) ? 'selected' : ''}
                  >
                    {k}m
                  </button>
                ))}
              </div>
              <div className="date-filter">
                <label>
                  FROM{' '}
                  <input
                    type="date"
                    value={start}
                    onChange={(e) => setStart(e.target.value)}
                    max={end || undefined}
                  />
                </label>
                <span>—</span>
                <label>
                  TO{' '}
                  <input
                    type="date"
                    value={end}
                    onChange={(e) => setEnd(e.target.value)}
                    min={start || undefined}
                  />
                </label>
                {(start || end) && (
                  <button
                    onClick={() => {
                      setStart('');
                      setEnd('');
                    }}
                    className="clear-filter"
                  >
                    Clear
                  </button>
                )}
              </div>
            </div>
            {metricError && (
              <div className="metric-error" role="status">
                {metricError}
              </div>
            )}
            <div className="analytics-grid">
              <div className="metrics-block">
                <div className="metric-card">
                  <span className="small-label">DIRECTIONAL ACCURACY</span>
                  <strong>{percent(chosen?.accuracy)}</strong>
                  <span className="metric-context">Correct classifications at {checkpoint} minutes</span>
                </div>
                <div className="metric-card">
                  <span className="small-label">BRIER SCORE</span>
                  <strong>{number(chosen?.brier, 4)}</strong>
                  <span className="metric-context">
                    Mean squared probability error · lower is better
                  </span>
                </div>
                <div className="metric-card">
                  <span className="small-label">RESOLVED FORECASTS</span>
                  <strong>{chosen ? number(chosen.n, 0) : '—'}</strong>
                  <span className="metric-context">Completed candles in the selected date range</span>
                </div>
                <div className="metric-card">
                  <span className="small-label">LOG LOSS</span>
                  <strong>{number(chosen?.logloss, 4)}</strong>
                  <span className="metric-context">Probability scoring · lower is better</span>
                </div>
              </div>
              <div className="panel calibration-panel">
                <div className="panel-heading">
                  <span className="panel-title">Probability calibration</span>
                  <span className="calibration-legend">
                    <i className="tiny-dot gold" />
                    Observed <i className="legend-dash" />
                    Ideal
                  </span>
                </div>
                <Calibration metric={chosen} />
              </div>
            </div>
          </section>
          <section id="history" className="panel history-panel">
            <div className="panel-heading">
              <div>
                <span className="panel-title">Prediction journal</span>
                <span className="panel-subtitle">{checkpoint} MINUTE CHECKPOINT</span>
              </div>
              <span className="muted small-text">Latest 60 forecasts · immutable snapshots</span>
            </div>
            <HistoryTable history={history} />
          </section>
          <section className="research-section">
            <button
              className="research-toggle"
              onClick={() => setResearchOpen(!researchOpen)}
              aria-expanded={researchOpen}
            >
              <Icon name="info" size={17} />
              <span>Historical research reference</span>
              <span className="research-toggle-note">Separate from observed results</span>
              <span className={researchOpen ? 'rotate' : ''}>
                <Icon name="chevron" size={16} />
              </span>
            </button>
            {researchOpen && (
              <div className="research-content">
                <p>
                  These scores cover the original research model from January through October 2026.
                  Replay uses a separate model when the synthetic demo is running. All scores measure
                  broker midpoint direction. Venue settlement and trading returns can differ.
                </p>
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>EVALUATION</th>
                        <th>MODEL</th>
                        <th>CHECKPOINT</th>
                        <th>SAMPLES</th>
                        <th>ACCURACY</th>
                        <th>BRIER</th>
                      </tr>
                    </thead>
                    <tbody>
                      {(state?.research || [])
                        .filter((r) => r.source === 'final_2026_scores.csv')
                        .map((r, i) => (
                          <tr key={i}>
                            <td>{String(r.evaluation_mode || r.mode || '—')}</td>
                            <td>{String(r.model || '—')}</td>
                            <td>{String(r.checkpoint || '—')}m</td>
                            <td>{number(Number(r.n), 0)}</td>
                            <td>{percent(Number(r.accuracy))}</td>
                            <td>{number(Number(r.brier), 4)}</td>
                          </tr>
                        ))}
                    </tbody>
                  </table>
                  {!state?.research?.length && (
                    <div className="table-empty">Historical reference records are unavailable.</div>
                  )}
                </div>
              </div>
            )}
          </section>
          <footer>
            <span>
              <Icon name="shield" size={14} /> LOCAL INFERENCE <i>·</i> PREDICTION ONLY <i>·</i> NO ORDER
              EXECUTION
            </span>
            <span>
              Parity{' '}
              <b
                className={/PASS|VERIFIED/i.test(state?.parity?.status || '') ? 'positive' : 'gold-text'}
              >
                {displayStatus(state?.parity?.status || 'PENDING')}
              </b>
              <i>·</i> Broker clock {state?.clock?.verified ? 'verified' : 'unverified'}
            </span>
          </footer>
        </main>
        {replay && (
          <div className="replay-dock">
            <div className="replay-dock-label">
              <Icon name="play" size={16} />
              <div>
                <strong>{synthetic ? 'Synthetic replay' : 'Historical replay'}</strong>
                <span>
                  {state?.replay?.time
                    ? `${timestamp(state.replay.time, true)} UTC`
                    : 'Waiting for replay engine'}
                </span>
              </div>
            </div>
            <div className="replay-buttons">
              <button
                aria-label="Reset replay"
                title="Reset to start"
                disabled={busy || !state}
                onClick={() => void control('reset')}
              >
                <Icon name="reset" size={17} />
              </button>
              <button
                className="play-button"
                disabled={busy || !state}
                onClick={() => void control(state?.replay?.playing ? 'pause' : 'play')}
              >
                <Icon name={state?.replay?.playing ? 'pause' : 'play'} size={17} />
                {state?.replay?.playing ? 'Pause' : 'Play'}
              </button>
              <button
                aria-label="Advance replay"
                title="Advance one step"
                disabled={busy || !state || state.replay.playing}
                onClick={() => void control('step')}
              >
                <Icon name="step" size={17} />
              </button>
              <span className="dock-divider" />
              <label className="speed-label">
                SPEED
                <select
                  aria-label="Replay speed"
                  value={state?.replay?.speed || 60}
                  disabled={busy || !state}
                  onChange={(e) =>
                    void control(state?.replay?.playing ? 'play' : 'pause', Number(e.target.value))
                  }
                >
                  {[1, 15, 60, 300, 900].map((s) => (
                    <option key={s} value={s}>
                      {s}×
                    </option>
                  ))}
                </select>
              </label>
            </div>
            <div className="replay-warning">
              {synthetic ? 'Simulated data' : 'Historical data'}
              <br />
              <b>Not a live market feed</b>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
);
