export type Forecast = {
  candle_time: string;
  checkpoint: number;
  source_time: string;
  model_version: string;
  p_up: number;
  p_down: number;
  p_brownian: number;
  direction: 'Up' | 'Down';
  actual: null | 'Up' | 'Down';
  correct: boolean | null;
  open_mid: number;
  close_mid: number | null;
  quality: string;
  mode: string;
};
export type Metric = {
  checkpoint: number;
  n: number;
  accuracy: number | null;
  brier: number | null;
  logloss: number | null;
  calibration: {
    bin: number | string;
    count: number;
    mean_probability: number;
    observed_frequency: number;
  }[];
};
export type Candle = {
  time: string;
  open: number;
  high: number;
  low: number;
  close: number;
  complete: boolean;
};
export type Snapshot = {
  mode: 'replay' | 'live';
  asof: string;
  status: string;
  reason: string;
  parity: { status: string; [key: string]: unknown };
  model: { name: string; version: string };
  symbol: string;
  quote: { bid: number; ask: number; mid: number; spread: number; timestamp: string } | null;
  candle: {
    time: string;
    time_broker: string;
    open: number;
    mid: number;
    elapsed_minutes: number;
    remaining_seconds: number;
  } | null;
  chart: Candle[];
  timeline: { checkpoint: number; primary: boolean; state: string; forecast: Forecast | null }[];
  latest: Forecast | null;
  history: Forecast[];
  metrics: Metric[];
  research: Record<string, string | number>[];
  clock: { timezone: string; verified: boolean; note: string };
  replay: { playing: boolean; speed: number; time: string; start: string; end: string };
};
