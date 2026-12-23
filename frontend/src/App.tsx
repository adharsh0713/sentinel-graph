import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity, AlertTriangle, BarChart3, Boxes, Database, FileUp, Moon,
  Network, Shield, ShieldAlert, Sun, Upload,
} from 'lucide-react';
import { EXAMPLES } from './examples';

/* SentinelGraph Console — one surface, no modes (ADR-0010).
   Every number on screen comes from the API (/health, /metrics, /forecast),
   the operator's own uploaded input, or a labelled evaluation record.
   Research-stage capability is labelled research. Nothing is invented. */

const FEATURES = [
  'total_packets_mean','total_packets_sum','total_packets_max','total_bytes_mean',
  'total_bytes_sum','total_bytes_max','avg_packet_size_mean','avg_packet_size_max',
  'fwd_ratio_mean','fwd_ratio_max','bwd_ratio_mean','bwd_ratio_max','byte_rate_mean',
  'byte_rate_max','packet_rate_mean','packet_rate_max','syn_rate_mean','syn_rate_max',
  'ack_rate_mean','ack_rate_max','rst_rate_mean','rst_rate_max','flow_duration_mean','flow_duration_max',
];
const HORIZONS = [30, 60, 120, 300] as const;

interface Attribution { feature: string; attribution: number; delta: number; current_value: number }
interface ForecastResponse {
  model?: { name: string; version: string; members?: number; degraded: boolean; degraded_reason?: string | null; latency_ms?: number };
  forecast_horizons: Record<string, number>;
  thresholds_by_horizon: Record<string, number>;
  predicted_intensity: number;
  intensity_by_horizon: Record<string, number>;
  early_warning: { status: string; threshold: number; validation_fpr_target: number };
  mitre_attack: { tactic: string; technique_id: string; description: string;
    status?: string; family_candidate?: string | null; confidence?: number | null;
    evidence?: string[]; candidate_mapping?: { tactic: string; technique_id: string; technique: string; rationale: string } };
  top_attributions: Attribution[];
  attributions_by_horizon: { horizon_seconds: number; features: Attribution[] }[];
  rollout_change_attribution?: { method: string; risk_change_30s_to_300s: number;
    features: { feature: string; attribution_change: number;
      attribution_30s: number; attribution_300s: number }[] };
  current_state_summary: { total_packets: number; total_bytes: number; packet_rate: number };
}
interface HorizonMetrics {
  validation_threshold_fpr: number; intensity_mae: number;
  test: { threshold: number; precision: number; recall: number; f1: number; fpr: number;
          roc_auc: number; pr_auc: number; tn: number; fp: number; fn: number; tp: number };
}
type Metrics = Record<string, HorizonMetrics>;
interface SessionForecast { id: number; at: Date; source: string; result: ForecastResponse; verdict: string }
type View = 'forecast' | 'hosts' | 'incidents' | 'evaluation' | 'models' | 'sources';
type Source = 'recorded' | 'upload' | 'live';

const pct = (v: number, d = 1) => `${(v * 100).toFixed(d)}%`;
const num = (v: number, d = 3) => v.toFixed(d);
const fmtInt = (v: number) => Math.round(v).toLocaleString('en-IN');

function parseCsv(text: string): number[][] {
  const lines = text.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  if (!lines.length) throw new Error('File is empty.');
  let rows = lines.map((l) => l.split(',').map((c) => c.trim()));
  const firstNumeric = rows[0].every((c) => c !== '' && Number.isFinite(Number(c)));
  if (!firstNumeric) {
    const header = rows[0];
    if (header.length !== 24) throw new Error(`Header has ${header.length} columns; expected 24 canonical features.`);
    const mismatch = header.findIndex((h, i) => h !== FEATURES[i]);
    if (mismatch >= 0) throw new Error(`Header column ${mismatch + 1} is "${header[mismatch]}"; expected "${FEATURES[mismatch]}" (canonical feature order).`);
    rows = rows.slice(1);
  }
  if (rows.length !== 10) throw new Error(`Expected exactly 10 state rows (10 × 30s), got ${rows.length}.`);
  return rows.map((r, i) => {
    if (r.length !== 24) throw new Error(`Row ${i + 1} has ${r.length} columns; expected 24.`);
    return r.map((c, j) => {
      const v = Number(c);
      if (!Number.isFinite(v)) throw new Error(`Row ${i + 1}, column ${j + 1} ("${FEATURES[j]}") is not a finite number: "${c}".`);
      return v;
    });
  });
}

function authHeaders(): Record<string, string> {
  try {
    const key = localStorage.getItem('sentinel-api-key');
    return key ? { Authorization: `Bearer ${key}` } : {};
  } catch { return {}; }
}

async function apiJson(path: string, init?: RequestInit): Promise<unknown> {
  const res = await fetch(path, {
    ...init, headers: { ...authHeaders(), ...(init?.headers ?? {}) } });
  const body = await res.json().catch(() => ({}));
  if (!res.ok) {
    const msg = (body as { error?: string }).error;
    throw new Error(msg ? `${res.status}: ${msg}` : `Request failed (${res.status}).`);
  }
  return body;
}

function Sparkline({ values, stroke }: { values: number[]; stroke: string }) {
  const w = 72, h = 20, min = Math.min(...values), max = Math.max(...values), span = max - min || 1;
  const pts = values.map((v, i) => `${(i / (values.length - 1)) * w},${h - 2 - ((v - min) / span) * (h - 4)}`).join(' ');
  return (<svg width={w} height={h} aria-hidden="true"><polyline points={pts} fill="none" stroke={stroke} strokeWidth="1.5" /></svg>);
}

export default function App() {
  const [view, setView] = useState<View>('forecast');
  const [source, setSource] = useState<Source>('recorded');
  const [theme, setTheme] = useState<'light' | 'dark'>(() =>
    (document.documentElement.dataset.theme as 'light' | 'dark') || 'light');
  const [health, setHealth] = useState<{ ok: boolean; device?: string } | null>(null);
  const [me, setMe] = useState<{ tenant_id: string; role: string; auth_mode: string; demo_mode: boolean } | null>(null);
  const [keyInput, setKeyInput] = useState('');
  const refreshMe = useCallback(() => {
    apiJson('/auth/me').then((b) => setMe(b as typeof me)).catch(() => setMe(null));
  }, []);
  useEffect(() => { refreshMe(); }, [refreshMe]);
  const canOperate = !me || me.role === 'operator' || me.role === 'admin';
  const [sequence, setSequence] = useState<number[][] | null>(null);
  const [seqLabel, setSeqLabel] = useState('');
  const [result, setResult] = useState<ForecastResponse | null>(null);
  const [session, setSession] = useState<SessionForecast[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [attrHorizon, setAttrHorizon] = useState(30);
  const [metrics, setMetrics] = useState<Metrics | null>(null);
  const [extras, setExtras] = useState<Record<string, unknown> | null>(null);
  const [metricsError, setMetricsError] = useState('');
  const [metricsLoading, setMetricsLoading] = useState(false);
  const fileRef = useRef<HTMLInputElement>(null);
  const [replay, setReplay] = useState<{ day: string; seqs: number[][][]; truth: number[]; idx: number; playing: boolean; speed: number } | null>(null);
  const replayRef = useRef(replay); replayRef.current = replay;
  const idRef = useRef(0);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try { localStorage.setItem('sentinel-theme', theme); } catch { /* private mode */ }
  }, [theme]);

  useEffect(() => {
    apiJson('/health')
      .then((b) => setHealth({ ok: true, device: (b as { device?: string }).device }))
      .catch(() => setHealth({ ok: false }));
  }, []);

  const loadMetrics = useCallback(() => {
    setMetricsLoading(true); setMetricsError('');
    apiJson('/metrics')
      .then((b) => { setMetrics((b as { metrics: Metrics }).metrics); setExtras(b as Record<string, unknown>); })
      .catch((e: Error) => setMetricsError(e.message))
      .finally(() => setMetricsLoading(false));
  }, []);
  useEffect(() => { if (view === 'evaluation' || view === 'models') loadMetrics(); }, [view, loadMetrics]);

  const runForecast = useCallback(async (seq: number[][], label: string) => {
    setBusy(true); setError('');
    try {
      const body = await apiJson('/forecast', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ sequence: seq }),
      }) as ForecastResponse;
      setResult(body); setSequence(seq); setSeqLabel(label);
      setSession((s) => [...s, { id: ++idRef.current, at: new Date(), source: label, result: body, verdict: 'unreviewed' }]);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Forecast request failed.');
    } finally { setBusy(false); }
  }, []);

  const onFile = async (f: File) => {
    setError('');
    try {
      const seq = parseCsv(await f.text());
      await runForecast(seq, `Upload · ${f.name}`);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Could not parse file.');
    }
  };

  const startReplay = useCallback(async (day: string) => {
    setError('');
    try {
      const start = day.startsWith('Friday-02') ? 1050 : day.startsWith('Thursday-01') ? 1000 : 1000;
      const b = await apiJson(`/replay?day=${encodeURIComponent(day)}&start=${start}&count=120`) as
        { sequences: number[][][]; truth_attack_30s: number[] };
      setReplay({ day, seqs: b.sequences, truth: b.truth_attack_30s, idx: 0, playing: true, speed: 1 });
    } catch (e) { setError(e instanceof Error ? e.message : 'Replay failed to load.'); }
  }, []);
  useEffect(() => {
    if (!replay?.playing) return;
    const t = setInterval(async () => {
      const r = replayRef.current;
      if (!r || !r.playing) return;
      if (r.idx >= r.seqs.length) { setReplay({ ...r, playing: false }); return; }
      await runForecast(r.seqs[r.idx], `Replay · ${r.day} #${r.idx} · truth30s=${r.truth[r.idx]}`);
      const cur = replayRef.current;
      if (cur) setReplay({ ...cur, idx: cur.idx + 1 });
    }, 900 / (replay?.speed ?? 1));
    return () => clearInterval(t);
  }, [replay?.playing, replay?.speed, runForecast]);
  const [liveStatus, setLiveStatus] = useState<Record<string, unknown> | null>(null);
  const liveAction = useCallback(async (path: string, body?: unknown) => {
    setBusy(true); setError('');
    try {
      const b = await apiJson(path, body === undefined ? undefined : {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      }) as Record<string, unknown>;
      if (path === '/live/forecast') {
        const result = b as unknown as ForecastResponse;
        setResult(result); setSeqLabel('Live session window');
        setSession((s) => [...s, { id: ++idRef.current, at: new Date(),
          source: 'Live session', result, verdict: 'unreviewed' }]);
        const live = (b as { live?: { status?: Record<string, unknown> } }).live;
        if (live?.status) setLiveStatus(live.status);
      } else {
        setLiveStatus((b.final as Record<string, unknown>) ?? b);
      }
    } catch (e) { setError(e instanceof Error ? e.message : 'Live request failed.'); }
    finally { setBusy(false); }
  }, []);
  const alerts = session.filter((s) => s.result.early_warning.status !== 'NORMAL').length;
  const nav: { id: View; label: string; icon: typeof Activity; badge?: string }[] = [
    { id: 'forecast', label: 'Forecast', icon: Activity },
    { id: 'hosts', label: 'Hosts', icon: Network, badge: 'research' },
    { id: 'incidents', label: 'Incidents', icon: ShieldAlert, badge: alerts ? String(alerts) : undefined },
    { id: 'evaluation', label: 'Evaluation', icon: BarChart3 },
    { id: 'models', label: 'Models', icon: Boxes },
    { id: 'sources', label: 'Sources', icon: Database },
  ];

  return (
    <div className="min-h-screen flex flex-col">
      <header className="flex flex-wrap items-center gap-3 px-4 py-2.5 border-b border-earth-border bg-earth-panel">
        <div className="flex items-center gap-2 font-extrabold text-[15px]">
          <Shield size={18} className="text-earth-risk" /> SentinelGraph
          <span className="font-semibold text-earth-muted text-[12px]">attack forecasting console</span>
        </div>
        <div className="flex items-center gap-1 ml-2" role="group" aria-label="Data source">
          {(['recorded', 'upload', 'live'] as Source[]).map((s) => (
            <button key={s} onClick={() => { setSource(s); setView('forecast'); }}
              className="btn" style={source === s ? { background: 'var(--panel2)', borderColor: 'var(--risk)' } : undefined}
              title={s === 'live' ? 'Live ingestion session (ADR-0032): packet/flow adapters into the same 30s state builder; parity measured, gaps labelled.' : undefined}>
              {s === 'recorded' ? 'Recorded' : s === 'upload' ? 'Upload' : 'Live'}
            </button>
          ))}
        </div>
        <div className="ml-auto flex items-center gap-3 text-[12px]">
          <span className="chip" title="Production runs one champion model; challengers stay in shadow until they beat it on the locked protocol (ADR-0011).">
            Champion: SentinelNet ens5 · 5/2/3
          </span>
          <span title={health === null ? 'Checking API…' : health.ok ? `API healthy${health.device ? ` · ${health.device}` : ''}` : 'API unreachable'}>
            <span style={{ color: health?.ok ? 'var(--healthy)' : 'var(--critical)' }}>●</span>{' '}
            {health === null ? 'checking…' : health.ok ? 'API healthy' : 'API unreachable'}
          </span>
          {me && (
            <span className="chip" title={me.demo_mode
              ? 'Local demo mode: auth disabled, localhost only (ADR-0034). Create tenants for real use.'
              : `Authenticated as ${me.role} in tenant ${me.tenant_id} (${me.auth_mode} mode)`}
              style={me.demo_mode ? { color: 'var(--critical)', borderColor: 'var(--critical)' } : undefined}>
              {me.demo_mode ? 'DEMO MODE — auth off' : `${me.tenant_id} · ${me.role}`}
            </span>
          )}
          <input type="password" value={keyInput} placeholder="API key"
            aria-label="API key" className="btn" style={{ width: 110 }}
            onChange={(e) => setKeyInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key !== 'Enter') return;
              try {
                if (keyInput.trim()) localStorage.setItem('sentinel-api-key', keyInput.trim());
                else localStorage.removeItem('sentinel-api-key');
              } catch { /* private mode */ }
              setKeyInput(''); refreshMe(); loadMetrics();
            }} />
          <button className="btn" aria-label="Toggle light/dark theme"
            onClick={() => setTheme(theme === 'dark' ? 'light' : 'dark')}>
            {theme === 'dark' ? <Sun size={15} /> : <Moon size={15} />}
          </button>
        </div>
      </header>

      <div className="flex flex-1 min-h-0">
        <nav className="w-[168px] shrink-0 border-r border-earth-border bg-earth-panel p-2 flex flex-col gap-1" aria-label="Views">
          {nav.map(({ id, label, icon: Icon, badge }) => (
            <button key={id} onClick={() => setView(id)}
              className="flex items-center gap-2 text-left rounded-lg px-2.5 py-2 font-semibold"
              style={view === id ? { background: 'var(--panel2)', color: 'var(--text)' } : { color: 'var(--muted)' }}>
              <Icon size={16} /> {label}
              {badge && <span className="chip ml-auto" style={{ color: 'var(--risk)' }}>{badge}</span>}
            </button>
          ))}
          <p className="mt-auto px-2 text-[11px] leading-relaxed text-earth-muted">
            One surface, one pipeline. Sources change; the screen does not (ADR-0010).
          </p>
        </nav>

        <main className="flex-1 min-w-0 p-4 overflow-auto">
          {view === 'forecast' && (
            <ForecastView source={source} busy={busy} error={error} result={result}
              sequence={sequence} seqLabel={seqLabel} session={session}
              attrHorizon={attrHorizon} setAttrHorizon={setAttrHorizon}
              fileRef={fileRef} onFile={onFile}
              onExample={(seq, label) => runForecast(seq, label)} replay={replay} setReplay={setReplay} startReplay={startReplay} liveStatus={liveStatus} liveAction={liveAction} canOperate={canOperate} />
          )}
          {view === 'hosts' && <HostsView />}
          {view === 'incidents' && (
            <IncidentsView session={session}
              setVerdict={(id, v) => setSession((s) => s.map((x) => x.id === id ? { ...x, verdict: v } : x))} />
          )}
          {view === 'evaluation' && (
            <EvaluationView metrics={metrics} extras={extras} error={metricsError} loading={metricsLoading} retry={loadMetrics} />
          )}
          {view === 'models' && <ModelsView metrics={metrics} result={result} error={metricsError} />}
          {view === 'sources' && <SourcesView health={health} goForecast={(s) => { setSource(s); setView('forecast'); }} />}
        </main>
      </div>
    </div>
  );
}

function statusColor(status: string) {
  if (status === 'CRITICAL') return 'var(--critical)';
  if (status === 'ELEVATED' || status === 'WATCH') return 'var(--risk)';
  return 'var(--healthy)';
}

function ForecastView(props: {
  source: Source; busy: boolean; error: string; result: ForecastResponse | null;
  sequence: number[][] | null; seqLabel: string; session: SessionForecast[];
  attrHorizon: number; setAttrHorizon: (h: number) => void;
  fileRef: React.RefObject<HTMLInputElement>; onFile: (f: File) => void;
  onExample: (seq: number[][], label: string) => void;
  replay: { day: string; seqs: number[][][]; truth: number[]; idx: number; playing: boolean; speed: number } | null;
  setReplay: (r: { day: string; seqs: number[][][]; truth: number[]; idx: number; playing: boolean; speed: number } | null) => void;
  startReplay: (day: string) => void;
  liveStatus: Record<string, unknown> | null;
  liveAction: (path: string, body?: unknown) => void;
  canOperate: boolean;
}) {
  const { result, sequence, session } = props;
  const attrs = result?.attributions_by_horizon.find((a) => a.horizon_seconds === props.attrHorizon)?.features
    ?? result?.top_attributions ?? [];
  const maxAttr = Math.max(...attrs.map((a) => a.attribution), 1e-12);

  return (
    <div className="flex flex-col gap-4 max-w-[1180px]">
      <section className="panel p-4">
        <h2 className="font-extrabold text-[15px] mb-1">Forecast from a 10 × 24 state window</h2>
        <p className="text-earth-muted mb-3">
          Ten consecutive 30-second network states, 24 aggregate features each — the same
          contract the champion SentinelNet was trained on (aggregate-only requests run degraded: host stream imputed). Risk values below come from
          <span className="num"> POST /forecast</span> at runtime; nothing is precomputed in this page.
        </p>
        {props.source === 'recorded' ? (
          <>
          <div className="flex flex-wrap gap-2">
            {EXAMPLES.map((ex) => (
              <button key={ex.id} className="btn" disabled={props.busy}
                title={`${ex.file} — ${ex.provenance}`}
                onClick={() => props.onExample(ex.sequence, `Recorded · ${ex.label} (${ex.provenance})`)}>
                Load {ex.label.toLowerCase()}
              </button>
            ))}
            <span className="text-earth-muted self-center text-[12px]">
              Real held-out test sequences from <span className="num">samples/</span>; labels are ground truth, risks are computed live.
            </span>
          </div>
          <div className="flex flex-wrap items-center gap-2 mt-3">
            <span className="font-bold text-[12px]">Replay recorded day:</span>
            {['Wednesday-28-02-2018', 'Thursday-01-03-2018', 'Friday-02-03-2018'].map((d) => (
              <button key={d} className="btn" onClick={() => props.startReplay(d)}>{d.slice(0, 13)}</button>
            ))}
            {props.replay && (
              <>
                <button className="btn" onClick={() => props.setReplay({ ...props.replay!, playing: !props.replay!.playing })}>
                  {props.replay.playing ? 'Pause' : 'Play'}
                </button>
                {[1, 2, 4].map((sp) => (
                  <button key={sp} className="btn" style={props.replay!.speed === sp ? { borderColor: 'var(--risk)' } : undefined}
                    onClick={() => props.setReplay({ ...props.replay!, speed: sp })}>{sp}×</button>
                ))}
                <span className="num text-[12px] text-earth-muted">
                  {props.replay.day} · step {props.replay.idx}/{props.replay.seqs.length}
                  {props.replay.idx > 0 && <> · truth30s={props.replay.truth[props.replay.idx - 1]}</>}
                </span>
              </>
            )}
          </div>
          </>
        ) : props.source === 'live' ? (
          <div className="flex flex-col gap-2">
            <div className="flex flex-wrap items-center gap-2">
              <button className="btn btn-primary" disabled={props.busy || !props.canOperate} title={props.canOperate ? undefined : "Requires operator role"}
                onClick={() => props.liveAction('/live/start', { source: 'packets' })}>Start live session</button>
              <button className="btn" disabled={props.busy || !props.canOperate} title={props.canOperate ? undefined : "Requires operator role"}
                onClick={() => props.liveAction('/live/replay', { kind: 'pcap_sample' })}>Replay sample PCAP</button>
              <button className="btn" disabled={props.busy || !props.canOperate} title={props.canOperate ? undefined : "Requires operator role"}
                onClick={() => props.liveAction('/live/replay', { kind: 'cic_day', day: 'Thursday-15-02-2018', max_flows: 200000 })}>Replay flow day (degraded)</button>
              <button className="btn" disabled={props.busy}
                onClick={() => props.liveAction('/live/forecast')}>Forecast live window</button>
              <button className="btn" disabled={props.busy}
                onClick={() => props.liveAction('/live/status')}>Refresh status</button>
              <button className="btn" disabled={props.busy || !props.canOperate} title={props.canOperate ? undefined : "Requires operator role"}
                onClick={() => props.liveAction('/live/stop', {})}>Stop</button>
            </div>
            <p className="text-earth-muted text-[12px]">
              Packet/flow adapters feed the same 30s state builder (ADR-0032). Host stream absent
              means the forecast is labelled degraded, never silent. Emit lag is reported in status.
            </p>
            {props.liveStatus && (
              <p className="num text-[12px]">
                active={String(props.liveStatus.active ?? false)}
                {' · '}source={String(props.liveStatus.source ?? '—')}
                {' · '}window={String(props.liveStatus.window_states ?? 0)}/10
                {' · '}degraded={String(props.liveStatus.degraded ?? '—')}
                {' · '}lag={String(props.liveStatus.emit_lag_s ?? '—')}s
                {' · '}counters={JSON.stringify(props.liveStatus.counters ?? {})}
              </p>
            )}
          </div>
        ) : (
          <div className="flex flex-wrap items-center gap-2">
            <input ref={props.fileRef} type="file" accept=".csv,text/csv" className="hidden"
              onChange={(e) => { const f = e.target.files?.[0]; if (f) props.onFile(f); e.target.value = ''; }} />
            <button className="btn btn-primary" disabled={props.busy || !props.canOperate} title={props.canOperate ? undefined : "Requires operator role"} onClick={() => props.fileRef.current?.click()}>
              <span className="inline-flex items-center gap-1.5"><FileUp size={15} /> Upload prepared-state CSV</span>
            </button>
            <span className="text-earth-muted text-[12px]">
              Exactly 10 rows × 24 numeric columns, canonical feature order, optional header row. Validated in-browser before sending.
            </span>
          </div>
        )}
        {props.busy && <p className="mt-3 text-earth-muted">Running forecast…</p>}
        {props.error && (
          <p className="mt-3 flex items-center gap-2 font-semibold" style={{ color: 'var(--critical)' }}>
            <AlertTriangle size={15} /> {props.error}
          </p>
        )}
        {props.seqLabel && !props.busy && (
          <p className="mt-3 text-[12px] text-earth-muted">Input: <span className="num">{props.seqLabel}</span></p>
        )}
      </section>

      {!result && !props.busy && (
        <section className="panel p-6 text-earth-muted">
          No forecast yet this session. Load a recorded example or upload a prepared-state CSV —
          the same pipeline serves both.
        </section>
      )}

      {result && (
        <>
          <section className="grid grid-cols-1 lg:grid-cols-[1fr_300px] gap-4">
            <div className="panel p-4">
              <div className="flex flex-wrap items-baseline gap-3 mb-3">
                <h3 className="font-extrabold">Risk by horizon</h3>
                <span className="chip" style={{ color: statusColor(result.early_warning.status), borderColor: statusColor(result.early_warning.status) }}>
                  {result.early_warning.status}
                </span>
                <span className="text-earth-muted text-[12px]">
                  thresholds chosen on validation under a {pct(result.early_warning.validation_fpr_target, 0)} FPR cap
                </span>
                {result.model && (
                  <span className="chip" style={result.model.degraded ? { color: 'var(--risk)', borderColor: 'var(--risk)' } : { color: 'var(--healthy)' }}
                    title={result.model.degraded_reason ?? 'Full aggregate + host stream'}>
                    {result.model.name} {result.model.version}{result.model.degraded ? ' · DEGRADED (no host stream)' : ' · full stream'}
                  </span>
                )}
              </div>
              <div className="flex flex-col gap-3">
                {HORIZONS.map((h) => {
                  const risk = result.forecast_horizons[`${h}s_ahead`];
                  const thr = result.thresholds_by_horizon[`${h}s_ahead`];
                  const inten = result.intensity_by_horizon[`${h}s_ahead`];
                  const over = risk >= thr;
                  return (
                    <div key={h} title={`Champion SentinelNet · horizon ${h}s · threshold ${num(thr)} · source: ${props.seqLabel}`}>
                      <div className="flex justify-between text-[12px] mb-1">
                        <span className="font-bold">{h}s ahead</span>
                        <span className="num">
                          risk <b style={{ color: over ? 'var(--critical)' : 'var(--healthy)' }}>{pct(risk)}</b>
                          {' · '}threshold {pct(thr)}{' · '}intensity {num(inten)}
                        </span>
                      </div>
                      <div className="relative h-3 rounded" style={{ background: 'var(--panel2)' }}>
                        <div className="absolute inset-y-0 left-0 rounded"
                          style={{ width: `${Math.min(100, risk * 100)}%`, background: over ? 'var(--critical)' : 'var(--healthy)' }} />
                        <div className="absolute inset-y-[-3px] w-[2px]" style={{ left: `${thr * 100}%`, background: 'var(--risk)' }}
                          title={`Alert threshold ${pct(thr)}`} />
                      </div>
                    </div>
                  );
                })}
              </div>
              <p className="mt-3 text-[12px] text-earth-muted">
                Current state (last window, from your input):{' '}
                <span className="num">{fmtInt(result.current_state_summary.total_packets)}</span> packets,{' '}
                <span className="num">{fmtInt(result.current_state_summary.total_bytes)}</span> bytes, packet rate{' '}
                <span className="num">{num(result.current_state_summary.packet_rate, 1)}</span>.
              </p>
            </div>

            <div className="flex flex-col gap-4">
              <div className="panel p-4">
                <h3 className="font-extrabold mb-2">MITRE ATT&amp;CK</h3>
                <p className="font-bold" style={{ color: 'var(--risk)' }}>
                  {result.mitre_attack.tactic} · {result.mitre_attack.technique_id}
                </p>
                <p className="text-earth-muted mt-1">{result.mitre_attack.description}</p>
                {result.mitre_attack.family_candidate && (
                  <p className="mt-2 text-[12px]">
                    Family candidate: <b>{result.mitre_attack.family_candidate}</b>
                    {result.mitre_attack.confidence != null &&
                      <> · confidence <span className="num">{pct(result.mitre_attack.confidence)}</span></>}
                    {result.mitre_attack.candidate_mapping &&
                      <> · would map to {result.mitre_attack.candidate_mapping.technique_id}{' '}
                        {result.mitre_attack.candidate_mapping.technique}</>}
                  </p>
                )}
                {result.mitre_attack.evidence && result.mitre_attack.evidence.length > 0 && (
                  <p className="text-earth-muted mt-1 text-[12px]">
                    Evidence features: {result.mitre_attack.evidence.join(', ')}
                  </p>
                )}
                <p className="text-earth-muted mt-2 text-[12px]">
                  R2 evaluated 2026-12-15: chronological splits are family-disjoint, so
                  per-family precision on unseen families is 0 (ADR-0014). Assignment
                  stays off; candidate + abstention is the honest output.
                </p>
              </div>
              <div className="panel p-4">
                <h3 className="font-extrabold mb-2">Session risk timeline</h3>
                <Timeline session={session} />
                <p className="text-earth-muted text-[12px] mt-1">
                  30s risk per forecast run this session; dashed line = latest 30s threshold.
                </p>
              </div>
            </div>
          </section>

          <section className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <div className="panel p-4">
              <div className="flex items-center gap-2 mb-3">
                <h3 className="font-extrabold">Why — top contributing features</h3>
                <div className="ml-auto flex gap-1">
                  {HORIZONS.map((h) => (
                    <button key={h} className="btn" style={{ padding: '2px 8px', ...(props.attrHorizon === h ? { background: 'var(--panel2)', borderColor: 'var(--risk)' } : {}) }}
                      aria-pressed={props.attrHorizon === h}
                      onClick={() => props.setAttrHorizon(h)}>{h}s</button>
                  ))}
                </div>
              </div>
              <div className="flex flex-col gap-2">
                {attrs.map((a) => (
                  <div key={a.feature}>
                    <div className="flex justify-between text-[12px]">
                      <span className="num">{a.feature}</span>
                      <span className="num text-earth-muted">
                        attribution {a.attribution.toExponential(2)} · current {num(a.current_value, 2)}
                      </span>
                    </div>
                    <div className="h-2 rounded" style={{ background: 'var(--panel2)' }}>
                      <div className="h-full rounded" style={{ width: `${(a.attribution / maxAttr) * 100}%`, background: 'var(--risk)' }} />
                    </div>
                  </div>
                ))}
              </div>
              <p className="text-earth-muted text-[12px] mt-3">
                Gradient-times-input attribution magnitude from the API (mean absolute
                contribution across the 10 states), not SHAP.
              </p>
              {result?.rollout_change_attribution && (
                <div className="mt-4">
                  <h4 className="font-bold text-[13px] mb-1">
                    Rollout change — what drives risk from 30s to 300s
                    {' '}(Δrisk {result.rollout_change_attribution.risk_change_30s_to_300s >= 0 ? '+' : ''}
                    {result.rollout_change_attribution.risk_change_30s_to_300s.toFixed(3)})
                  </h4>
                  <div className="flex flex-col gap-1">
                    {result.rollout_change_attribution.features.map((f) => (
                      <div key={f.feature} className="flex justify-between text-[12px]">
                        <span className="num">{f.feature}</span>
                        <span className="num text-earth-muted">
                          Δ attribution {f.attribution_change >= 0 ? '+' : ''}
                          {f.attribution_change.toExponential(2)}
                        </span>
                      </div>
                    ))}
                  </div>
                  <p className="text-earth-muted text-[12px] mt-2">
                    {result.rollout_change_attribution.method}. Signed change in
                    feature contribution across the forecast rollout.
                  </p>
                </div>
              )}
            </div>

            <div className="panel p-4">
              <h3 className="font-extrabold mb-3">Current-state inspector (your input, 24 features)</h3>
              {sequence ? (
                <div className="grid grid-cols-2 gap-x-4 gap-y-1.5">
                  {FEATURES.map((f, j) => (
                    <div key={f} className="flex items-center justify-between gap-2 text-[11.5px]">
                      <span className="num truncate" title={f}>{f}</span>
                      <Sparkline values={sequence.map((r) => r[j])} stroke="var(--muted)" />
                      <span className="num w-[76px] text-right">{num(sequence[9][j], 2)}</span>
                    </div>
                  ))}
                </div>
              ) : <p className="text-earth-muted">No input sequence loaded.</p>}
            </div>
          </section>
        </>
      )}
    </div>
  );
}

function Timeline({ session }: { session: SessionForecast[] }) {
  if (!session.length) return <p className="text-earth-muted">No forecasts yet.</p>;
  const w = 260, h = 72, pad = 6;
  const risks = session.map((s) => s.result.forecast_horizons['30s_ahead']);
  const thr = session[session.length - 1].result.thresholds_by_horizon['30s_ahead'];
  const x = (i: number) => pad + (session.length === 1 ? w / 2 : (i / (session.length - 1)) * (w - 2 * pad));
  const y = (v: number) => h - pad - v * (h - 2 * pad);
  return (
    <svg viewBox={`0 0 ${w} ${h}`} className="w-full" role="img" aria-label="Session 30 second risk timeline">
      <line x1={pad} x2={w - pad} y1={y(thr)} y2={y(thr)} stroke="var(--risk)" strokeDasharray="4 3" />
      {session.length > 1 && (
        <polyline points={risks.map((r, i) => `${x(i)},${y(r)}`).join(' ')} fill="none" stroke="var(--critical)" strokeWidth="2" />
      )}
      {risks.map((r, i) => (
        <circle key={i} cx={x(i)} cy={y(r)} r="3.5"
          fill={r >= thr ? 'var(--critical)' : 'var(--healthy)'}>
          <title>{session[i].at.toLocaleTimeString()} · {session[i].source} · 30s risk {pct(r)}</title>
        </circle>
      ))}
    </svg>
  );
}

function HostsView() {
  return (
    <section className="panel p-5 max-w-[820px]">
      <h2 className="font-extrabold text-[15px] flex items-center gap-2">
        Hosts <span className="chip" style={{ color: 'var(--risk)' }}>research</span>
      </h2>
      <p className="mt-3 leading-relaxed">
        The host/IP graph with attack progression ships only if the temporal GNN beats the
        champion SentinelNet on the locked evaluation protocol, or earns a defined complementary
        role such as per-host risk (ADR-0011). The current aggregate state representation
        deliberately carries no IP or host identity, so there is no honest graph to draw yet.
      </p>
      <p className="mt-3 leading-relaxed text-earth-muted">
        Path to this view: PCAP ingestion with identity-preserving telemetry → host
        interaction graph → temporal GNN benchmarked against the champion (persistence
        baseline, onset subset, per-day, FPR-capped thresholds). If it does not earn its
        place, this stays a research view — we do not ship theatre.
      </p>
    </section>
  );
}

function IncidentsView({ session, setVerdict }: {
  session: SessionForecast[]; setVerdict: (id: number, v: string) => void;
}) {
  return (
    <section className="panel p-4 max-w-[980px]">
      <h2 className="font-extrabold text-[15px] mb-1">Incidents — this session's forecasts</h2>
      <p className="text-earth-muted mb-3">
        Every forecast run in this browser session, newest last. The server also keeps an
        append-only audit log (input hash + outcome, never raw traffic). Analyst verdicts
        here are session-local until the incident store lands.
      </p>
      {!session.length ? <p className="text-earth-muted">No forecasts yet. Run one from the Forecast view.</p> : (
        <table>
          <thead><tr><th>Time</th><th>Source</th><th>Alert</th><th>30s</th><th>60s</th><th>120s</th><th>300s</th><th>Verdict</th></tr></thead>
          <tbody>
            {session.map((s) => (
              <tr key={s.id}>
                <td className="num">{s.at.toLocaleTimeString()}</td>
                <td style={{ textAlign: 'left' }}>{s.source}</td>
                <td><span className="chip" style={{ color: statusColor(s.result.early_warning.status) }}>{s.result.early_warning.status}</span></td>
                {HORIZONS.map((h) => <td key={h} className="num">{pct(s.result.forecast_horizons[`${h}s_ahead`])}</td>)}
                <td>
                  <select value={s.verdict} onChange={(e) => setVerdict(s.id, e.target.value)} aria-label="Analyst verdict">
                    <option value="unreviewed">unreviewed</option>
                    <option value="true">true alert</option>
                    <option value="false">false alarm</option>
                    <option value="unknown">unknown</option>
                  </select>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </section>
  );
}

/* Per-day F1 from the 2026-12-16 corrected-ordering retrain (ADR-0019;
   aggregate metrics above come live from GET /metrics). */
const PER_DAY_F1: { day: string; note: string; f1: [number, number, number, number] }[] = [
  { day: '28 Feb 2018', note: 'test', f1: [0.015, 0.007, 0.015, 0.015] },
  { day: '1 Mar 2018', note: 'test · infiltration', f1: [0.006, 0.0, 0.0, 0.0] },
  { day: '2 Mar 2018', note: 'test · botnet', f1: [0.395, 0.427, 0.341, 0.503] },
];

function EvaluationView({ metrics, extras, error, loading, retry }: {
  metrics: Metrics | null; extras: Record<string, unknown> | null;
  error: string; loading: boolean; retry: () => void;
}) {
  const champion = extras?.champion as {
    version: string; metrics_test: { mean_test_f1: number; mean_test_roc_auc: number;
      quiet_day_h1_f1_mean: number; mean_test_ece: number;
      alert_episodes_test_h1: number; onsets: { caught_at_or_before: number; total: number } };
    caveats: string[];
  } | undefined;
  const finalRun = extras?.final_test_run as {
    mean_over_horizons_serving_threshold: { f1: number; roc_auc: number;
      pr_auc: number; ece_10bin: number };
    per_day_h1_serving_threshold: Record<string, { f1: number; roc_auc: number }>;
    quiet_day_h1_f1_mean_first_two_test_days: number;
    onsets: { total: number; caught_at_serving_threshold: number; onset_auc_h1: number };
    alert_episodes_h1: number; false_alert_episodes_h1: number;
    horizons: Record<string, { operating_curve: Record<string,
      { f1: number; alarm_rate: number }> }>;
  } | undefined;
  const calib = extras?.calibration_leadtime as {
    horizons: Record<string, { test_raw: { ece_10bin: number; brier: number } }>;
    lead_time: { test_onsets: number; onsets_with_alert_at_or_before: number;
                 alert_episodes_test: number; false_alert_episodes_no_attack_within_5min: number; caveat: string };
  } | undefined;
  const bench = extras?.challenger_benchmark as {
    results: { model: string; sequence_length: number; mean_test_f1: number }[];
  } | undefined;
  const multiseed = extras?.multiseed_benchmark as {
    seeds: number[];
    summary: Record<string, {
      mean_test_f1: { mean: number; sd: number };
      mean_test_roc_auc: { mean: number; sd: number };
      mean_val_roc_auc: { mean: number; sd: number };
      onsets_caught: number[]; onsets_total: number;
    }>;
  } | undefined;
  const batch2 = extras?.challenger_batch2 as {
    decision_matrix: { model: string; f1_mean: number; f1_sd: number; roc: number;
      pr: number; quiet_day_h1_f1: number; onsets: string; ece: number | null;
      history_steps: number }[];
  } | undefined;
  const quiet = extras?.quiet_host_packet as {
    results: Record<string, {
      mean_test_f1: { mean: number; sd: number };
      mean_test_roc_auc: { mean: number };
      mean_val_roc_auc: { mean: number };
      quiet_day_h1_f1_mean: { mean: number };
      mean_test_ece: { mean: number };
      onsets_caught_per_seed: number[]; onsets_total: number;
    }>;
  } | undefined;
  const programme = (['gru_programme', 'host_programme', 'own_formulation', 'coverage_feature_retest', 'calibration_regime', 'cross_dataset_r5', 'full_coverage_retrain', 'packet_feature_retrain', 'world_model_w2', 'world_model_v2', 'world_model_v3', 'world_model_v4', 'world_model_v5', 'ensemble_blend', 'operating_point_fix', 'lofo_detached_v6', 'lofo_operating_curve', 'threshold_crossfit'] as const)
    .map((k) => [k, extras?.[k]] as const).filter(([, v]) => v) as
    [string, { decision_rows?: { model: string; f1: number; roc: number;
      val_roc: number; quiet: number; onsets: string; ece: number;
      episodes: number }[] }][];
  const worldModel = extras?.world_model_w2 as {
    dynamics_state_mae_test: Record<string, { world_model_mae: number;
      persistence_mae: number; beats_persistence: boolean }>;
    attribution_example: { window_day: string; method: string;
      risk_timeline_10_steps: number[];
      horizons: Record<string, { risk: number;
        top_features: { feature: string; attribution: number }[] }> };
  } | undefined;
  const worldModelV2 = extras?.world_model_v2 as {
    dynamics_state_mae_test: Record<string, { world_model_mae: number;
      persistence_mae: number; beats_persistence: boolean } | boolean>;
  } | undefined;
  const worldModelV3 = extras?.world_model_v3 as {
    dynamics_state_mae_test: Record<string, { transition_world_model_mae: number;
      transition_persistence_mae: number; transition_damped_persistence_mae: number;
      transition_beats_persistence: boolean } | boolean>;
  } | undefined;
  const worldModelV4 = extras?.world_model_v4 as {
    dynamics_state_mae_test: Record<string, { transition_world_model_mae: number;
      transition_persistence_mae: number; transition_damped_persistence_mae: number;
      transition_beats_persistence: boolean;
      transition_beats_damped_persistence: boolean;
      world_model_mae: number; persistence_mae: number } | boolean>;
  } | undefined;
  const worldModelV5 = extras?.world_model_v5 as {
    dynamics_state_mae_test: Record<string, { transition_world_model_mae: number;
      transition_persistence_mae: number; transition_damped_persistence_mae: number;
      transition_beats_persistence: boolean;
      transition_beats_damped_persistence: boolean;
      world_model_mae: number; persistence_mae: number } | boolean>;
  } | undefined;
  const gnn = extras?.gnn_challenger as {
    coverage: string;
    horizons: Record<string, { test: { f1: number; fpr: number; pr_auc: number } }>;
    champion_same_test_days: { horizons: Record<string, { f1: number; pr_auc: number }> };
    onset_subset_test: { onsets: number; caught_at_threshold: number };
  } | undefined;
  return (
    <div className="flex flex-col gap-4 max-w-[1080px]">
      <section className="panel p-4">
        <h2 className="font-extrabold text-[15px] mb-1">Evaluation — champion SentinelNet, locked protocol</h2>
        <p className="text-earth-muted mb-3">
          CSE-CIC-IDS2018, all 10 days, chronological 5/2/3 split (train 14/15/16/20/21 Feb,
          validation 22/23 Feb, test 28 Feb + 1/2 Mar). Thresholds chosen on validation under
          a 5% FPR cap. Aggregate table is served live from <span className="num">GET /metrics</span>.
        </p>
        {loading && <p className="text-earth-muted">Loading metrics…</p>}
        {error && (
          <div>
            <p className="flex items-center gap-2 font-semibold" style={{ color: 'var(--critical)' }}>
              <AlertTriangle size={15} /> Metrics unavailable: {error}
            </p>
            <p className="text-earth-muted mt-1">
              If the server requires an API token, this console cannot read metrics until
              authenticated access is wired up. No numbers are shown rather than stale ones.
            </p>
            <button className="btn mt-3" onClick={retry}>Retry</button>
          </div>
        )}
        {metrics && !error && (
          <table>
            <thead><tr>
              <th>Horizon</th><th>F1</th><th>Precision</th><th>Recall</th><th>FPR</th>
              <th>ROC-AUC</th><th>PR-AUC</th><th>Intensity MAE</th><th>Threshold</th><th>TP / FP / FN / TN</th>
            </tr></thead>
            <tbody>
              {[1, 2, 4, 10].map((steps) => {
                const m = metrics[`${steps}_steps`];
                if (!m) return null;
                const t = m.test;
                return (
                  <tr key={steps}>
                    <td className="font-bold">{steps * 30}s</td>
                    <td className="num">{num(t.f1)}</td><td className="num">{num(t.precision)}</td>
                    <td className="num">{num(t.recall)}</td><td className="num">{pct(t.fpr)}</td>
                    <td className="num">{num(t.roc_auc)}</td><td className="num">{num(t.pr_auc)}</td>
                    <td className="num">{num(m.intensity_mae)}</td><td className="num">{num(t.threshold)}</td>
                    <td className="num">{t.tp} / {t.fp} / {t.fn} / {t.tn}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        )}
      </section>

      {champion && (
        <section className="panel p-4">
          <h3 className="font-extrabold mb-1">Champion row — SentinelNet {champion.version} (ADR-0031)</h3>
          <table>
            <thead><tr><th>Model</th><th>Test F1</th><th>ROC</th><th>Quiet h1</th><th>ECE</th><th>Episodes</th><th>Onsets</th></tr></thead>
            <tbody><tr>
              <td><b>SentinelNet ens5 −onset-weight</b></td>
              <td className="num">{num(champion.metrics_test.mean_test_f1)}</td>
              <td className="num">{num(champion.metrics_test.mean_test_roc_auc)}</td>
              <td className="num">{num(champion.metrics_test.quiet_day_h1_f1_mean)}</td>
              <td className="num">{num(champion.metrics_test.mean_test_ece)}</td>
              <td className="num">{champion.metrics_test.alert_episodes_test_h1}</td>
              <td className="num">{champion.metrics_test.onsets.caught_at_or_before}/{champion.metrics_test.onsets.total}</td>
            </tr></tbody>
          </table>
          <p className="text-earth-muted mt-2 text-[12px]">{champion.caveats.join(' · ')}</p>
        </section>
      )}

      {finalRun && (
        <section className="panel p-4">
          <h3 className="font-extrabold mb-1">Final test run and programme bounds (ADR-0074/0075)</h3>
          <p className="text-earth-muted mb-3">
            Serving recipe scored once under pre-registration; nothing branched on the
            outcome. Mean F1 {num(finalRun.mean_over_horizons_serving_threshold.f1)},
            ROC {num(finalRun.mean_over_horizons_serving_threshold.roc_auc)},
            PR {num(finalRun.mean_over_horizons_serving_threshold.pr_auc)},
            ECE {num(finalRun.mean_over_horizons_serving_threshold.ece_10bin)},
            quiet-day h1 {num(finalRun.quiet_day_h1_f1_mean_first_two_test_days)},
            onsets {finalRun.onsets.caught_at_serving_threshold}/{finalRun.onsets.total}
            (onset AUC {num(finalRun.onsets.onset_auc_h1)}),
            episodes {finalRun.alert_episodes_h1} ({finalRun.false_alert_episodes_h1} false).
            Sustained-risk forecasting; early warning not demonstrated (ADR-0055/0065).
            Stage progression consistency-only (ADR-0067); external ranking weak with
            dead zero-shot operating point (ADR-0069); cross-dataset asymmetric
            (ADR-0071); calibration not transferable without local labels (ADR-0073).
            Champion unchanged, no promotion.
          </p>
          <table>
            <thead><tr><th>Day (h1)</th><th>F1</th><th>ROC</th>
              <th>Op. curve 1% F1 / alarm</th><th>5%</th><th>10%</th></tr></thead>
            <tbody>
              {Object.entries(finalRun.per_day_h1_serving_threshold).map(([day, v]) => (
                <tr key={day}><td className="font-bold">{day}</td>
                  <td className="num">{num(v.f1)}</td><td className="num">{num(v.roc_auc)}</td>
                  {['alarm_1pct', 'alarm_5pct', 'alarm_10pct'].map((r) => {
                    const row = finalRun.horizons['30s'].operating_curve[r];
                    return <td key={r} className="num">{num(row.f1)} / {num(row.alarm_rate)}</td>;
                  })}
                </tr>
              ))}
            </tbody>
          </table>
          <p className="text-earth-muted mt-2 text-[12px]">
            Operating-curve columns are pooled h1 at 1/5/10% validation alarm budgets;
            realised pooled alarm exceeds nominal under prevalence shift (ADR-0075).
          </p>
        </section>
      )}

      <section className="panel p-4">
        <h3 className="font-extrabold mb-1">Per-day F1 (test split)</h3>
        <p className="text-earth-muted mb-3">
          Source: 2026-12-16 corrected-ordering retrain (ADR-0019). The aggregate is driven by
          the loud botnet day; quiet infiltration scores zero at the validation threshold. Only 5 attack onsets
          exist in the test split, so early-warning evidence is still thin.
        </p>
        <table>
          <thead><tr><th>Day</th><th>30s</th><th>60s</th><th>120s</th><th>300s</th></tr></thead>
          <tbody>
            {PER_DAY_F1.map((d) => (
              <tr key={d.day}>
                <td><b>{d.day}</b> <span className="text-earth-muted">· {d.note}</span></td>
                {d.f1.map((v, i) => <td key={i} className="num">{num(v)}</td>)}
              </tr>
            ))}
          </tbody>
        </table>
      </section>

      {calib && (
        <section className="panel p-4">
          <h3 className="font-extrabold mb-1">Calibration &amp; lead time (R1)</h3>
          <p className="text-earth-muted mb-3">
            Raw test calibration by horizon on corrected ordering; temperature scaling
            from validation is mixed and not shipped (ADR-0013/0019). Lead time:{' '}
            <b>{calib.lead_time.onsets_with_alert_at_or_before}/{calib.lead_time.test_onsets} onsets</b>{' '}
            alerted at or before onset; {calib.lead_time.alert_episodes_test} alert episodes,{' '}
            {calib.lead_time.false_alert_episodes_no_attack_within_5min} false. {calib.lead_time.caveat}
          </p>
          <table>
            <thead><tr><th>Horizon</th><th>ECE (10-bin)</th><th>Brier</th></tr></thead>
            <tbody>
              {Object.entries(calib.horizons).map(([h, v]) => (
                <tr key={h}><td className="font-bold">{h}</td>
                  <td className="num">{num(v.test_raw.ece_10bin)}</td>
                  <td className="num">{num(v.test_raw.brier)}</td></tr>
              ))}
            </tbody>
          </table>
        </section>
      )}
      {bench && (
        <section className="panel p-4">
          <h3 className="font-extrabold mb-1">Challengers &amp; sequence-length ablation</h3>
          <p className="text-earth-muted mb-3">
            Mean test F1 across horizons, corrected ordering (ADR-0019). GRU is stable
            (~0.67) and beats every LSTM; LSTM-10 collapsed under this protocol.
            No promotion without owner approval.
          </p>
          <table>
            <thead><tr><th>Model</th><th>5 steps</th><th>10 steps</th><th>20 steps</th><th>30 steps</th></tr></thead>
            <tbody>
              {['lstm', 'gru'].map((m) => (
                <tr key={m}><td className="font-bold">{m.toUpperCase()}</td>
                  {[5, 10, 20, 30].map((len) => {
                    const r = bench.results.find((x) => x.model === m && x.sequence_length === len);
                    return <td key={len} className="num">{r ? num(r.mean_test_f1) : '—'}</td>;
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      )}
      {multiseed && (
        <section className="panel p-4">
          <h3 className="font-extrabold mb-1">Multi-seed benchmark (5 seeds, ADR-0021)</h3>
          <p className="text-earth-muted mb-3">
            Mean ± sd across seeds {multiseed.seeds.join(', ')}, identical protocol and
            validation FPR≤5% threshold rule. GRU-10 is the stable operating point;
            LSTM-30 ranks better but its thresholds swing by seed. Onsets caught 0/5
            in every run. No promotion without owner approval.
          </p>
          <table>
            <thead><tr><th>Model</th><th>Test F1</th><th>Test ROC-AUC</th><th>Val ROC-AUC</th><th>Onsets</th></tr></thead>
            <tbody>
              {Object.entries(multiseed.summary).map(([name, v]) => (
                <tr key={name}><td className="font-bold">{name.toUpperCase()}</td>
                  <td className="num">{num(v.mean_test_f1.mean)} ± {num(v.mean_test_f1.sd)}</td>
                  <td className="num">{num(v.mean_test_roc_auc.mean)} ± {num(v.mean_test_roc_auc.sd)}</td>
                  <td className="num">{num(v.mean_val_roc_auc.mean)} ± {num(v.mean_val_roc_auc.sd)}</td>
                  <td className="num">{v.onsets_caught.reduce((a, b) => a + b, 0)}/{v.onsets_total * v.onsets_caught.length}</td></tr>
              ))}
            </tbody>
          </table>
        </section>
      )}
      {batch2 && (
        <section className="panel p-4">
          <h3 className="font-extrabold mb-1">Challenger batch 2 — decision matrix (ADR-0022)</h3>
          <p className="text-earth-muted mb-3">
            Seed-ensembles, classical models and TCN under the same corrected protocol
            and validation FPR≤5% threshold rule. Evidence table only — no champion
            swap or promotion without owner approval.
          </p>
          <table>
            <thead><tr><th>Model</th><th>Test F1</th><th>ROC-AUC</th><th>PR-AUC</th>
              <th>Quiet-day h1 F1</th><th>Onsets</th><th>ECE</th><th>History</th></tr></thead>
            <tbody>
              {batch2.decision_matrix.map((r) => (
                <tr key={r.model}><td className="font-bold">{r.model}</td>
                  <td className="num">{num(r.f1_mean)} ± {num(r.f1_sd)}</td>
                  <td className="num">{num(r.roc)}</td>
                  <td className="num">{num(r.pr)}</td>
                  <td className="num">{num(r.quiet_day_h1_f1)}</td>
                  <td className="num">{r.onsets}</td>
                  <td className="num">{r.ece === null ? '—' : num(r.ece)}</td>
                  <td className="num">{r.history_steps} steps</td></tr>
              ))}
            </tbody>
          </table>
        </section>
      )}
      {quiet && (
        <section className="panel p-4">
          <h3 className="font-extrabold mb-1">Quiet-attack host/packet features (ADR-0023)</h3>
          <p className="text-earth-muted mb-3">
            24 host/packet features from the PCAP subset (~23 of ~440 hosts/day,
            coverage mask for uncovered train days) added to the 24 aggregate
            features, full 5/2/3 protocol, 5 seeds. Quiet-day ranking moves
            (validation ROC above chance for the first time); onsets remain
            0/5 and seed stability worsens. Evidence only, no promotion.
          </p>
          <table>
            <thead><tr><th>Arm</th><th>Test F1</th><th>Test ROC</th><th>Val ROC</th>
              <th>Quiet-day h1 F1</th><th>Onsets</th><th>ECE</th></tr></thead>
            <tbody>
              {Object.entries(quiet.results).map(([name, r]) => (
                <tr key={name}><td className="font-bold">{name}</td>
                  <td className="num">{num(r.mean_test_f1.mean)} ± {num(r.mean_test_f1.sd)}</td>
                  <td className="num">{num(r.mean_test_roc_auc.mean)}</td>
                  <td className="num">{num(r.mean_val_roc_auc.mean)}</td>
                  <td className="num">{num(r.quiet_day_h1_f1_mean.mean)}</td>
                  <td className="num">{Math.max(...r.onsets_caught_per_seed)}/{r.onsets_total} best seed</td>
                  <td className="num">{num(r.mean_test_ece.mean)}</td></tr>
              ))}
            </tbody>
          </table>
        </section>
      )}
      {programme.map(([key, prog]) => prog.decision_rows && (
        <section className="panel p-4" key={key}>
          <h3 className="font-extrabold mb-1">{key.split('_').join(' ')} — programme results</h3>
          <p className="text-earth-muted mb-3">
            Owner programme (GRU → host → own formulation), locked protocol, validation-selected
            configs, no promotion. Full method and caveats in the ADR for this phase.
          </p>
          <table>
            <thead><tr><th>Model</th><th>F1</th><th>ROC</th><th>Val ROC</th><th>Quiet h1</th>
              <th>Onsets</th><th>ECE</th><th>Episodes</th></tr></thead>
            <tbody>
              {prog.decision_rows.map((r) => (
                <tr key={r.model}><td className="font-bold">{r.model}</td>
                  <td className="num">{num(r.f1)}</td><td className="num">{num(r.roc)}</td>
                  <td className="num">{num(r.val_roc)}</td><td className="num">{num(r.quiet)}</td>
                  <td className="num">{r.onsets}</td><td className="num">{num(r.ece)}</td>
                  <td className="num">{r.episodes}</td></tr>
              ))}
            </tbody>
          </table>
        </section>
      ))}
      {worldModel && (
        <section className="panel p-4">
          <h3 className="font-extrabold mb-1">World model rollout (W2) — research / challenger, not promoted</h3>
          <p className="text-earth-muted mb-3">
            RSSM latent dynamics with K-step prior rollout; risk read off the simulated
            trajectory (ADR-0039/0040). Predeclared dynamics criterion <b>failed</b>: decoded
            rollout states are worse than persistence at every step, so the latent carries
            risk signal, not faithful state content. Champion unchanged.
          </p>
          <table>
            <thead><tr><th>Rollout step</th><th>World-model state MAE</th>
              <th>Persistence MAE</th><th>Beats persistence</th></tr></thead>
            <tbody>
              {Object.entries(worldModel.dynamics_state_mae_test).map(([step, v]) => (
                <tr key={step}><td className="font-bold">{step.replace('_', ' ')}</td>
                  <td className="num">{num(v.world_model_mae)}</td>
                  <td className="num">{num(v.persistence_mae)}</td>
                  <td className="num" style={{ color: v.beats_persistence ? 'var(--healthy)' : 'var(--critical)' }}>
                    {v.beats_persistence ? 'yes' : 'no'}</td></tr>
              ))}
            </tbody>
          </table>
          <h4 className="font-bold mt-4 mb-1">
            Example rollout risk timeline — {worldModel.attribution_example.window_day} infiltration window
          </h4>
          <p className="text-earth-muted mb-2">
            Attribution: {worldModel.attribution_example.method}; top 30s driver{' '}
            <span className="num">{worldModel.attribution_example.horizons['30s']?.top_features[0]?.feature}</span>.
          </p>
          <div className="flex items-end gap-1" style={{ height: 72 }}>
            {worldModel.attribution_example.risk_timeline_10_steps.map((r, i) => (
              <div key={i} className="flex flex-col items-center gap-1" style={{ flex: 1 }}>
                <span className="num" style={{ fontSize: 10 }}>{num(r, 2)}</span>
                <div style={{ width: '100%', height: Math.max(3, r * 52),
                  background: 'var(--risk)', borderRadius: 3 }} />
                <span className="text-earth-muted" style={{ fontSize: 10 }}>{(i + 1) * 30}s</span>
              </div>
            ))}
          </div>
        </section>
      )}
      {worldModelV5 && (
        <section className="panel p-4">
          <h3 className="font-extrabold mb-1">World model v5 rollout — research / challenger, not promoted</h3>
          <p className="text-earth-muted mb-3">
            RSSM v5 (ADR-0048/0049): frozen v4 dynamics + richer readout MLP, validation-PR
            selection, quiet-step delta shrinkage. Dynamics <b>PASS retained</b> on transition
            steps vs persistence and damped persistence, overall MAE now beats persistence at
            steps 1/2. Forecasting recovery <b>failed</b>: ensemble F1 0.482, onsets 0/5,
            171 alert episodes. Sustained-risk signal, not early warning. Champion unchanged.
          </p>
          <table>
            <thead><tr><th>Rollout step</th><th>Transition MAE (world model)</th>
              <th>Persistence</th><th>Damped persistence</th><th>Beats both</th>
              <th>Overall MAE vs persistence</th></tr></thead>
            <tbody>
              {Object.entries(worldModelV5.dynamics_state_mae_test)
                .filter(([step]) => step.startsWith('step_'))
                .map(([step, v]) => typeof v === 'object' && (
                <tr key={step}><td className="font-bold">{step.replace('_', ' ')}</td>
                  <td className="num">{num(v.transition_world_model_mae)}</td>
                  <td className="num">{num(v.transition_persistence_mae)}</td>
                  <td className="num">{num(v.transition_damped_persistence_mae)}</td>
                  <td className="num" style={{ color: v.transition_beats_persistence && v.transition_beats_damped_persistence ? 'var(--healthy)' : 'var(--critical)' }}>
                    {v.transition_beats_persistence && v.transition_beats_damped_persistence ? 'yes' : 'no'}</td>
                  <td className="num">{num(v.world_model_mae)} vs {num(v.persistence_mae)}</td></tr>
              ))}
            </tbody>
          </table>
        </section>
      )}

      {worldModelV4 && (
        <section className="panel p-4">
          <h3 className="font-extrabold mb-1">World model v4 rollout — research / challenger, not promoted</h3>
          <p className="text-earth-muted mb-3">
            RSSM v4 (ADR-0046/0047): two-stage dynamics-first training, checkpoint selected on
            validation transition MAE, live KL, anchor-conditioned decoder. Ensemble F1 0.566,
            onsets 1/5, 69 alert episodes — forecasting regressed. The predeclared dynamics
            criterion <b>passed</b> on transition steps: rollout MAE beats both persistence and
            damped persistence (mean reversion) at steps 1/2/4/10. Overall MAE still fails on
            quiet steps. Sustained-risk signal, not early warning. Champion unchanged.
          </p>
          <table>
            <thead><tr><th>Rollout step</th><th>Transition MAE (world model)</th>
              <th>Persistence</th><th>Damped persistence</th><th>Beats both</th>
              <th>Overall MAE vs persistence</th></tr></thead>
            <tbody>
              {Object.entries(worldModelV4.dynamics_state_mae_test)
                .filter(([step]) => step.startsWith('step_'))
                .map(([step, v]) => typeof v === 'object' && (
                <tr key={step}><td className="font-bold">{step.replace('_', ' ')}</td>
                  <td className="num">{num(v.transition_world_model_mae)}</td>
                  <td className="num">{num(v.transition_persistence_mae)}</td>
                  <td className="num">{num(v.transition_damped_persistence_mae)}</td>
                  <td className="num" style={{ color: v.transition_beats_persistence && v.transition_beats_damped_persistence ? 'var(--healthy)' : 'var(--critical)' }}>
                    {v.transition_beats_persistence && v.transition_beats_damped_persistence ? 'yes' : 'no'}</td>
                  <td className="num">{num(v.world_model_mae)} vs {num(v.persistence_mae)}</td></tr>
              ))}
            </tbody>
          </table>
        </section>
      )}

      {worldModelV2 && (
        <section className="panel p-4">
          <h3 className="font-extrabold mb-1">World model v2 rollout — research / challenger, not promoted</h3>
          <p className="text-earth-muted mb-3">
            RSSM v2 (ADR-0041/0043): residual delta decoder, rollout state loss, packet block.
            Ensemble F1 0.732 beats the champion (0.707) and both W1 packet arms, but the
            predeclared dynamics criterion <b>failed</b>: rollout state MAE is worse than
            persistence at every step, and 61 alert episodes exceed the 42-episode bar.
            Onsets 1/5 — sustained-risk signal, not early warning. Champion unchanged.
          </p>
          <table>
            <thead><tr><th>Rollout step</th><th>World-model state MAE</th>
              <th>Persistence MAE</th><th>Beats persistence</th></tr></thead>
            <tbody>
              {Object.entries(worldModelV2.dynamics_state_mae_test)
                .filter(([step]) => step.startsWith('step_'))
                .map(([step, v]) => typeof v === 'object' && (
                <tr key={step}><td className="font-bold">{step.replace('_', ' ')}</td>
                  <td className="num">{num(v.world_model_mae)}</td>
                  <td className="num">{num(v.persistence_mae)}</td>
                  <td className="num" style={{ color: v.beats_persistence ? 'var(--healthy)' : 'var(--critical)' }}>
                    {v.beats_persistence ? 'yes' : 'no'}</td></tr>
              ))}
            </tbody>
          </table>
        </section>
      )}
      {worldModelV3 && (
        <section className="panel p-4">
          <h3 className="font-extrabold mb-1">World model v3 rollout — research / challenger, not promoted</h3>
          <p className="text-earth-muted mb-3">
            RSSM v3 (ADR-0044/0045): compact 23-dim moving state, transition-weighted
            rollout loss, packet block excluded. Ensemble F1 0.685, onsets 1/5, 80 alert
            episodes. The predeclared dynamics criterion <b>failed</b> on transition steps
            too: rollout MAE is worse than persistence at every step, and a one-parameter
            damped-persistence (mean-reversion) baseline beats both. Sustained-risk signal,
            not early warning. Champion unchanged.
          </p>
          <table>
            <thead><tr><th>Rollout step</th><th>Transition MAE (world model)</th>
              <th>Persistence</th><th>Damped persistence</th><th>Beats persistence</th></tr></thead>
            <tbody>
              {Object.entries(worldModelV3.dynamics_state_mae_test)
                .filter(([step]) => step.startsWith('step_'))
                .map(([step, v]) => typeof v === 'object' && (
                <tr key={step}><td className="font-bold">{step.replace('_', ' ')}</td>
                  <td className="num">{num(v.transition_world_model_mae)}</td>
                  <td className="num">{num(v.transition_persistence_mae)}</td>
                  <td className="num">{num(v.transition_damped_persistence_mae)}</td>
                  <td className="num" style={{ color: v.transition_beats_persistence ? 'var(--healthy)' : 'var(--critical)' }}>
                    {v.transition_beats_persistence ? 'yes' : 'no'}</td></tr>
              ))}
            </tbody>
          </table>
        </section>
      )}
      {gnn && (
        <section className="panel p-4">
          <h3 className="font-extrabold mb-1">Host-graph temporal GNN — subset challenger (R3)</h3>
          <p className="text-earth-muted mb-3">
            Real host graph from range-extracted PCAP ({gnn.coverage}). Gate verdict:
            does not earn promotion; champion unchanged (ADR-0018/0019). Onsets caught{' '}
            {gnn.onset_subset_test.caught_at_threshold}/{gnn.onset_subset_test.onsets}.
          </p>
          <table>
            <thead><tr><th>Horizon</th><th>GNN F1</th><th>GNN FPR</th><th>GNN PR-AUC</th><th>Champion F1 (same windows)</th><th>Champion PR-AUC</th></tr></thead>
            <tbody>
              {Object.entries(gnn.horizons).map(([h, v]) => (
                <tr key={h}><td className="font-bold">{h}</td>
                  <td className="num">{num(v.test.f1)}</td>
                  <td className="num">{pct(v.test.fpr)}</td>
                  <td className="num">{num(v.test.pr_auc)}</td>
                  <td className="num">{num(gnn.champion_same_test_days.horizons[h].f1)}</td>
                  <td className="num">{num(gnn.champion_same_test_days.horizons[h].pr_auc)}</td></tr>
              ))}
            </tbody>
          </table>
        </section>
      )}
      <section className="panel p-4">
        <h3 className="font-extrabold mb-2">Persistence baseline &amp; holdout — read before quoting F1</h3>
        <ul className="list-disc pl-5 leading-relaxed text-earth-muted">
          <li>Copying the last window scores F1 ≈ 0.99 on sustained attacks. Headline F1
            without the persistence comparison proves little; onset performance is reported
            separately (ADR-0001).</li>
          <li>Holdout (previous 8-day checkpoint, untouched, on days it had never seen):
            1 Mar infiltration F1 0.20–0.33 at &lt;1% FPR — too conservative; 20 Feb DDoS
            recall 1.00 at 73–76% FPR — volume-regime shift. Thresholds do not generalise
            across volume regimes; calibration is research phase R1.</li>
          <li>Empty 30s bins are treated as zero-traffic states — an explicit assumption,
            stated wherever results are reported.</li>
        </ul>
      </section>
    </div>
  );
}

interface RegistryEntry {
  id: string; version: string; kind: string; status: string; role?: string;
  metrics?: { mean_test_f1?: number; quiet_day_h1_f1_mean?: number };
  integrity?: { ok: boolean; problems: string[] };
  caveats?: string[];
}
interface ShadowStatus {
  enabled: boolean; model_id: string | null; sample_rate: number;
  load_error: string | null;
  counters: { scored: number; sampled_out: number; errors: number;
              alert_agree: number; alert_disagree: number };
  mean_abs_risk_delta_30s: number | null;
}

function ModelsView({ metrics, result, error }: {
  metrics: Metrics | null; result: ForecastResponse | null; error: string;
}) {
  const [registry, setRegistry] = useState<RegistryEntry[] | null>(null);
  const [shadow, setShadow] = useState<ShadowStatus | null>(null);
  const [registryError, setRegistryError] = useState('');
  const [ops, setOps] = useState<any>(null);
  useEffect(() => {
    fetch('/registry', { headers: authHeaders() }).then(async (r) => {
      if (!r.ok) throw new Error(`registry ${r.status}`);
      const body = await r.json();
      setRegistry(body.entries as RegistryEntry[]);
    }).catch((e) => setRegistryError(String(e)));
    fetch('/shadow/status', { headers: authHeaders() }).then(async (r) => {
      if (r.ok) setShadow(await r.json() as ShadowStatus);
    }).catch(() => undefined);
    fetch('/ops/metrics', { headers: authHeaders() }).then(async (r) => {
      if (r.ok) setOps(await r.json());
    }).catch(() => undefined);
  }, []);
  const thresholds = result
    ? HORIZONS.map((h) => ({ h, v: result.thresholds_by_horizon[`${h}s_ahead`] }))
    : metrics
      ? [1, 2, 4, 10].map((s) => ({ h: s * 30, v: metrics[`${s}_steps`]?.test.threshold }))
      : [];
  return (
    <div className="flex flex-col gap-4 max-w-[980px]">
      <section className="panel p-4">
        <h2 className="font-extrabold text-[15px] flex items-center gap-2">
          Champion — SentinelNet ensemble (ADR-0031)
          <span className="chip" style={{ color: 'var(--healthy)' }}>production</span>
        </h2>
        <p className="text-earth-muted mt-2 leading-relaxed">
          Dual-stream delta-attention GRU ensemble (5 seeds, −onset-weight) over 10 × 30s
          aggregate + host features; separate risk and intensity heads for 30/60/120/300s.
          Test F1 0.707, quiet-day 0.213, onsets 0/5 — sustained-risk forecasting, not
          early warning. Aggregate-only requests run degraded (host stream imputed, labelled).
          Rollback: SENTINEL_MODEL=lstm serves the retained LSTM-10.
        </p>
        {thresholds.length ? (
          <p className="mt-3 text-[12px]">
            Alert thresholds ({result ? 'from latest forecast response' : 'from GET /metrics'}):{' '}
            {thresholds.map(({ h, v }) => (
              <span key={h} className="num mr-3">{h}s = {v !== undefined ? num(v) : '—'}</span>
            ))}
          </p>
        ) : (
          <p className="mt-3 text-earth-muted">
            Thresholds load from the metrics endpoint or your first forecast.
            {error ? ` Metrics error: ${error}` : ''}
          </p>
        )}
      </section>
      <section className="panel p-4">
        <h3 className="font-extrabold mb-2">Challengers — research / shadow</h3>
        <table>
          <thead><tr><th>Model</th><th>Status</th><th>Promotion gate</th></tr></thead>
          <tbody>
            {[
              ['GRU / LSTM / TCN / classical', 'benchmarked · decision matrix in Evaluation (ADR-0021/0022)'],
              ['Host-graph temporal GNN', 'research · subset benchmark done, gate not passed (ADR-0018)'],
              ['Latent world model', 'research'],
              ['Classical baselines (logistic regression etc.)', 'benchmarked in research layer'],
            ].map(([name, status]) => (
              <tr key={name}>
                <td><b>{name}</b></td>
                <td style={{ textAlign: 'left' }}><span className="chip" style={{ color: 'var(--risk)' }}>{status}</span></td>
                <td style={{ textAlign: 'left' }} className="text-earth-muted">
                  Beat the champion on the locked protocol (persistence, onset, per-day, FPR cap)
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="text-earth-muted mt-3 text-[12px]">
          Production runs exactly one champion (ADR-0011). No challenger forecast is shown
          in this console until it is promoted with a recorded evaluation.
        </p>
      </section>
      <section className="panel p-4">
        <h3 className="font-extrabold mb-2">Model registry (ADR-0033)</h3>
        {registry ? (
          <table>
            <thead><tr><th>Model</th><th>Kind</th><th>Status</th><th>Test F1</th>
              <th>Quiet h1</th><th>Integrity</th></tr></thead>
            <tbody>
              {registry.map((e) => (
                <tr key={e.id}>
                  <td><b>{e.id}</b></td><td>{e.kind}</td>
                  <td><span className="chip" style={{
                    color: e.status === 'champion' ? 'var(--healthy)'
                      : e.status === 'shadow' ? 'var(--risk)' : 'var(--muted)' }}>
                    {e.status}{e.role ? ` · ${e.role}` : ''}</span></td>
                  <td className="num">{e.metrics?.mean_test_f1 !== undefined
                    ? num(e.metrics.mean_test_f1) : '—'}</td>
                  <td className="num">{e.metrics?.quiet_day_h1_f1_mean !== undefined
                    ? num(e.metrics.quiet_day_h1_f1_mean) : '—'}</td>
                  <td>{e.integrity?.ok ? 'verified'
                    : `failed: ${e.integrity?.problems.join('; ')}`}</td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : (
          <p className="text-earth-muted">
            {registryError ? `Registry unavailable: ${registryError}` : 'Loading registry…'}
          </p>
        )}
        <p className="text-earth-muted mt-3 text-[12px]">
          Promotion is gated (integrity, contract, F1 and quiet-day at least champion,
          onsets reported) and never automatic; rollback to the previous champion is
          one audited switch. CLI: scripts/model_registry.py.
        </p>
      </section>
      <section className="panel p-4">
        <h3 className="font-extrabold mb-2">Operations (ADR-0035)</h3>
        {ops ? (
          <p className="leading-relaxed">
            Model <b>{ops.model_version ?? '—'}</b>, uptime{' '}
            <span className="num">{Math.round(ops.uptime_s)}s</span>, requests{' '}
            <span className="num">{ops.requests_total}</span> (5xx{' '}
            <span className="num">{ops.errors_5xx}</span>), forecasts{' '}
            <span className="num">{ops.forecasts}</span>, alert rate{' '}
            <span className="num">{ops.signals.alert_rate !== null
              ? num(ops.signals.alert_rate) : '—'}</span>, degraded rate{' '}
            <span className="num">{ops.signals.degraded_rate !== null
              ? num(ops.signals.degraded_rate) : '—'}</span>, mean 30s risk{' '}
            <span className="num">{ops.signals.mean_risk_30s_recent !== null
              ? num(ops.signals.mean_risk_30s_recent) : '—'}</span>.
            {ops.active_alert_rules.length
              ? <> <b>Active alert rules:</b> {ops.active_alert_rules.join(', ')}.</>
              : ' No alert rules firing.'}
          </p>
        ) : <p className="text-earth-muted">Loading operations metrics…</p>}
      </section>
      <section className="panel p-4">
        <h3 className="font-extrabold mb-2">Shadow serving</h3>
        {shadow ? (
          <p className="leading-relaxed">
            {shadow.enabled
              ? <>Scoring live traffic in parallel with <b>{shadow.model_id}</b> at
                  sample rate {shadow.sample_rate}. Scored {shadow.counters.scored},
                  sampled out {shadow.counters.sampled_out}, errors {shadow.counters.errors},
                  alert agreement {shadow.counters.alert_agree}/
                  {shadow.counters.alert_agree + shadow.counters.alert_disagree}
                  {shadow.mean_abs_risk_delta_30s !== null
                    ? `, mean |risk delta 30s| ${num(shadow.mean_abs_risk_delta_30s)}` : ''}.
                  Shadow output never affects forecasts or alerts.</>
              : <>No shadow model enabled
                  {shadow.load_error ? ` (load error: ${shadow.load_error})` : ''}.
                  Enable via SENTINEL_SHADOW_MODEL or POST /shadow/config.</>}
          </p>
        ) : <p className="text-earth-muted">Loading shadow status…</p>}
      </section>
    </div>
  );
}

function SourcesView({ health, goForecast }: {
  health: { ok: boolean; device?: string } | null; goForecast: (s: Source) => void;
}) {
  const rows: { name: string; status: string; color: string; detail: string; action?: Source }[] = [
    { name: 'Recorded examples', status: 'available', color: 'var(--healthy)', action: 'recorded',
      detail: 'Real held-out 10 × 24 sequences from samples/ (benign + attack), scored live by the champion.' },
    { name: 'Upload prepared-state CSV', status: 'available', color: 'var(--healthy)', action: 'upload',
      detail: 'Operator-supplied 10 × 24 sequence, validated in-browser (shape, finite values, feature order).' },
    { name: 'Live session (packet / Zeek / CIC adapters)', status: 'available', color: 'var(--healthy)', action: 'live',
      detail: 'Streaming 30s state builder producing aggregate + host streams (ADR-0032). Parity measured on a recorded day: flow path exact, host path exact in combined deployment, packet-only aggregate bounded by capture coverage — gaps labelled, degraded mode explicit.' },
    { name: 'Real interface capture', status: 'deployment step', color: 'var(--risk)',
      detail: 'Needs capture privileges / mirror port on the target network and a packet bridge into POST /live/ingest; not enabled from this console.' },
  ];
  return (
    <section className="panel p-4 max-w-[980px]">
      <h2 className="font-extrabold text-[15px] mb-1">Sources — one pipeline, several realities</h2>
      <p className="text-earth-muted mb-3">
        API: {health === null ? 'checking…' : health.ok ? `healthy${health.device ? ` · inference device ${health.device}` : ''}` : 'unreachable'}.
        All sources produce the same rolling 10-state window and the same forecast view.
      </p>
      <div className="flex flex-col gap-3">
        {rows.map((r) => (
          <div key={r.name} className="flex flex-wrap items-start gap-3 border-b border-earth-border pb-3">
            <div className="min-w-[220px]">
              <b>{r.name}</b>{' '}
              <span className="chip" style={{ color: r.color }}>{r.status}</span>
            </div>
            <p className="flex-1 text-earth-muted leading-relaxed">{r.detail}</p>
            {r.action && (
              <button className="btn" onClick={() => goForecast(r.action!)}>
                <span className="inline-flex items-center gap-1.5"><Upload size={14} /> Use in Forecast</span>
              </button>
            )}
          </div>
        ))}
      </div>
    </section>
  );
}
