import React, { useState, useEffect, useCallback, useRef } from 'react';
import Header from './components/header/Header';
import NetworkTopology3D from './components/canvas/NetworkTopology3D';
import MultiHorizonForecasting from './components/forecasting/MultiHorizonForecasting';
import ProgressionTimeline from './components/timeline/ProgressionTimeline';
import ThreatIntelligencePanel from './components/intelligence/ThreatIntelligencePanel';
import ExplainabilityPanel from './components/explainability/ExplainabilityPanel';
import ModelBenchmarkDrawer from './components/benchmarks/ModelBenchmarkDrawer';
import { OperatingMode, AlertLevel, PortNodeDefinition, ForecastResponse, HealthResponse } from './types';
import { SCENARIOS } from './constants/scenarios';
import { PORT_MAP, CANONICAL_PORTS } from './constants/nodes';
import { checkBackendHealth, requestForecast } from './services/api';
import { AlertTriangle, Server, Shield, Activity, Info } from 'lucide-react';

export default function App() {
  // Operating Mode: Scenario Simulation vs Live Backend Intelligence
  const [mode, setMode] = useState<OperatingMode>('SCENARIO_SIMULATION');

  // Scenario Simulation State
  const [selectedScenarioKey, setSelectedScenarioKey] = useState<string>('botnet');
  const [currentStepIndex, setCurrentStepIndex] = useState<number>(3); // Default to WATCH step
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [playbackSpeed, setPlaybackSpeed] = useState<number>(1);

  // Live Backend State
  const [backendOnline, setBackendOnline] = useState<boolean>(false);
  const [liveHealth, setLiveHealth] = useState<HealthResponse | null>(null);
  const [liveForecast, setLiveForecast] = useState<ForecastResponse | null>(null);
  const [liveError, setLiveError] = useState<string | null>(null);
  const [isTriggeringInference, setIsTriggeringInference] = useState<boolean>(false);
  const [uploadedFileName, setUploadedFileName] = useState<string | null>(null);
  const [recentRuns, setRecentRuns] = useState<Array<{ fileName: string; forecast: ForecastResponse; completedAt: string }>>([]);

  // Topology Interaction State
  const [selectedPortNode, setSelectedPortNode] = useState<PortNodeDefinition | null>(null);
  const [reducedMotion, setReducedMotion] = useState<boolean>(false);
  const [isBenchmarksOpen, setIsBenchmarksOpen] = useState<boolean>(false);

  // Active scenario data
  const scenario = SCENARIOS[selectedScenarioKey] || SCENARIOS.botnet;
  const currentStep = scenario.steps[currentStepIndex] || scenario.steps[0];

  // Poll backend health on mount and periodically
  const verifyHealth = useCallback(async () => {
    try {
      const h = await checkBackendHealth();
      setBackendOnline(true);
      setLiveHealth(h);
      setLiveError(null);
    } catch {
      setBackendOnline(false);
      setLiveHealth(null);
    }
  }, []);

  useEffect(() => {
    verifyHealth();
    const interval = setInterval(verifyHealth, 10000);
    return () => clearInterval(interval);
  }, [verifyHealth]);

  // Handle Mode Change (Clear stale data per requirement)
  const handleModeChange = (newMode: OperatingMode) => {
    setMode(newMode);
    setSelectedPortNode(null);
    setIsPlaying(false);
    if (newMode === 'LIVE_INTELLIGENCE' && !liveForecast && backendOnline) {
      triggerLiveInference();
    }
  };

  // Live inference requires an actual prepared 10x24 state CSV; never synthesize traffic.
  const triggerLiveInference = async () => {
    setLiveError('Upload a prepared 10-row network-state CSV to run real inference. Synthetic live traffic has been disabled.');
  };

  const handleStateCsv = async (file: File) => {
    const expectedFeatures = [
      'total_packets_mean','total_packets_sum','total_packets_max','total_bytes_mean','total_bytes_sum','total_bytes_max',
      'avg_packet_size_mean','avg_packet_size_max','fwd_ratio_mean','fwd_ratio_max','bwd_ratio_mean','bwd_ratio_max',
      'byte_rate_mean','byte_rate_max','packet_rate_mean','packet_rate_max','syn_rate_mean','syn_rate_max',
      'ack_rate_mean','ack_rate_max','rst_rate_mean','rst_rate_max','flow_duration_mean','flow_duration_max',
    ];
    setIsTriggeringInference(true);
    setLiveError(null);
    setLiveForecast(null);
    setUploadedFileName(null);
    try {
      const raw = (await file.text()).replace(/^\uFEFF/, '').trim();
      if (!raw) throw new Error('The selected CSV is empty.');
      const lines = raw.split(/\r?\n/).filter(line => line.trim().length > 0);
      let dataLines = lines;
      const firstCells = lines[0].split(',').map(cell => cell.trim());
      const firstRowIsHeader = firstCells.some(cell => cell.length > 0 && !Number.isFinite(Number(cell)));
      if (firstRowIsHeader) {
        if (firstCells.length !== 24 || firstCells.some((name, i) => name !== expectedFeatures[i])) {
          throw new Error('CSV feature header does not match the required 24-column order. Regenerate the sample using config/pipeline.yaml.');
        }
        dataLines = lines.slice(1);
      }
      if (dataLines.length !== 10) {
        throw new Error(`Expected 10 data rows (one 5-minute history window); found ${dataLines.length}.`);
      }
      const sequence = dataLines.map((line, rowIndex) => {
        const cells = line.split(',').map(cell => cell.trim());
        if (cells.length !== 24) throw new Error(`Row ${rowIndex + 1} has ${cells.length} columns; expected 24.`);
        const values = cells.map(Number);
        if (values.some(value => !Number.isFinite(value))) throw new Error(`Row ${rowIndex + 1} contains a non-numeric or non-finite value.`);
        return values;
      });
      const forecast = await requestForecast(sequence);
      const completedAt = new Date().toLocaleString();
      setLiveForecast(forecast);
      setUploadedFileName(file.name);
      setRecentRuns(previous => [{ fileName: file.name, forecast, completedAt }, ...previous].slice(0, 2));
      setMode('LIVE_INTELLIGENCE');
    } catch (err: unknown) {
      setLiveError(err instanceof Error ? err.message : 'CSV inference failed.');
    } finally {
      setIsTriggeringInference(false);
    }
  };

  // Playback timer for scenario simulation
  useEffect(() => {
    if (mode !== 'SCENARIO_SIMULATION' || !isPlaying) return;

    const intervalTime = 1800 / playbackSpeed;
    const timer = setInterval(() => {
      setCurrentStepIndex((prev) => {
        if (prev >= scenario.steps.length - 1) {
          setIsPlaying(false);
          return prev;
        }
        return prev + 1;
      });
    }, intervalTime);

    return () => clearInterval(timer);
  }, [mode, isPlaying, playbackSpeed, scenario.steps.length]);

  // Compute unified display telemetry based on active mode
  const displayTelemetry = React.useMemo(() => {
    if (mode === 'LIVE_INTELLIGENCE' && liveForecast) {
      return {
        horizons: liveForecast.forecast_horizons,
        thresholds: liveForecast.thresholds_by_horizon,
        intensity: liveForecast.predicted_intensity,
        alertLevel: liveForecast.early_warning.status,
        mitre: liveForecast.mitre_attack,
        attributions: liveForecast.top_attributions,
        activePort: selectedPortNode?.port ?? 'N/A',
        targetPortNode: selectedPortNode,
        isOnset: false,
        isSimulated: false,
      };
    }

    // Default to Scenario Simulation
    const targetNode = PORT_MAP[currentStep.targetPort] || PORT_MAP[80];
    const isOnset = currentStep.status !== 'NORMAL' && currentStepIndex > 0 && scenario.steps[currentStepIndex - 1].status === 'NORMAL';

    return {
      horizons: {
        '30s_ahead': currentStep.h1,
        '60s_ahead': currentStep.h2,
        '120s_ahead': currentStep.h4,
        '300s_ahead': currentStep.h10,
      },
      intensity: currentStep.int,
      alertLevel: currentStep.status,
      mitre: {
        tactic: currentStep.mitre,
        technique_id: currentStep.technique_id,
        description: currentStep.description,
      },
      attributions: [
        { feature: currentStep.topAttr, delta: currentStep.delta, current_value: currentStep.delta * 1.5 },
        { feature: 'flow_duration_mean', delta: currentStep.delta * 0.45, current_value: 125000 },
        { feature: 'rst_rate_mean', delta: currentStep.delta * 0.2, current_value: 0.12 },
      ],
      activePort: selectedPortNode?.port ?? currentStep.targetPort,
      targetPortNode: selectedPortNode ?? targetNode,
      isOnset,
      isSimulated: true,
    };
  }, [mode, liveForecast, currentStep, currentStepIndex, scenario.steps, selectedPortNode]);

  return (
    <div className="min-h-screen bg-cyber-bg text-slate-100 flex flex-col font-sans cyber-grid selection:bg-cyber-cyan/20 selection:text-cyber-cyan">
      {/* Header */}
      <Header
        mode={mode}
        onChangeMode={handleModeChange}
        selectedScenarioKey={selectedScenarioKey}
        onChangeScenario={(key) => {
          setSelectedScenarioKey(key);
          setCurrentStepIndex(0);
          setIsPlaying(false);
        }}
        backendOnline={backendOnline}
        onOpenBenchmarks={() => setIsBenchmarksOpen(true)}
        onTriggerLiveInference={triggerLiveInference}
        isTriggeringInference={isTriggeringInference}
        reducedMotion={reducedMotion}
        onToggleReducedMotion={() => setReducedMotion((prev) => !prev)}
      />

      {/* Main Container */}
      <main className="flex-1 p-3 sm:p-5 lg:p-6 max-w-7xl mx-auto w-full flex flex-col gap-5">
        {mode === 'LIVE_INTELLIGENCE' && (
          <section className="rounded-xl border border-cyan-500/30 bg-slate-900/70 p-4 flex flex-wrap items-center gap-3">
            <div className="flex-1 min-w-60"><div className="text-sm font-bold text-cyan-300">Run inference on prepared traffic states</div><p className="text-xs text-slate-400 mt-1">Upload 10 consecutive 30-second states with 24 features in the canonical feature order. This is a prepared-state CSV, not a raw CIC-IDS2018 flow CSV.</p></div>
            <label className="cursor-pointer rounded-lg border border-cyan-400/50 px-4 py-2 text-xs font-bold text-cyan-200 hover:bg-cyan-400/10">{isTriggeringInference ? 'PROCESSING…' : 'UPLOAD STATE CSV'}<input type="file" accept=".csv,text/csv" className="hidden" disabled={isTriggeringInference} onChange={e => { const f=e.target.files?.[0]; if(f) void handleStateCsv(f); e.currentTarget.value=''; }} /></label>
          </section>
        )}

        {mode === 'LIVE_INTELLIGENCE' && liveForecast && uploadedFileName && (
          <section className="rounded-xl border border-emerald-500/40 bg-emerald-500/10 p-4 flex flex-col gap-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <div className="text-sm font-bold text-emerald-300">INFERENCE COMPLETED — REAL MODEL OUTPUT</div>
                <div className="text-xs text-slate-300 mt-1">Input: <span className="font-mono text-white">{uploadedFileName}</span> · {liveHealth?.device || 'PyTorch'} · {recentRuns[0]?.completedAt}</div>
              </div>
              <div className="rounded-lg bg-slate-950/50 border border-emerald-500/30 px-3 py-2 text-xs text-emerald-200">{liveForecast.early_warning.status} at 30-second horizon</div>
            </div>
            <div className="grid grid-cols-2 md:grid-cols-4 gap-2">
              {([
                ['30 seconds', '30s_ahead'], ['60 seconds', '60s_ahead'], ['120 seconds', '120s_ahead'], ['300 seconds', '300s_ahead'],
              ] as const).map(([label, key]) => (
                <div key={key} className="rounded-lg bg-slate-950/50 border border-slate-700 p-3">
                  <div className="text-[10px] text-slate-400">ATTACK RISK · {label}</div>
                  <div className="text-2xl font-bold text-white mt-1">{(liveForecast.forecast_horizons[key] * 100).toFixed(1)}%</div>
                  <div className="text-[10px] text-slate-400 mt-1">Threshold {(liveForecast.thresholds_by_horizon[key] * 100).toFixed(1)}%</div>
                </div>
              ))}
            </div>
            <div className="grid grid-cols-1 md:grid-cols-3 gap-2 text-xs">
              <div className="rounded-lg bg-slate-950/40 p-3"><div className="text-slate-400">Predicted attack intensity · next 30s</div><div className="text-lg font-semibold text-violet-300">{(liveForecast.predicted_intensity * 100).toFixed(1)}%</div></div>
              <div className="rounded-lg bg-slate-950/40 p-3"><div className="text-slate-400">Packets in latest input state</div><div className="text-lg font-semibold text-white">{liveForecast.current_state_summary?.total_packets?.toLocaleString(undefined, { maximumFractionDigits: 1 }) ?? 'N/A'}</div></div>
              <div className="rounded-lg bg-slate-950/40 p-3"><div className="text-slate-400">Bytes in latest input state</div><div className="text-lg font-semibold text-white">{liveForecast.current_state_summary?.total_bytes?.toLocaleString(undefined, { maximumFractionDigits: 1 }) ?? 'N/A'}</div></div>
            </div>
            <p className="text-[11px] text-slate-300">Interpretation: each risk percentage estimates whether the corresponding future 30-second state will contain attack-labelled traffic. The intensity percentage estimates the malicious-flow fraction. These are predictions, not confirmed incidents.</p>
            {recentRuns.length === 2 && (
              <div className="overflow-x-auto">
                <div className="text-xs font-bold text-emerald-200 mb-2">LAST TWO UPLOADS — SIDE-BY-SIDE COMPARISON</div>
                <table className="w-full text-xs text-left"><thead className="text-slate-400"><tr><th className="p-2">Uploaded file</th><th className="p-2">30s risk</th><th className="p-2">60s risk</th><th className="p-2">120s risk</th><th className="p-2">300s risk</th><th className="p-2">Intensity</th></tr></thead><tbody>{recentRuns.slice().reverse().map(run => <tr key={`${run.fileName}-${run.completedAt}`} className="border-t border-slate-700"><td className="p-2 font-mono text-slate-200">{run.fileName}</td><td className="p-2">{(run.forecast.forecast_horizons['30s_ahead']*100).toFixed(1)}%</td><td className="p-2">{(run.forecast.forecast_horizons['60s_ahead']*100).toFixed(1)}%</td><td className="p-2">{(run.forecast.forecast_horizons['120s_ahead']*100).toFixed(1)}%</td><td className="p-2">{(run.forecast.forecast_horizons['300s_ahead']*100).toFixed(1)}%</td><td className="p-2">{(run.forecast.predicted_intensity*100).toFixed(1)}%</td></tr>)}</tbody></table>
              </div>
            )}
          </section>
        )}

        {/* Live Mode Error / Warning Banner */}
        {mode === 'LIVE_INTELLIGENCE' && !backendOnline && (
          <div className="p-4 rounded-xl border border-red-500/40 bg-red-500/10 text-red-300 flex items-center justify-between gap-4 font-mono text-xs">
            <div className="flex items-center gap-3">
              <AlertTriangle className="w-5 h-5 text-red-400 shrink-0" />
              <div>
                <span className="font-bold">LIVE BACKEND OFFLINE:</span> Unable to connect to Python REST microservice at{' '}
                <code className="text-white">http://localhost:8080/forecast</code>.
                <p className="text-[11px] text-red-400/80 mt-0.5">
                  Start the server with <code className="text-white">.venv/bin/python src/api/server.py 8080</code> or switch to Scenario Mode.
                </p>
              </div>
            </div>
            <button
              onClick={verifyHealth}
              className="px-3 py-1.5 rounded-lg bg-red-500/20 border border-red-500/40 hover:bg-red-500/30 text-white font-bold transition-colors"
            >
              RETRY CONNECTION
            </button>
          </div>
        )}

        {/* Live Mode Inference Error */}
        {mode === 'LIVE_INTELLIGENCE' && liveError && (
          <div className="p-3.5 rounded-xl border border-amber-500/40 bg-amber-500/10 text-amber-300 font-mono text-xs flex items-center gap-2">
            <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0" />
            <span>Inference Error: {liveError}</span>
          </div>
        )}

        {/* Primary View: 3D Topology + Side Intelligence Columns */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
          {/* Left Column (7 cols): Spatial 3D Topology + Timeline Scrubber */}
          <div className="lg:col-span-7 flex flex-col gap-5">
            {mode === 'SCENARIO_SIMULATION' ? (
              <NetworkTopology3D
                activePort={displayTelemetry.activePort}
                onSelectPort={(node) => setSelectedPortNode(node)}
                alertLevel={displayTelemetry.alertLevel}
                threatIntensity={displayTelemetry.intensity}
                isSimulated={displayTelemetry.isSimulated}
                reducedMotion={reducedMotion}
              />
            ) : (
              <section className="min-h-[280px] rounded-xl border border-cyan-500/30 bg-slate-900/70 p-6 flex flex-col justify-center gap-4">
                <div className="text-xs font-mono font-bold text-cyan-300">UPLOADED NETWORK-STATE WINDOW</div>
                <div className="text-3xl font-bold text-white">10 × 24</div>
                <div className="text-sm text-slate-300">Ten consecutive 30-second observations, each containing 24 flow-derived features. The model uses this five-minute history to estimate future attack-labelled states.</div>
                <div className="grid grid-cols-3 gap-2 text-xs"><div className="rounded-lg bg-slate-800 p-3"><div className="text-slate-400">Packets</div><div className="font-semibold text-white">{liveForecast?.current_state_summary?.total_packets?.toLocaleString(undefined, { maximumFractionDigits: 1 }) ?? '—'}</div></div><div className="rounded-lg bg-slate-800 p-3"><div className="text-slate-400">Bytes</div><div className="font-semibold text-white">{liveForecast?.current_state_summary?.total_bytes?.toLocaleString(undefined, { maximumFractionDigits: 1 }) ?? '—'}</div></div><div className="rounded-lg bg-slate-800 p-3"><div className="text-slate-400">Packets/sec</div><div className="font-semibold text-white">{liveForecast?.current_state_summary?.packet_rate?.toFixed(2) ?? '—'}</div></div></div>
              </section>
            )}

            {/* Progression Timeline underneath 3D canvas */}
            {mode === 'SCENARIO_SIMULATION' ? (
              <ProgressionTimeline
                steps={scenario.steps}
                currentStepIndex={currentStepIndex}
                onSelectStep={(idx) => {
                  setCurrentStepIndex(idx);
                  setIsPlaying(false);
                }}
                isPlaying={isPlaying}
                onTogglePlay={() => setIsPlaying((p) => !p)}
                playbackSpeed={playbackSpeed}
                onChangeSpeed={setPlaybackSpeed}
                isOnsetDetected={displayTelemetry.isOnset}
              />
            ) : (
              <div className="p-4 rounded-xl border border-cyber-border bg-cyber-card/70 font-mono text-xs flex items-center justify-between text-cyber-muted">
                <span className="flex items-center gap-2">
                  <Activity className="w-4 h-4 text-cyber-cyan" />
                  <span>FORECAST FROM UPLOADED FILE — STATIC FIVE-MINUTE HISTORY</span>
                </span>
                <span className="text-cyber-cyan font-bold">DEVICE: {liveHealth?.device || 'PyTorch MPS'}</span>
              </div>
            )}
          </div>

          {/* Right Column (5 cols): Threat Intelligence Banner & Multi-Horizon Rollout */}
          <div className="lg:col-span-5 flex flex-col gap-5">
            <ThreatIntelligencePanel
              alertLevel={displayTelemetry.alertLevel}
              mitre={displayTelemetry.mitre}
              activePortNode={displayTelemetry.targetPortNode}
              expectedFpr="<= 5%"
              isSimulated={displayTelemetry.isSimulated}
            />

            <MultiHorizonForecasting
              horizons={displayTelemetry.horizons}
              thresholds={mode === 'LIVE_INTELLIGENCE' ? liveForecast?.thresholds_by_horizon : undefined}
              intensity={displayTelemetry.intensity}
              alertLevel={displayTelemetry.alertLevel}
              isSimulated={displayTelemetry.isSimulated}
            />
          </div>
        </div>

        {/* Lower Row: Explainability Panel & Node Telemetry Summary */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
          <div className="lg:col-span-7">
            <ExplainabilityPanel attributions={displayTelemetry.attributions} />
          </div>

          {/* Node Inspector is meaningful only for the illustrative scenario topology. */}
          {mode === 'SCENARIO_SIMULATION' && <div className="lg:col-span-5 p-4 sm:p-5 rounded-xl border border-cyber-border bg-cyber-card/70 backdrop-blur-md flex flex-col justify-between gap-4 font-mono">
            <div>
              <div className="flex items-center justify-between border-b border-cyber-border pb-2.5 mb-3">
                <span className="text-xs font-bold text-cyber-cyan flex items-center gap-2">
                  <Shield className="w-4 h-4" />
                  <span>TOPOLOGY SERVICE INSPECTOR</span>
                </span>
                <span className="text-[10px] px-2 py-0.5 rounded bg-cyber-surface border border-cyber-border text-slate-300">
                  {displayTelemetry.targetPortNode?.protocol || 'TCP'}
                </span>
              </div>

              <div className="text-base font-bold text-slate-100">
                PORT {displayTelemetry.targetPortNode?.port}: {displayTelemetry.targetPortNode?.name}
              </div>
              <div className="text-xs text-cyber-muted mb-2">{displayTelemetry.targetPortNode?.service}</div>
              <p className="text-xs text-slate-400 font-sans leading-relaxed">
                {displayTelemetry.targetPortNode?.description}
              </p>
            </div>

            <div className="p-3 rounded-lg border border-cyber-border/80 bg-cyber-surface/60 flex items-center justify-between text-xs">
              <span className="text-cyber-muted">THREAT DISPERSAL:</span>
              <span className={`font-bold ${
                displayTelemetry.alertLevel === 'CRITICAL' ? 'text-red-400' : 'text-cyber-cyan'
              }`}>
                {displayTelemetry.alertLevel === 'CRITICAL' ? 'PORT SATURATION / BURST' : 'NOMINAL RESOLUTION'}
              </span>
            </div>
          </div>}
        </div>
      </main>

      {/* Footer */}
      <footer className="border-t border-cyber-border bg-cyber-surface/70 px-4 py-3 sm:px-6 text-center text-xs font-mono text-cyber-muted flex flex-wrap items-center justify-between gap-2">
        <span>SENTINELGRAPH // TEMPORAL NETWORK ATTACK PROGRESSION FORECASTING SYSTEM</span>
        <span>CIC-IDS2018 RESEARCH PROTOCOL // APPLE SILICON MPS</span>
      </footer>

      {/* Model Benchmark Matrix Modal Drawer */}
      <ModelBenchmarkDrawer
        isOpen={isBenchmarksOpen}
        onClose={() => setIsBenchmarksOpen(false)}
      />
    </div>
  );
}
