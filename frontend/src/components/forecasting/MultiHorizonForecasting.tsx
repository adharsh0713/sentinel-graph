import React from 'react';
import { ForecastHorizons, ForecastThresholds, AlertLevel } from '../../types';
import { Clock, TrendingUp } from 'lucide-react';

interface MultiHorizonForecastingProps {
  horizons: ForecastHorizons;
  thresholds?: ForecastThresholds;
  intensity: number;
  alertLevel: AlertLevel;
  isSimulated?: boolean;
}

const HORIZONS = [
  { label: '30 seconds', key: '30s_ahead' as const },
  { label: '60 seconds', key: '60s_ahead' as const },
  { label: '120 seconds', key: '120s_ahead' as const },
  { label: '300 seconds', key: '300s_ahead' as const },
];

export default function MultiHorizonForecasting({
  horizons, thresholds, intensity, alertLevel, isSimulated = false,
}: MultiHorizonForecastingProps) {
  const colorFor = (probability: number, threshold: number) => {
    if (probability >= Math.max(0.85, threshold)) return 'from-red-500 to-rose-600';
    if (probability >= threshold) return 'from-amber-400 to-orange-500';
    return 'from-cyan-400 to-blue-500';
  };

  return (
    <section className="p-4 sm:p-5 rounded-xl border border-cyber-border bg-cyber-card/70 backdrop-blur-md flex flex-col gap-5">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-cyber-border pb-3">
        <div className="flex items-center gap-2">
          <Clock className="w-4 h-4 text-cyber-cyan" />
          <h2 className="text-sm font-bold tracking-wider text-slate-100 uppercase font-mono">FUTURE ATTACK RISK</h2>
        </div>
        <span className="text-[10px] font-mono text-cyber-muted">
          {isSimulated ? 'ILLUSTRATIVE SCENARIO' : 'TRAINED LSTM • VALIDATION-CALIBRATED THRESHOLDS'}
        </span>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 gap-3.5">
        {HORIZONS.map(({ label, key }) => {
          const probability = horizons[key] ?? 0;
          const threshold = thresholds?.[key] ?? 0.35;
          const pct = Math.min(Math.max(probability * 100, 0), 100);
          const thresholdPct = Math.min(Math.max(threshold * 100, 0), 100);
          const flagged = probability >= threshold;
          return (
            <div key={key} className="p-3 rounded-lg border border-cyber-border bg-cyber-surface/60 flex flex-col gap-2">
              <div className="flex items-center justify-between gap-2 text-xs font-mono">
                <span className="text-cyber-muted">{label} ahead</span>
                <span className={`font-bold ${flagged ? 'text-amber-300' : 'text-cyan-300'}`}>{pct.toFixed(1)}%</span>
              </div>
              <div className="relative w-full h-3 rounded-full bg-slate-900 border border-cyber-border overflow-hidden">
                <div className={`h-full rounded-full bg-gradient-to-r transition-all duration-500 ${colorFor(probability, threshold)}`} style={{ width: `${pct}%` }} />
                <div className="absolute top-0 bottom-0 w-[2px] bg-white" style={{ left: `${thresholdPct}%` }} title={`Calibrated threshold ${(threshold * 100).toFixed(1)}%`} />
              </div>
              <div className="flex items-center justify-between gap-2 text-[10px] font-mono text-cyber-muted">
                <span>Threshold: {(threshold * 100).toFixed(1)}%</span>
                <span className={flagged ? 'text-amber-300 font-bold' : 'text-emerald-300'}>{flagged ? 'ABOVE THRESHOLD' : 'BELOW THRESHOLD'}</span>
              </div>
            </div>
          );
        })}
      </div>

      <div className="p-3.5 rounded-lg border border-cyber-border/80 bg-cyber-surface/80">
        <div className="flex items-center justify-between text-xs mb-2">
          <span className="text-cyber-muted flex items-center gap-1.5"><TrendingUp className="w-3.5 h-3.5 text-cyber-violet" /> Predicted attack intensity (next 30-second state)</span>
          <span className="font-bold text-cyber-violet text-sm">{(intensity * 100).toFixed(1)}%</span>
        </div>
        <div className="w-full h-2.5 rounded-full bg-slate-900 border border-cyber-border overflow-hidden">
          <div className="h-full rounded-full bg-gradient-to-r from-blue-500 via-cyber-violet to-rose-500 transition-all duration-500" style={{ width: `${Math.min(Math.max(intensity * 100, 0), 100)}%` }} />
        </div>
        <p className="text-[10px] text-cyber-muted mt-2">Estimated fraction of flows labelled as attacks in the future state. This is a regression estimate, not the probability of an attack.</p>
      </div>
    </section>
  );
}
