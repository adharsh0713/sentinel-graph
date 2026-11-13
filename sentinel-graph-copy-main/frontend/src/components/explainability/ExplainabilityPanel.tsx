import React from 'react';
import { BarChart2 } from 'lucide-react';
import { FeatureAttribution } from '../../types';

interface ExplainabilityPanelProps { attributions: FeatureAttribution[]; }

export default function ExplainabilityPanel({ attributions }: ExplainabilityPanelProps) {
  const values = attributions.map(a => Math.abs(a.attribution ?? a.delta));
  const maxValue = Math.max(...values, 1e-12);
  return (
    <section className="p-4 sm:p-5 rounded-xl border border-cyber-border bg-cyber-card/70 backdrop-blur-md flex flex-col gap-4">
      <div className="flex items-center justify-between border-b border-cyber-border pb-3">
        <div className="flex items-center gap-2"><BarChart2 className="w-4 h-4 text-cyber-cyan" /><h2 className="text-sm font-bold tracking-wider text-slate-100 uppercase font-mono">INPUT FEATURE CONTRIBUTIONS</h2></div>
        <span className="text-[10px] font-mono text-cyber-muted">GRADIENT × INPUT APPROXIMATION</span>
      </div>
      {attributions.length === 0 ? <p className="text-xs text-cyber-muted">Upload a prepared state CSV to calculate feature contributions.</p> : (
        <>
          <p className="text-xs text-slate-400">These values estimate which normalized input features most influence the 30-second risk logit. They are approximate model attributions, not causal explanations.</p>
          <div className="flex flex-col gap-3">{attributions.map((item, index) => {
            const value = Math.abs(item.attribution ?? item.delta);
            const width = Math.max(2, value / maxValue * 100);
            return <div key={`${item.feature}-${index}`} className="p-3 rounded-lg border border-cyber-border bg-cyber-surface/60 flex flex-col gap-2">
              <div className="flex items-center justify-between gap-3 text-xs"><span className="font-semibold text-slate-200">{index + 1}. {item.feature}</span><span className="font-mono text-cyber-cyan">{value.toExponential(2)}</span></div>
              <div className="w-full h-1.5 rounded-full bg-slate-900 border border-cyber-border overflow-hidden"><div className="h-full rounded-full bg-gradient-to-r from-cyber-cyan to-cyber-violet" style={{ width: `${width}%` }} /></div>
              <div className="text-[10px] text-cyber-muted">Last observed state value: {item.current_value.toLocaleString(undefined, { maximumFractionDigits: 4 })}</div>
            </div>;
          })}</div>
        </>
      )}
    </section>
  );
}
