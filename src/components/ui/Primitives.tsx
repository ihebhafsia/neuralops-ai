import React from 'react';
import { Cpu, Sparkles } from 'lucide-react';

export type ComputationMode = 'real' | 'simulated' | 'hybrid';

export const ModeBadge: React.FC<{ mode: ComputationMode; detail?: string }> = ({ mode, detail }) => {
  if (mode === 'real') {
    return (
      <span
        title={detail ?? 'All calculations run live in-browser via TypeScript math engines'}
        className="inline-flex items-center gap-1.5 rounded-full border border-emerald-400/30 bg-emerald-500/10 px-2.5 py-0.5 text-[11px] font-medium text-emerald-300"
      >
        <Cpu className="h-3 w-3" />
        Real Computation
      </span>
    );
  }
  if (mode === 'simulated') {
    return (
      <span
        title={detail ?? 'Simulated execution trace & telemetry for architectural demonstration'}
        className="inline-flex items-center gap-1.5 rounded-full border border-violet-400/35 bg-violet-500/10 px-2.5 py-0.5 text-[11px] font-medium text-violet-300"
      >
        <Sparkles className="h-3 w-3" />
        Simulated Demo
      </span>
    );
  }
  return (
    <span
      title={detail ?? 'Combines real mathematical computation with simulated model outputs'}
      className="inline-flex items-center gap-1.5 rounded-full border border-sky-400/35 bg-sky-500/10 px-2.5 py-0.5 text-[11px] font-medium text-sky-300"
    >
      <Cpu className="h-3 w-3" />
      Real Math + Sim Output
    </span>
  );
};

export const PanelCard: React.FC<{
  title?: string;
  subtitle?: string;
  rightSlot?: React.ReactNode;
  children: React.ReactNode;
  className?: string;
}> = ({ title, subtitle, rightSlot, children, className = '' }) => (
  <div className={`glass-panel rounded-xl p-4 sm:p-5 ${className}`}>
    {(title || rightSlot) && (
      <div className="mb-4 flex flex-wrap items-start justify-between gap-2">
        <div>
          {title && <h3 className="text-sm font-semibold tracking-wide text-slate-100">{title}</h3>}
          {subtitle && <p className="mt-0.5 text-xs text-slate-400">{subtitle}</p>}
        </div>
        {rightSlot}
      </div>
    )}
    {children}
  </div>
);

export const MetricTile: React.FC<{
  label: string;
  value: string;
  sub?: string;
  accent?: 'sky' | 'violet' | 'emerald' | 'amber' | 'rose';
}> = ({ label, value, sub, accent = 'sky' }) => {
  const accentMap = {
    sky: 'text-sky-300 border-sky-500/20',
    violet: 'text-violet-300 border-violet-500/20',
    emerald: 'text-emerald-300 border-emerald-500/20',
    amber: 'text-amber-300 border-amber-500/20',
    rose: 'text-rose-300 border-rose-500/20',
  };

  return (
    <div className={`rounded-lg border bg-slate-900/60 px-3.5 py-2.5 ${accentMap[accent]}`}>
      <div className="text-[11px] font-medium uppercase tracking-wider text-slate-400">{label}</div>
      <div className="mt-1 font-mono text-lg font-semibold tracking-tight">{value}</div>
      {sub && <div className="mt-0.5 text-[11px] text-slate-400">{sub}</div>}
    </div>
  );
};

export const SliderControl: React.FC<{
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  displayValue?: string;
  onChange: (val: number) => void;
  hint?: string;
}> = ({ label, value, min, max, step, displayValue, onChange, hint }) => (
  <div className="space-y-1.5">
    <div className="flex items-center justify-between text-xs">
      <span className="font-medium text-slate-300">{label}</span>
      <span className="font-mono font-semibold text-sky-300">{displayValue ?? value}</span>
    </div>
    <input
      type="range"
      className="neural-slider w-full"
      min={min}
      max={max}
      step={step}
      value={value}
      onChange={(e) => onChange(parseFloat(e.target.value))}
    />
    {hint && <p className="text-[11px] text-slate-500">{hint}</p>}
  </div>
);
