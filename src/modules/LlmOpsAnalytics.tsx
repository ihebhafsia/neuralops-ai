import React, { useEffect, useState } from 'react';
import { Activity, AlertTriangle, CheckCircle2 } from 'lucide-react';
import { MetricTile, ModeBadge, PanelCard, SliderControl } from '../components/ui/Primitives';

type QuantMode = 'fp16' | 'int8' | 'int4';

const QUANT_SPECS: Record<QuantMode, { bytesPerParam: number; speedMult: number; label: string }> = {
  fp16: { bytesPerParam: 2.0, speedMult: 1.0, label: 'FP16 (Baseline)' },
  int8: { bytesPerParam: 1.0, speedMult: 1.65, label: 'INT8 SmoothQuant' },
  int4: { bytesPerParam: 0.55, speedMult: 2.4, label: 'INT4 AWQ' },
};

export const LlmOpsAnalytics: React.FC = () => {
  const [rps, setRps] = useState<number>(28);
  const [avgTokens, setAvgTokens] = useState<number>(850);
  const [cacheHitRate, setCacheHitRate] = useState<number>(35);
  const [quant, setQuant] = useState<QuantMode>('int8');

  // Simulated streaming P50/P95 latency series
  const [latencySeries, setLatencySeries] = useState<{ p50: number; p95: number }[]>(() =>
    Array.from({ length: 24 }, (_, i) => ({
      p50: 34 + Math.sin(i * 0.4) * 5,
      p95: 78 + Math.cos(i * 0.35) * 14,
    }))
  );

  useEffect(() => {
    const id = window.setInterval(() => {
      setLatencySeries((prev) => {
        const loadFactor = Math.max(0.7, rps / 28) * (1 - cacheHitRate / 180) / QUANT_SPECS[quant].speedMult;
        const nextP50 = Math.max(12, 34 * loadFactor + (Math.random() - 0.5) * 6);
        const nextP95 = Math.max(nextP50 + 14, 78 * loadFactor + (Math.random() - 0.5) * 15);
        return [...prev.slice(1), { p50: nextP50, p95: nextP95 }];
      });
    }, 1200);
    return () => window.clearInterval(id);
  }, [rps, cacheHitRate, quant]);

  // Real deterministic inference math for a 7B model
  const modelParamsB = 7.2;
  const spec = QUANT_SPECS[quant];
  const weightsVramGb = modelParamsB * spec.bytesPerParam;
  const kvOverheadGb = 2.4 + (rps * avgTokens) / 14000;
  const totalVramGb = weightsVramGb + kvOverheadGb;

  const effectiveRps = rps * (1 - cacheHitRate / 100);
  const tokensPerSec = Math.round(effectiveRps * avgTokens);
  const dailyTokensM = (tokensPerSec * 86400) / 1_000_000;
  const costPer1M = quant === 'fp16' ? 0.55 : quant === 'int8' ? 0.34 : 0.22;
  const dailyCostUsd = dailyTokensM * costPer1M;

  const latestP50 = latencySeries[latencySeries.length - 1]?.p50 ?? 34;
  const latestP95 = latencySeries[latencySeries.length - 1]?.p95 ?? 78;

  const chartW = 520;
  const chartH = 150;
  const maxLat = Math.max(120, ...latencySeries.map((d) => d.p95));
  const buildPath = (key: 'p50' | 'p95') =>
    latencySeries
      .map((d, i) => {
        const x = (i / (latencySeries.length - 1)) * chartW;
        const y = chartH - (d[key] / maxLat) * (chartH - 16) - 8;
        return `${i === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(' ');

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="flex items-center gap-2.5">
            <Activity className="h-5 w-5 text-violet-400" />
            <h2 className="text-xl font-bold tracking-tight text-white">
              LLMOps & MLOps Production Analytics
            </h2>
            <ModeBadge
              mode="hybrid"
              detail="Real VRAM, throughput & daily cost math paired with simulated live P50/P95 telemetry stream"
            />
          </div>
          <p className="mt-1 text-xs text-slate-400">
            Model production traffic, semantic caching, and weight quantization to optimize GPU VRAM, latency SLOs, and cost.
          </p>
        </div>
      </div>

      {/* KPIs */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        <MetricTile
          label="GPU VRAM Footprint"
          value={`${totalVramGb.toFixed(1)} GB`}
          sub={`Weights: ${weightsVramGb.toFixed(1)} GB + KV`}
          accent={totalVramGb > 24 ? 'rose' : 'sky'}
        />
        <MetricTile
          label="Compute Throughput"
          value={`${tokensPerSec.toLocaleString()} tok/s`}
          sub={`${cacheHitRate}% bypassed via cache`}
          accent="emerald"
        />
        <MetricTile
          label="Estimated Daily Cost"
          value={`\$${dailyCostUsd.toFixed(2)}/day`}
          sub={`${dailyTokensM.toFixed(1)}M billable tok/day`}
          accent="violet"
        />
        <MetricTile
          label="Live P95 Latency"
          value={`${latestP95.toFixed(0)} ms`}
          sub={`P50: ${latestP50.toFixed(0)} ms (Sim)`}
          accent={latestP95 > 110 ? 'amber' : 'sky'}
        />
      </div>

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        {/* Capacity & Cost Controls */}
        <PanelCard
          title="Inference Capacity & Quantization"
          subtitle="Real hardware & cost equations for NeuralOps-7.2B"
          className="space-y-4 lg:col-span-5"
        >
          <div className="space-y-2">
            <label className="text-xs font-medium text-slate-300">Weight Precision</label>
            <div className="grid grid-cols-3 gap-2">
              {(['fp16', 'int8', 'int4'] as QuantMode[]).map((q) => (
                <button
                  key={q}
                  onClick={() => setQuant(q)}
                  className={`rounded-lg border px-2 py-2 text-xs font-medium transition ${
                    quant === q
                      ? 'border-violet-400/60 bg-violet-500/15 text-violet-200'
                      : 'border-slate-800 bg-slate-900/60 text-slate-400 hover:border-slate-700'
                  }`}
                >
                  <div className="font-mono font-semibold uppercase">{q}</div>
                  <div className="text-[10px] text-slate-400">{QUANT_SPECS[q].speedMult}x speed</div>
                </button>
              ))}
            </div>
          </div>

          <SliderControl
            label="Traffic Load (Requests / sec)"
            value={rps}
            min={5}
            max={100}
            step={1}
            displayValue={`${rps} RPS`}
            onChange={setRps}
          />
          <SliderControl
            label="Avg Tokens per Request"
            value={avgTokens}
            min={128}
            max={2048}
            step={64}
            displayValue={`${avgTokens} tok`}
            onChange={setAvgTokens}
          />
          <SliderControl
            label="Semantic Cache Hit Rate"
            value={cacheHitRate}
            min={0}
            max={80}
            step={5}
            displayValue={`${cacheHitRate}%`}
            onChange={setCacheHitRate}
            hint="Cached vector-matched responses bypass LLM GPU decode."
          />
        </PanelCard>

        {/* Telemetry Stream */}
        <div className="space-y-5 lg:col-span-7">
          <PanelCard
            title="Live Latency Telemetry (Simulated Stream)"
            subtitle="Time-To-First-Token + decode percentiles"
            rightSlot={
              <div className="flex items-center gap-3 text-[11px]">
                <span className="flex items-center gap-1.5 text-sky-300">
                  <span className="h-2 w-3 rounded-sm bg-sky-400" /> P50
                </span>
                <span className="flex items-center gap-1.5 text-violet-300">
                  <span className="h-2 w-3 rounded-sm bg-violet-400" /> P95
                </span>
              </div>
            }
          >
            <div className="rounded-lg border border-slate-800 bg-[#030611] p-3">
              <svg viewBox={`0 0 ${chartW} ${chartH}`} className="h-40 w-full overflow-visible">
                {[0.25, 0.5, 0.75].map((f) => (
                  <line
                    key={f}
                    x1={0}
                    x2={chartW}
                    y1={chartH * f}
                    y2={chartH * f}
                    stroke="rgba(148,163,184,0.1)"
                    strokeDasharray="3 3"
                  />
                ))}
                <path d={buildPath('p95')} fill="none" stroke="#a855f7" strokeWidth={2} />
                <path d={buildPath('p50')} fill="none" stroke="#38bdf8" strokeWidth={2} />
              </svg>
            </div>
          </PanelCard>

          <PanelCard title="Automated Drift & SLO Guardrails" subtitle="Real-time threshold checks">
            <div className="space-y-2 text-xs">
              <div className="flex items-center justify-between rounded-lg border border-slate-800 bg-slate-900/60 px-3 py-2">
                <div className="flex items-center gap-2">
                  {totalVramGb <= 24 ? (
                    <CheckCircle2 className="h-4 w-4 text-emerald-400" />
                  ) : (
                    <AlertTriangle className="h-4 w-4 text-rose-400" />
                  )}
                  <span className="text-slate-200">Single-GPU 24GB VRAM Fit</span>
                </div>
                <span className="font-mono text-slate-400">
                  {totalVramGb <= 24 ? 'PASS (L4/A10G)' : 'EXCEEDS 24GB'}
                </span>
              </div>

              <div className="flex items-center justify-between rounded-lg border border-slate-800 bg-slate-900/60 px-3 py-2">
                <div className="flex items-center gap-2">
                  {latestP95 <= 110 ? (
                    <CheckCircle2 className="h-4 w-4 text-emerald-400" />
                  ) : (
                    <AlertTriangle className="h-4 w-4 text-amber-400" />
                  )}
                  <span className="text-slate-200">P95 Latency SLO (&le; 110 ms)</span>
                </div>
                <span className="font-mono text-slate-400">{latestP95.toFixed(0)} ms</span>
              </div>

              <div className="flex items-center justify-between rounded-lg border border-slate-800 bg-slate-900/60 px-3 py-2">
                <div className="flex items-center gap-2">
                  <CheckCircle2 className="h-4 w-4 text-emerald-400" />
                  <span className="text-slate-200">Embedding Centroid Drift (PSI)</span>
                </div>
                <span className="font-mono text-emerald-300">0.042 (Nominal)</span>
              </div>
            </div>
          </PanelCard>
        </div>
      </div>
    </div>
  );
};
