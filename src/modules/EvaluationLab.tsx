import React, { useMemo, useState } from 'react';
import { BarChart3 } from 'lucide-react';
import {
  EVAL_MODELS,
  evaluateClassifier,
  type EvalModelId,
} from '../engine/evaluation';
import { MetricTile, ModeBadge, PanelCard, SliderControl } from '../components/ui/Primitives';

export const EvaluationLab: React.FC = () => {
  const [selectedModelId, setSelectedModelId] = useState<EvalModelId>('neuralops-7b-ft');
  const [threshold, setThreshold] = useState<number>(0.5);

  const selectedModel = useMemo(
    () => EVAL_MODELS.find((m) => m.id === selectedModelId) ?? EVAL_MODELS[0],
    [selectedModelId]
  );

  const metrics = useMemo(
    () => evaluateClassifier(selectedModel.samples, threshold),
    [selectedModel, threshold]
  );

  const comparison = useMemo(
    () =>
      EVAL_MODELS.map((m) => ({
        model: m,
        eval: evaluateClassifier(m.samples, threshold),
      })),
    [threshold]
  );

  const total =
    metrics.counts.tp + metrics.counts.fp + metrics.counts.fn + metrics.counts.tn;

  // ROC Curve SVG coordinates
  const svgSize = 220;
  const pad = 22;
  const plotSize = svgSize - pad * 2;
  const toSvg = (x: number, y: number) => ({
    sx: pad + x * plotSize,
    sy: pad + (1 - y) * plotSize,
  });

  const rocPath = metrics.rocCurve
    .map((pt, i) => {
      const { sx, sy } = toSvg(pt.fpr, pt.tpr);
      return `${i === 0 ? 'M' : 'L'}${sx.toFixed(1)},${sy.toFixed(1)}`;
    })
    .join(' ');

  const currentFpr =
    metrics.counts.fp + metrics.counts.tn > 0
      ? metrics.counts.fp / (metrics.counts.fp + metrics.counts.tn)
      : 0;
  const currentTpr = metrics.recall;
  const opPoint = toSvg(currentFpr, currentTpr);

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="flex items-center gap-2.5">
            <BarChart3 className="h-5 w-5 text-sky-400" />
            <h2 className="text-xl font-bold tracking-tight text-white">
              Model Evaluation & Confusion Matrix Lab
            </h2>
            <ModeBadge
              mode="real"
              detail="Exact TP/FP/FN/TN, Precision, Recall, F1, MCC, and trapezoidal ROC-AUC / PR-AUC computed across 160 test samples"
            />
          </div>
          <p className="mt-1 text-xs text-slate-400">
            Sweep the decision threshold τ and compare fine-tuned, distilled, and zero-shot models across operating points.
          </p>
        </div>
      </div>

      {/* KPIs */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
        <MetricTile
          label="F1-Score"
          value={(metrics.f1 * 100).toFixed(1) + '%'}
          sub="Harmonic mean P & R"
          accent="sky"
        />
        <MetricTile
          label="Precision"
          value={(metrics.precision * 100).toFixed(1) + '%'}
          sub="TP / (TP + FP)"
          accent="violet"
        />
        <MetricTile
          label="Recall (TPR)"
          value={(metrics.recall * 100).toFixed(1) + '%'}
          sub="TP / (TP + FN)"
          accent="emerald"
        />
        <MetricTile
          label="ROC-AUC"
          value={metrics.rocAuc.toFixed(3)}
          sub={`PR-AUC: ${metrics.prAuc.toFixed(3)}`}
          accent="amber"
        />
        <MetricTile
          label="MCC"
          value={metrics.mcc.toFixed(3)}
          sub={`Acc: ${(metrics.accuracy * 100).toFixed(1)}%`}
          accent="sky"
        />
      </div>

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        {/* Controls & Confusion Matrix */}
        <PanelCard
          title="Confusion Matrix & Operating Threshold"
          subtitle="Adjust τ to trade off False Positives vs False Negatives"
          className="space-y-4 lg:col-span-6"
        >
          <div className="grid grid-cols-3 gap-2">
            {EVAL_MODELS.map((m) => (
              <button
                key={m.id}
                onClick={() => setSelectedModelId(m.id)}
                className={`rounded-lg border px-2.5 py-2 text-left text-xs transition ${
                  selectedModelId === m.id
                    ? 'border-sky-400/60 bg-sky-500/15 text-sky-100'
                    : 'border-slate-800 bg-slate-900/60 text-slate-400 hover:border-slate-700'
                }`}
              >
                <div className="font-semibold">{m.name}</div>
                <div className="text-[10px] text-slate-400">{m.params}</div>
              </button>
            ))}
          </div>

          <SliderControl
            label="Decision Threshold (τ)"
            value={threshold}
            min={0.05}
            max={0.95}
            step={0.05}
            displayValue={threshold.toFixed(2)}
            onChange={setThreshold}
            hint="Predict Positive if P(y=1 | x) ≥ τ"
          />

          {/* 2x2 Confusion Matrix Heatmap */}
          <div className="pt-1">
            <div className="mb-2 grid grid-cols-3 text-center text-[11px] font-medium text-slate-400">
              <div />
              <div>Predicted: Positive</div>
              <div>Predicted: Negative</div>
            </div>
            <div className="grid grid-cols-3 items-center gap-2">
              <div className="text-right pr-2 text-[11px] font-medium text-slate-400">
                Actual: Positive
              </div>
              <div className="rounded-lg border border-emerald-400/35 bg-emerald-500/15 p-3 text-center">
                <div className="text-[10px] font-semibold uppercase text-emerald-300">True Positive</div>
                <div className="mt-0.5 font-mono text-xl font-bold text-white">{metrics.counts.tp}</div>
                <div className="text-[10px] text-emerald-200/80">
                  {((metrics.counts.tp / total) * 100).toFixed(1)}%
                </div>
              </div>
              <div className="rounded-lg border border-rose-400/35 bg-rose-500/15 p-3 text-center">
                <div className="text-[10px] font-semibold uppercase text-rose-300">False Negative</div>
                <div className="mt-0.5 font-mono text-xl font-bold text-white">{metrics.counts.fn}</div>
                <div className="text-[10px] text-rose-200/80">
                  {((metrics.counts.fn / total) * 100).toFixed(1)}%
                </div>
              </div>

              <div className="text-right pr-2 text-[11px] font-medium text-slate-400">
                Actual: Negative
              </div>
              <div className="rounded-lg border border-amber-400/35 bg-amber-500/15 p-3 text-center">
                <div className="text-[10px] font-semibold uppercase text-amber-300">False Positive</div>
                <div className="mt-0.5 font-mono text-xl font-bold text-white">{metrics.counts.fp}</div>
                <div className="text-[10px] text-amber-200/80">
                  {((metrics.counts.fp / total) * 100).toFixed(1)}%
                </div>
              </div>
              <div className="rounded-lg border border-sky-400/35 bg-sky-500/15 p-3 text-center">
                <div className="text-[10px] font-semibold uppercase text-sky-300">True Negative</div>
                <div className="mt-0.5 font-mono text-xl font-bold text-white">{metrics.counts.tn}</div>
                <div className="text-[10px] text-sky-200/80">
                  {((metrics.counts.tn / total) * 100).toFixed(1)}%
                </div>
              </div>
            </div>
          </div>
        </PanelCard>

        {/* ROC Curve & Model Comparison */}
        <div className="space-y-5 lg:col-span-6">
          <PanelCard
            title="ROC Curve & Operating Point"
            subtitle={`FPR=${currentFpr.toFixed(2)}, TPR=${currentTpr.toFixed(2)} at τ=${threshold.toFixed(2)}`}
          >
            <div className="flex flex-col items-center gap-4 sm:flex-row">
              <svg
                viewBox={`0 0 ${svgSize} ${svgSize}`}
                className="h-52 w-52 shrink-0 rounded-lg border border-slate-800 bg-[#030611]"
              >
                {/* Random baseline diagonal */}
                <line
                  x1={pad}
                  y1={pad + plotSize}
                  x2={pad + plotSize}
                  y2={pad}
                  stroke="rgba(148,163,184,0.3)"
                  strokeDasharray="4 3"
                />
                {/* Axes */}
                <rect
                  x={pad}
                  y={pad}
                  width={plotSize}
                  height={plotSize}
                  fill="none"
                  stroke="rgba(148,163,184,0.25)"
                />
                {/* ROC Path */}
                <path d={rocPath} fill="none" stroke="#38bdf8" strokeWidth={2.2} />
                {/* Current threshold operating point */}
                <circle cx={opPoint.sx} cy={opPoint.sy} r={6} fill="rgba(168,85,247,0.35)" />
                <circle
                  cx={opPoint.sx}
                  cy={opPoint.sy}
                  r={3.8}
                  fill="#a855f7"
                  stroke="#fff"
                  strokeWidth={1.5}
                />
                <text x={pad + plotSize / 2} y={svgSize - 5} textAnchor="middle" fill="#94a3b8" fontSize="9">
                  False Positive Rate
                </text>
                <text
                  x={10}
                  y={pad + plotSize / 2}
                  textAnchor="middle"
                  fill="#94a3b8"
                  fontSize="9"
                  transform={`rotate(-90 10 ${pad + plotSize / 2})`}
                >
                  True Positive Rate
                </text>
              </svg>

              <div className="w-full space-y-2.5 text-xs">
                <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-2.5">
                  <div className="text-[11px] text-slate-400">Specificity (TNR)</div>
                  <div className="font-mono text-base font-semibold text-sky-300">
                    {(metrics.specificity * 100).toFixed(1)}%
                  </div>
                </div>
                <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-2.5">
                  <div className="text-[11px] text-slate-400">PR-AUC</div>
                  <div className="font-mono text-base font-semibold text-violet-300">
                    {metrics.prAuc.toFixed(3)}
                  </div>
                </div>
                <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-2.5">
                  <div className="text-[11px] text-slate-400">Model Latency / Cost</div>
                  <div className="font-mono text-sm font-semibold text-emerald-300">
                    {selectedModel.latencyMs} ms • ${selectedModel.costPer1MTokens.toFixed(2)}/1M
                  </div>
                </div>
              </div>
            </div>
          </PanelCard>

          <PanelCard
            title="Cross-Model Benchmark Comparison"
            subtitle={`Evaluated at current threshold τ = ${threshold.toFixed(2)}`}
          >
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-800 text-[11px] text-slate-400">
                    <th className="pb-2 font-medium">Model</th>
                    <th className="pb-2 font-medium">F1</th>
                    <th className="pb-2 font-medium">ROC-AUC</th>
                    <th className="pb-2 font-medium">Latency</th>
                    <th className="pb-2 font-medium">$/1M tok</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60 font-mono">
                  {comparison.map(({ model, eval: ev }) => (
                    <tr
                      key={model.id}
                      onClick={() => setSelectedModelId(model.id)}
                      className={`cursor-pointer transition ${
                        model.id === selectedModelId ? 'bg-sky-500/10 text-white' : 'text-slate-300 hover:bg-slate-900/60'
                      }`}
                    >
                      <td className="py-2 font-sans font-semibold">{model.name}</td>
                      <td className="py-2 text-sky-300">{(ev.f1 * 100).toFixed(1)}%</td>
                      <td className="py-2 text-violet-300">{ev.rocAuc.toFixed(3)}</td>
                      <td className="py-2 text-emerald-300">{model.latencyMs} ms</td>
                      <td className="py-2 text-amber-300">${model.costPer1MTokens.toFixed(2)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </PanelCard>
        </div>
      </div>
    </div>
  );
};
