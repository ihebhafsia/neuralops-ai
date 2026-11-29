import React, { useMemo, useState } from 'react';
import { Sparkles, Dices, RotateCcw } from 'lucide-react';
import {
  SAMPLING_PRESETS,
  computeSamplingDistribution,
  sampleFromDistribution,
} from '../engine/llmMath';
import { MetricTile, ModeBadge, PanelCard, SliderControl } from '../components/ui/Primitives';

export const GenerativeLab: React.FC = () => {
  const [presetId, setPresetId] = useState<string>(SAMPLING_PRESETS[0].id);
  const [temperature, setTemperature] = useState<number>(0.8);
  const [topK, setTopK] = useState<number>(6);
  const [topP, setTopP] = useState<number>(0.9);
  const [sampledTokens, setSampledTokens] = useState<{ token: string; prob: number }[]>([]);

  const preset = useMemo(
    () => SAMPLING_PRESETS.find((p) => p.id === presetId) ?? SAMPLING_PRESETS[0],
    [presetId]
  );

  const analysis = useMemo(
    () => computeSamplingDistribution(preset.candidates, temperature, topK, topP),
    [preset, temperature, topK, topP]
  );

  const handleSample = () => {
    const chosen = sampleFromDistribution(analysis.tokens);
    setSampledTokens((prev) => [...prev.slice(-7), { token: chosen.token, prob: chosen.renormalizedProb }]);
  };

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="flex items-center gap-2.5">
            <Sparkles className="h-5 w-5 text-violet-400" />
            <h2 className="text-xl font-bold tracking-tight text-white">
              Generative AI & LLM Decoding Lab
            </h2>
            <ModeBadge
              mode="hybrid"
              detail="Real Softmax, Temperature scaling, Top-K/Top-P nucleus filtering, Shannon Entropy & Perplexity on simulated LLM logits"
            />
          </div>
          <p className="mt-1 text-xs text-slate-400">
            Inspect how decoding hyperparameters reshape next-token logit distributions, entropy, and sampling diversity.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <button
            onClick={handleSample}
            className="inline-flex items-center gap-1.5 rounded-lg bg-gradient-to-r from-violet-500 to-sky-500 px-3.5 py-2 text-xs font-semibold text-white shadow-lg shadow-violet-500/20 transition hover:brightness-110"
          >
            <Dices className="h-3.5 w-3.5" />
            Sample Next Token
          </button>
          <button
            onClick={() => setSampledTokens([])}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800/80 px-3 py-2 text-xs font-medium text-slate-200 transition hover:border-sky-500/40"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            Clear
          </button>
        </div>
      </div>

      {/* KPIs */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        <MetricTile
          label="Shannon Entropy H(P)"
          value={`${analysis.entropyBits.toFixed(3)} bits`}
          sub="-Σ p log₂(p)"
          accent="sky"
        />
        <MetricTile
          label="Perplexity (2^H)"
          value={analysis.perplexity.toFixed(2)}
          sub="Effective branching factor"
          accent="violet"
        />
        <MetricTile
          label="Active Nucleus"
          value={`${analysis.activeCount} / ${analysis.tokens.length}`}
          sub={`Top-K=${topK}, Top-P=${topP.toFixed(2)}`}
          accent="emerald"
        />
        <MetricTile
          label="Top-1 Probability"
          value={`${((analysis.tokens[0]?.renormalizedProb ?? 0) * 100).toFixed(1)}%`}
          sub={`Token: "${analysis.tokens[0]?.token ?? ''}"`}
          accent="amber"
        />
      </div>

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        {/* Controls */}
        <PanelCard
          title="Decoding Hyperparameters"
          subtitle="Adjust sampling temperature & truncation"
          className="space-y-4 lg:col-span-4"
        >
          <div className="space-y-2">
            <label className="text-xs font-medium text-slate-300">Prompt Context</label>
            <div className="space-y-1.5">
              {SAMPLING_PRESETS.map((p) => (
                <button
                  key={p.id}
                  onClick={() => {
                    setPresetId(p.id);
                    setSampledTokens([]);
                  }}
                  className={`w-full rounded-lg border px-3 py-2 text-left text-xs transition ${
                    presetId === p.id
                      ? 'border-sky-400/60 bg-sky-500/15 text-sky-100'
                      : 'border-slate-800 bg-slate-900/60 text-slate-400 hover:border-slate-700'
                  }`}
                >
                  <div className="font-semibold">{p.title}</div>
                  <div className="mt-0.5 truncate text-[11px] text-slate-400">{p.prompt}</div>
                </button>
              ))}
            </div>
          </div>

          <SliderControl
            label="Temperature (T)"
            value={temperature}
            min={0.1}
            max={2.0}
            step={0.05}
            displayValue={temperature.toFixed(2)}
            onChange={setTemperature}
            hint="P_i = exp(z_i / T) / Σ exp(z_j / T). Low T sharpens; high T flattens."
          />

          <SliderControl
            label="Top-K Cutoff"
            value={topK}
            min={1}
            max={10}
            step={1}
            displayValue={String(topK)}
            onChange={setTopK}
            hint="Retains only the K highest-probability candidate tokens."
          />

          <SliderControl
            label="Top-P (Nucleus)"
            value={topP}
            min={0.15}
            max={1.0}
            step={0.05}
            displayValue={topP.toFixed(2)}
            onChange={setTopP}
            hint="Smallest token set whose cumulative probability ≥ P."
          />
        </PanelCard>

        {/* Probability Visualization */}
        <div className="space-y-5 lg:col-span-8">
          <PanelCard
            title="Live Prompt & Sampled Continuation"
            subtitle="Tokens are sampled directly from the renormalized active distribution"
          >
            <div className="rounded-lg border border-slate-800 bg-slate-950/80 p-4 font-mono text-sm leading-relaxed">
              <span className="text-slate-300">{preset.prompt} </span>
              {sampledTokens.length === 0 ? (
                <span className="inline-block animate-pulse rounded bg-sky-500/20 px-2 py-0.5 text-xs text-sky-300">
                  [click &quot;Sample Next Token&quot;]
                </span>
              ) : (
                sampledTokens.map((s, idx) => (
                  <span
                    key={idx}
                    title={`Sampled with P=${(s.prob * 100).toFixed(1)}%`}
                    className="mr-1.5 inline-block rounded border border-violet-400/40 bg-violet-500/20 px-1.5 py-0.5 text-violet-200"
                  >
                    {s.token}
                  </span>
                ))
              )}
            </div>
          </PanelCard>

          <PanelCard
            title="Next-Token Probability Distribution"
            subtitle="Scaled logits z_i / T → Softmax → Top-K & Top-P renormalization"
          >
            <div className="space-y-2.5">
              {analysis.tokens.map((t, idx) => {
                const pct = t.prob * 100;
                const renormPct = t.renormalizedProb * 100;
                return (
                  <div
                    key={t.token}
                    className={`rounded-lg border px-3 py-2 transition ${
                      t.active
                        ? 'border-sky-500/25 bg-slate-900/75'
                        : 'border-slate-800/70 bg-slate-950/40 opacity-45'
                    }`}
                  >
                    <div className="mb-1.5 flex items-center justify-between text-xs">
                      <div className="flex items-center gap-2">
                        <span className="font-mono text-[11px] text-slate-500">#{idx + 1}</span>
                        <span className="font-mono font-semibold text-slate-100">{t.token}</span>
                        {!t.active && (
                          <span className="rounded bg-rose-500/15 px-1.5 py-0.5 text-[10px] text-rose-300">
                            {!t.keptByTopK ? 'Pruned by Top-K' : 'Pruned by Top-P'}
                          </span>
                        )}
                      </div>
                      <div className="flex items-center gap-3 font-mono text-[11px]">
                        <span className="text-slate-400">z={t.rawLogit.toFixed(1)}</span>
                        <span className="text-slate-400">z/T={t.scaledLogit.toFixed(2)}</span>
                        <span className="text-sky-300">P={pct.toFixed(1)}%</span>
                        {t.active && (
                          <span className="font-semibold text-emerald-300">
                            P′={renormPct.toFixed(1)}%
                          </span>
                        )}
                      </div>
                    </div>
                    <div className="h-2 w-full overflow-hidden rounded-full bg-slate-800/90">
                      <div
                        className={`h-full rounded-full transition-all duration-300 ${
                          t.active
                            ? 'bg-gradient-to-r from-sky-400 to-violet-500'
                            : 'bg-slate-600'
                        }`}
                        style={{ width: `${Math.max(1.5, t.active ? renormPct : pct)}%` }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          </PanelCard>
        </div>
      </div>
    </div>
  );
};
