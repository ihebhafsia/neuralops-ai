import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Play, Pause, RotateCcw, StepForward, Network } from 'lucide-react';
import {
  MLPNetwork,
  generateDataset,
  type ActivationType,
  type DatasetType,
  type TrainingMetrics,
} from '../engine/neuralNet';
import { MetricTile, ModeBadge, PanelCard, SliderControl } from '../components/ui/Primitives';

const ARCH_PRESETS: { label: string; layers: number[] }[] = [
  { label: '2 → 4 → 4 → 1', layers: [4, 4] },
  { label: '2 → 6 → 4 → 1', layers: [6, 4] },
  { label: '2 → 8 → 6 → 4 → 1', layers: [8, 6, 4] },
  { label: '2 → 6 → 6 → 1', layers: [6, 6] },
];

export const NeuralNetLab: React.FC = () => {
  const [dataset, setDataset] = useState<DatasetType>('spiral');
  const [activation, setActivation] = useState<ActivationType>('tanh');
  const [learningRate, setLearningRate] = useState<number>(0.12);
  const [archIdx, setArchIdx] = useState<number>(1);
  const [isRunning, setIsRunning] = useState<boolean>(true);
  const [history, setHistory] = useState<TrainingMetrics[]>([]);
  const [tick, setTick] = useState<number>(0);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const data = useMemo(() => generateDataset(dataset, 180), [dataset]);

  const netRef = useRef<MLPNetwork>(
    new MLPNetwork({
      hiddenLayers: ARCH_PRESETS[1].layers,
      activation: 'tanh',
      learningRate: 0.12,
    })
  );

  // Rebuild network when architecture or activation or dataset changes
  const resetNetwork = (newLayers = ARCH_PRESETS[archIdx].layers, newAct = activation, newLr = learningRate) => {
    netRef.current = new MLPNetwork({
      hiddenLayers: newLayers,
      activation: newAct,
      learningRate: newLr,
    });
    const initTrain = netRef.current.evaluate(data.train);
    const initVal = netRef.current.evaluate(data.val);
    setHistory([
      {
        epoch: 0,
        trainLoss: initTrain.loss,
        valLoss: initVal.loss,
        trainAcc: initTrain.acc,
        valAcc: initVal.acc,
      },
    ]);
    setTick((t) => t + 1);
  };

  useEffect(() => {
    resetNetwork(ARCH_PRESETS[archIdx].layers, activation, learningRate);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [dataset, activation, archIdx]);

  useEffect(() => {
    netRef.current.learningRate = learningRate;
  }, [learningRate]);

  // Training loop
  useEffect(() => {
    if (!isRunning) return;
    const id = window.setInterval(() => {
      let latest: TrainingMetrics | null = null;
      // 2 epochs per tick for smooth visual convergence
      for (let i = 0; i < 2; i++) {
        latest = netRef.current.trainEpoch(data.train, data.val);
      }
      if (latest) {
        setHistory((prev) => [...prev.slice(-140), latest!]);
        setTick((t) => t + 1);
      }
    }, 65);
    return () => window.clearInterval(id);
  }, [isRunning, data]);

  const handleStep = () => {
    setIsRunning(false);
    const m = netRef.current.trainEpoch(data.train, data.val);
    setHistory((prev) => [...prev.slice(-140), m]);
    setTick((t) => t + 1);
  };

  // Render 2D decision boundary on Canvas
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const w = canvas.width;
    const h = canvas.height;
    const grid = 48;
    const cellW = w / grid;
    const cellH = h / grid;
    const net = netRef.current;

    for (let gy = 0; gy < grid; gy++) {
      for (let gx = 0; gx < grid; gx++) {
        const xVal = ((gx + 0.5) / grid) * 2 - 1;
        const yVal = 1 - ((gy + 0.5) / grid) * 2;
        const prob = net.forward(xVal, yVal);

        // Interpolate between violet (#7c3aed) for class 0 and electric cyan (#0ea5e9) for class 1
        const r = Math.round(124 * (1 - prob) + 14 * prob);
        const g = Math.round(58 * (1 - prob) + 165 * prob);
        const b = Math.round(237 * (1 - prob) + 233 * prob);
        const alpha = 0.14 + Math.abs(prob - 0.5) * 0.52;

        ctx.fillStyle = `rgba(${r}, ${g}, ${b}, ${alpha.toFixed(3)})`;
        ctx.fillRect(gx * cellW, gy * cellH, Math.ceil(cellW), Math.ceil(cellH));
      }
    }

    // Subtle axis lines
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.14)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(w / 2, 0);
    ctx.lineTo(w / 2, h);
    ctx.moveTo(0, h / 2);
    ctx.lineTo(w, h / 2);
    ctx.stroke();

    // Draw data points
    const drawPts = (pts: typeof data.train, isVal: boolean) => {
      for (const pt of pts) {
        const px = ((pt.x + 1) / 2) * w;
        const py = ((1 - pt.y) / 2) * h;
        ctx.beginPath();
        ctx.arc(px, py, isVal ? 4.2 : 3.6, 0, Math.PI * 2);
        ctx.fillStyle = pt.label === 1 ? '#38bdf8' : '#a855f7';
        ctx.fill();
        ctx.lineWidth = isVal ? 1.5 : 1;
        ctx.strokeStyle = isVal ? '#f8fafc' : '#040712';
        ctx.stroke();
      }
    };

    drawPts(data.train, false);
    drawPts(data.val, true);
  }, [tick, data]);

  const latest = history[history.length - 1] ?? {
    epoch: 0,
    trainLoss: 0.693,
    valLoss: 0.693,
    trainAcc: 0.5,
    valAcc: 0.5,
  };

  // Prepare SVG network topology layout
  const net = netRef.current;
  const svgW = 420;
  const svgH = 260;
  const layerCount = net.layerSizes.length;
  const nodePositions = net.layerSizes.map((count, lIdx) => {
    const x = 44 + (lIdx / Math.max(1, layerCount - 1)) * (svgW - 88);
    const spacing = Math.min(34, (svgH - 44) / Math.max(1, count));
    const startY = svgH / 2 - ((count - 1) * spacing) / 2;
    return Array.from({ length: count }, (_, nIdx) => ({
      x,
      y: startY + nIdx * spacing,
    }));
  });

  // Loss curve SVG paths
  const chartW = 440;
  const chartH = 140;
  const maxLoss = Math.max(0.8, ...history.map((m) => Math.max(m.trainLoss, m.valLoss)));
  const buildPath = (accessor: (m: TrainingMetrics) => number, maxVal: number) => {
    if (history.length < 2) return '';
    return history
      .map((m, i) => {
        const x = (i / (history.length - 1)) * chartW;
        const y = chartH - (Math.min(maxVal, accessor(m)) / maxVal) * (chartH - 12) - 6;
        return `${i === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(' ');
  };

  return (
    <div className="space-y-5">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="flex items-center gap-2.5">
            <Network className="h-5 w-5 text-sky-400" />
            <h2 className="text-xl font-bold tracking-tight text-white">
              Neural Network & Backpropagation Lab
            </h2>
            <ModeBadge
              mode="real"
              detail="Live Multi-Layer Perceptron forward pass, BCE loss, and mini-batch gradient descent running in TypeScript"
            />
          </div>
          <p className="mt-1 text-xs text-slate-400">
            Modify architecture, activation, and learning rate to observe real-time weight updates and non-linear decision boundaries.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <button
            onClick={() => setIsRunning((r) => !r)}
            className="inline-flex items-center gap-1.5 rounded-lg bg-gradient-to-r from-sky-500 to-violet-600 px-3.5 py-2 text-xs font-semibold text-white shadow-lg shadow-sky-500/20 transition hover:brightness-110"
          >
            {isRunning ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
            {isRunning ? 'Pause' : 'Train'}
          </button>
          <button
            onClick={handleStep}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800/80 px-3 py-2 text-xs font-medium text-slate-200 transition hover:border-sky-500/40 hover:text-white"
          >
            <StepForward className="h-3.5 w-3.5" />
            +1 Epoch
          </button>
          <button
            onClick={() => resetNetwork()}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800/80 px-3 py-2 text-xs font-medium text-slate-200 transition hover:border-violet-500/40 hover:text-white"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            Reset
          </button>
        </div>
      </div>

      {/* KPI Row */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
        <MetricTile label="Epoch" value={String(latest.epoch)} sub="Mini-batch B=16" accent="sky" />
        <MetricTile
          label="Train Loss"
          value={latest.trainLoss.toFixed(4)}
          sub="Binary Cross-Entropy"
          accent="violet"
        />
        <MetricTile
          label="Val Loss"
          value={latest.valLoss.toFixed(4)}
          sub="20% holdout split"
          accent="amber"
        />
        <MetricTile
          label="Val Accuracy"
          value={`${(latest.valAcc * 100).toFixed(1)}%`}
          sub={`Train: ${(latest.trainAcc * 100).toFixed(1)}%`}
          accent="emerald"
        />
        <MetricTile
          label="Parameters"
          value={String(net.getParameterCount())}
          sub={`Act: ${activation.toUpperCase()}`}
          accent="sky"
        />
      </div>

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        {/* Controls Column */}
        <PanelCard
          title="Hyperparameters & Topology"
          subtitle="Changes re-initialize weights or tune SGD live"
          className="lg:col-span-4 space-y-4"
        >
          <div className="space-y-2">
            <label className="text-xs font-medium text-slate-300">2D Manifold Dataset</label>
            <div className="grid grid-cols-2 gap-2">
              {(['spiral', 'xor', 'circle', 'moons'] as DatasetType[]).map((d) => (
                <button
                  key={d}
                  onClick={() => setDataset(d)}
                  className={`rounded-lg border px-3 py-1.5 text-xs font-medium capitalize transition ${
                    dataset === d
                      ? 'border-sky-400/60 bg-sky-500/15 text-sky-200'
                      : 'border-slate-800 bg-slate-900/60 text-slate-400 hover:border-slate-700 hover:text-slate-200'
                  }`}
                >
                  {d}
                </button>
              ))}
            </div>
          </div>

          <div className="space-y-2">
            <label className="text-xs font-medium text-slate-300">Activation Function</label>
            <div className="grid grid-cols-3 gap-2">
              {(['tanh', 'relu', 'sigmoid'] as ActivationType[]).map((act) => (
                <button
                  key={act}
                  onClick={() => setActivation(act)}
                  className={`rounded-lg border px-2.5 py-1.5 font-mono text-xs transition ${
                    activation === act
                      ? 'border-violet-400/60 bg-violet-500/15 text-violet-200'
                      : 'border-slate-800 bg-slate-900/60 text-slate-400 hover:border-slate-700'
                  }`}
                >
                  {act}
                </button>
              ))}
            </div>
          </div>

          <div className="space-y-2">
            <label className="text-xs font-medium text-slate-300">Network Architecture</label>
            <div className="grid grid-cols-2 gap-2">
              {ARCH_PRESETS.map((p, idx) => (
                <button
                  key={p.label}
                  onClick={() => setArchIdx(idx)}
                  className={`rounded-lg border px-2 py-1.5 font-mono text-[11px] transition ${
                    archIdx === idx
                      ? 'border-sky-400/60 bg-sky-500/15 text-sky-200'
                      : 'border-slate-800 bg-slate-900/60 text-slate-400 hover:border-slate-700'
                  }`}
                >
                  {p.label}
                </button>
              ))}
            </div>
          </div>

          <SliderControl
            label="Learning Rate (η)"
            value={learningRate}
            min={0.01}
            max={0.4}
            step={0.01}
            displayValue={learningRate.toFixed(2)}
            onChange={setLearningRate}
            hint="Higher η accelerates convergence but can overshoot narrow valleys."
          />

          <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3 text-[11px] text-slate-400">
            <div className="font-mono text-slate-300">L = -[y log(ŷ) + (1-y) log(1-ŷ)]</div>
            <div className="mt-1">
              Weight edges: <span className="text-sky-400">cyan (+w)</span> vs{' '}
              <span className="text-violet-400">violet (-w)</span>. White-ringed points are validation samples.
            </div>
          </div>
        </PanelCard>

        {/* Decision Boundary + Network Graph */}
        <div className="space-y-5 lg:col-span-8">
          <div className="grid grid-cols-1 gap-5 md:grid-cols-2">
            <PanelCard
              title="2D Decision Boundary"
              subtitle="Live softmax/sigmoid probability field"
            >
              <div className="relative overflow-hidden rounded-lg border border-slate-800 bg-slate-950">
                <canvas
                  ref={canvasRef}
                  width={320}
                  height={260}
                  className="h-[260px] w-full object-cover"
                />
                <div className="flex items-center justify-between border-t border-slate-800/80 bg-slate-900/80 px-3 py-1.5 text-[11px] text-slate-400">
                  <span className="flex items-center gap-1.5">
                    <span className="h-2.5 w-2.5 rounded-full bg-violet-500" /> Class 0
                  </span>
                  <span className="font-mono text-slate-500">x₁, x₂ ∈ [-1, 1]</span>
                  <span className="flex items-center gap-1.5">
                    <span className="h-2.5 w-2.5 rounded-full bg-sky-400" /> Class 1
                  </span>
                </div>
              </div>
            </PanelCard>

            <PanelCard
              title="Live Weight Topology"
              subtitle="Thickness ∝ |w|, color = weight sign"
            >
              <div className="flex h-[292px] items-center justify-center rounded-lg border border-slate-800 bg-slate-950/70 p-2">
                <svg viewBox={`0 0 ${svgW} ${svgH}`} className="h-full w-full">
                  {/* Edges */}
                  {net.weights.map((layerW, lIdx) =>
                    layerW.map((row, toIdx) =>
                      row.map((w, fromIdx) => {
                        const p1 = nodePositions[lIdx][fromIdx];
                        const p2 = nodePositions[lIdx + 1][toIdx];
                        const mag = Math.min(3.5, Math.abs(w) * 1.4);
                        const opacity = Math.min(0.9, 0.15 + Math.abs(w) * 0.35);
                        return (
                          <line
                            key={`${lIdx}-${toIdx}-${fromIdx}`}
                            x1={p1.x}
                            y1={p1.y}
                            x2={p2.x}
                            y2={p2.y}
                            stroke={w >= 0 ? '#38bdf8' : '#a855f7'}
                            strokeWidth={Math.max(0.6, mag)}
                            strokeOpacity={opacity}
                          />
                        );
                      })
                    )
                  )}

                  {/* Neurons */}
                  {nodePositions.map((layer, lIdx) =>
                    layer.map((pos, nIdx) => {
                      const act = net.activations[lIdx]?.[nIdx] ?? 0;
                      const isInput = lIdx === 0;
                      const isOutput = lIdx === nodePositions.length - 1;
                      return (
                        <g key={`n-${lIdx}-${nIdx}`}>
                          <circle
                            cx={pos.x}
                            cy={pos.y}
                            r={isInput || isOutput ? 10 : 8}
                            fill="#091024"
                            stroke={isOutput ? '#34d399' : act >= 0 ? '#38bdf8' : '#a855f7'}
                            strokeWidth={2}
                          />
                          <circle
                            cx={pos.x}
                            cy={pos.y}
                            r={isInput || isOutput ? 5 : 4}
                            fill={act >= 0 ? '#38bdf8' : '#a855f7'}
                            fillOpacity={Math.min(1, Math.abs(act))}
                          />
                        </g>
                      );
                    })
                  )}
                </svg>
              </div>
            </PanelCard>
          </div>

          {/* Loss & Accuracy Curves */}
          <PanelCard
            title="Loss & Accuracy Convergence"
            subtitle="Real-time training vs validation trajectory"
            rightSlot={
              <div className="flex items-center gap-4 text-[11px]">
                <span className="flex items-center gap-1.5 text-sky-300">
                  <span className="h-2 w-3 rounded-sm bg-sky-400" /> Train Loss
                </span>
                <span className="flex items-center gap-1.5 text-amber-300">
                  <span className="h-2 w-3 rounded-sm bg-amber-400" /> Val Loss
                </span>
                <span className="flex items-center gap-1.5 text-emerald-300">
                  <span className="h-2 w-3 rounded-sm bg-emerald-400" /> Val Acc
                </span>
              </div>
            }
          >
            <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3">
              <svg viewBox={`0 0 ${chartW} ${chartH}`} className="h-36 w-full overflow-visible">
                {[0.25, 0.5, 0.75].map((frac) => (
                  <line
                    key={frac}
                    x1={0}
                    x2={chartW}
                    y1={chartH * frac}
                    y2={chartH * frac}
                    stroke="rgba(148,163,184,0.1)"
                    strokeDasharray="3 3"
                  />
                ))}
                <path
                  d={buildPath((m) => m.trainLoss, maxLoss)}
                  fill="none"
                  stroke="#38bdf8"
                  strokeWidth={2}
                />
                <path
                  d={buildPath((m) => m.valLoss, maxLoss)}
                  fill="none"
                  stroke="#fbbf24"
                  strokeWidth={1.8}
                  strokeDasharray="4 2"
                />
                <path
                  d={buildPath((m) => m.valAcc, 1)}
                  fill="none"
                  stroke="#34d399"
                  strokeWidth={2}
                />
              </svg>
            </div>
          </PanelCard>
        </div>
      </div>
    </div>
  );
};
