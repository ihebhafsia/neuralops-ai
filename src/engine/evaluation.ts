export type EvalModelId = 'neuralops-7b-ft' | 'distilled-1.5b' | 'baseline-zeroshot';

export interface SamplePrediction {
  yTrue: 0 | 1;
  prob: number;
}

export interface EvalModelProfile {
  id: EvalModelId;
  name: string;
  params: string;
  latencyMs: number;
  costPer1MTokens: number;
  samples: SamplePrediction[];
}

function generateModelSamples(seedBase: number, separation: number, noise: number): SamplePrediction[] {
  let seed = seedBase;
  const rand = () => {
    seed = (seed * 1664525 + 1013904223) % 4294967296;
    return seed / 4294967296;
  };
  const randn = () => {
    const u1 = Math.max(1e-6, rand());
    const u2 = rand();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  };
  const sigmoid = (z: number) => 1 / (1 + Math.exp(-z));

  const samples: SamplePrediction[] = [];
  for (let i = 0; i < 160; i++) {
    const yTrue: 0 | 1 = i < 80 ? 1 : 0;
    const meanLogit = yTrue === 1 ? separation : -separation;
    const logit = meanLogit + randn() * noise;
    samples.push({
      yTrue,
      prob: Math.max(0.01, Math.min(0.99, sigmoid(logit))),
    });
  }
  return samples;
}

export const EVAL_MODELS: EvalModelProfile[] = [
  {
    id: 'neuralops-7b-ft',
    name: 'NeuralOps-7B-FT',
    params: '7.2B (LoRA)',
    latencyMs: 42,
    costPer1MTokens: 0.45,
    samples: generateModelSamples(1337, 1.85, 1.05),
  },
  {
    id: 'distilled-1.5b',
    name: 'Distilled-1.5B',
    params: '1.5B (INT8)',
    latencyMs: 14,
    costPer1MTokens: 0.12,
    samples: generateModelSamples(4242, 1.35, 1.15),
  },
  {
    id: 'baseline-zeroshot',
    name: 'Baseline-ZeroShot',
    params: '7B (Base)',
    latencyMs: 39,
    costPer1MTokens: 0.4,
    samples: generateModelSamples(9001, 0.85, 1.25),
  },
];

export interface ConfusionCounts {
  tp: number;
  fp: number;
  fn: number;
  tn: number;
}

export interface ClassificationMetrics {
  counts: ConfusionCounts;
  accuracy: number;
  precision: number;
  recall: number;
  specificity: number;
  f1: number;
  mcc: number;
  rocAuc: number;
  prAuc: number;
  rocCurve: { fpr: number; tpr: number; threshold: number }[];
  prCurve: { recall: number; precision: number; threshold: number }[];
}

export function computeCounts(samples: SamplePrediction[], threshold: number): ConfusionCounts {
  let tp = 0, fp = 0, fn = 0, tn = 0;
  for (const s of samples) {
    const pred = s.prob >= threshold ? 1 : 0;
    if (s.yTrue === 1 && pred === 1) tp++;
    else if (s.yTrue === 0 && pred === 1) fp++;
    else if (s.yTrue === 1 && pred === 0) fn++;
    else tn++;
  }
  return { tp, fp, fn, tn };
}

export function evaluateClassifier(samples: SamplePrediction[], threshold: number): ClassificationMetrics {
  const counts = computeCounts(samples, threshold);
  const { tp, fp, fn, tn } = counts;
  const total = tp + fp + fn + tn;

  const accuracy = total > 0 ? (tp + tn) / total : 0;
  const precision = tp + fp > 0 ? tp / (tp + fp) : 1;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
  const specificity = tn + fp > 0 ? tn / (tn + fp) : 1;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;

  const mccDenom = Math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn));
  const mcc = mccDenom > 0 ? (tp * tn - fp * fn) / mccDenom : 0;

  // Compute full ROC and PR curves across thresholds 1.0 -> 0.0
  const rocCurve: { fpr: number; tpr: number; threshold: number }[] = [];
  const prCurve: { recall: number; precision: number; threshold: number }[] = [];

  for (let step = 0; step <= 40; step++) {
    const th = 1 - step / 40;
    const c = computeCounts(samples, th);
    const tpr = c.tp + c.fn > 0 ? c.tp / (c.tp + c.fn) : 0;
    const fpr = c.fp + c.tn > 0 ? c.fp / (c.fp + c.tn) : 0;
    const prec = c.tp + c.fp > 0 ? c.tp / (c.tp + c.fp) : 1;
    rocCurve.push({ fpr, tpr, threshold: th });
    prCurve.push({ recall: tpr, precision: prec, threshold: th });
  }

  // Trapezoidal AUC
  let rocAuc = 0;
  for (let i = 1; i < rocCurve.length; i++) {
    const dx = rocCurve[i].fpr - rocCurve[i - 1].fpr;
    const avgY = (rocCurve[i].tpr + rocCurve[i - 1].tpr) / 2;
    rocAuc += dx * avgY;
  }

  let prAuc = 0;
  for (let i = 1; i < prCurve.length; i++) {
    const dx = prCurve[i].recall - prCurve[i - 1].recall;
    const avgY = (prCurve[i].precision + prCurve[i - 1].precision) / 2;
    prAuc += dx * avgY;
  }

  return {
    counts,
    accuracy,
    precision,
    recall,
    specificity,
    f1,
    mcc,
    rocAuc: Math.max(0, Math.min(1, rocAuc)),
    prAuc: Math.max(0, Math.min(1, prAuc)),
    rocCurve,
    prCurve,
  };
}
