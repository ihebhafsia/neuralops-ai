export interface TokenCandidate {
  token: string;
  rawLogit: number;
}

export interface ComputedTokenProb {
  token: string;
  rawLogit: number;
  scaledLogit: number;
  prob: number;
  cumulativeProb: number;
  keptByTopK: boolean;
  keptByTopP: boolean;
  active: boolean;
  renormalizedProb: number;
}

export interface SamplingPreset {
  id: string;
  title: string;
  prompt: string;
  candidates: TokenCandidate[];
}

export const SAMPLING_PRESETS: SamplingPreset[] = [
  {
    id: 'attention',
    title: 'Transformer Self-Attention',
    prompt: 'In scaled dot-product attention, dividing QK^T by sqrt(d_k) prevents',
    candidates: [
      { token: 'vanishing', rawLogit: 9.4 },
      { token: 'softmax', rawLogit: 8.8 },
      { token: 'saturation', rawLogit: 7.9 },
      { token: 'gradient', rawLogit: 7.4 },
      { token: 'large', rawLogit: 6.7 },
      { token: 'extreme', rawLogit: 6.1 },
      { token: 'numerical', rawLogit: 5.5 },
      { token: 'attention', rawLogit: 4.8 },
      { token: 'overfitting', rawLogit: 3.9 },
      { token: 'collapse', rawLogit: 3.2 },
    ],
  },
  {
    id: 'rag',
    title: 'RAG Context Engineering',
    prompt: 'To reduce hallucination in retrieval-augmented generation, engineers prioritize',
    candidates: [
      { token: 'reranking', rawLogit: 9.1 },
      { token: 'hybrid', rawLogit: 8.7 },
      { token: 'citation', rawLogit: 8.2 },
      { token: 'semantic', rawLogit: 7.8 },
      { token: 'chunking', rawLogit: 7.1 },
      { token: 'grounding', rawLogit: 6.8 },
      { token: 'cosine', rawLogit: 5.4 },
      { token: 'metadata', rawLogit: 4.9 },
      { token: 'prompt', rawLogit: 4.1 },
      { token: 'caching', rawLogit: 3.4 },
    ],
  },
  {
    id: 'agents',
    title: 'Agentic MCP Orchestration',
    prompt: 'When an autonomous agent invokes an external MCP tool, the runtime validates',
    candidates: [
      { token: 'schema', rawLogit: 9.5 },
      { token: 'JSON-RPC', rawLogit: 8.6 },
      { token: 'permissions', rawLogit: 8.1 },
      { token: 'parameters', rawLogit: 7.5 },
      { token: 'capabilities', rawLogit: 6.6 },
      { token: 'latency', rawLogit: 5.8 },
      { token: 'context', rawLogit: 5.2 },
      { token: 'sandbox', rawLogit: 4.7 },
      { token: 'tokens', rawLogit: 3.6 },
      { token: 'retries', rawLogit: 2.9 },
    ],
  },
];

export interface SamplingAnalysis {
  tokens: ComputedTokenProb[];
  entropyBits: number;
  perplexity: number;
  activeCount: number;
}

export function computeSamplingDistribution(
  candidates: TokenCandidate[],
  temperature: number,
  topK: number,
  topP: number
): SamplingAnalysis {
  const safeT = Math.max(0.05, temperature);
  const scaled = candidates.map((c) => ({
    ...c,
    scaledLogit: c.rawLogit / safeT,
  }));

  // Numerically stable softmax
  const maxLogit = Math.max(...scaled.map((s) => s.scaledLogit));
  const exps = scaled.map((s) => Math.exp(s.scaledLogit - maxLogit));
  const sumExp = exps.reduce((acc, v) => acc + v, 0);

  const sorted = scaled
    .map((s, idx) => ({
      ...s,
      prob: exps[idx] / sumExp,
    }))
    .sort((a, b) => b.prob - a.prob);

  let cumProb = 0;
  let nucleusClosed = false;
  const withFilters: ComputedTokenProb[] = sorted.map((item, idx) => {
    const keptByTopK = idx < topK;
    // Always keep at least the top-1 token in nucleus sampling
    const keptByTopP = idx === 0 || !nucleusClosed;
    cumProb += item.prob;
    if (cumProb >= topP) {
      nucleusClosed = true;
    }
    const active = keptByTopK && keptByTopP;
    return {
      token: item.token,
      rawLogit: item.rawLogit,
      scaledLogit: item.scaledLogit,
      prob: item.prob,
      cumulativeProb: cumProb,
      keptByTopK,
      keptByTopP,
      active,
      renormalizedProb: 0,
    };
  });

  const activeSum = withFilters.reduce((acc, t) => acc + (t.active ? t.prob : 0), 0);
  let entropyBits = 0;

  for (const t of withFilters) {
    t.renormalizedProb = t.active && activeSum > 0 ? t.prob / activeSum : 0;
    if (t.renormalizedProb > 1e-12) {
      entropyBits -= t.renormalizedProb * Math.log2(t.renormalizedProb);
    }
  }

  return {
    tokens: withFilters,
    entropyBits,
    perplexity: Math.pow(2, entropyBits),
    activeCount: withFilters.filter((t) => t.active).length,
  };
}

export function sampleFromDistribution(tokens: ComputedTokenProb[]): ComputedTokenProb {
  const active = tokens.filter((t) => t.active);
  const r = Math.random();
  let acc = 0;
  for (const t of active) {
    acc += t.renormalizedProb;
    if (r <= acc) return t;
  }
  return active[0] ?? tokens[0];
}
