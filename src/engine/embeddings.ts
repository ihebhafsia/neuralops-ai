export type EmbeddingClusterId =
  | 'transformers'
  | 'rag'
  | 'agents'
  | 'mlops'
  | 'optimization';

export interface KnowledgeChunk {
  id: string;
  title: string;
  cluster: EmbeddingClusterId;
  text: string;
  tokens: number;
  // 8D semantic feature vector:
  // [attention/llm, retrieval/vector, agent/mcp, eval/ops, gradient/optim, latency/perf, security/guardrail, math/theory]
  vector: number[];
  keywords: string[];
}

export const CLUSTER_META: Record<
  EmbeddingClusterId,
  { label: string; color: string; glow: string }
> = {
  transformers: { label: 'LLMs & Transformers', color: '#38BDF8', glow: 'rgba(56,189,248,0.45)' },
  rag: { label: 'RAG & Vector DBs', color: '#8B5CF6', glow: 'rgba(139,92,246,0.45)' },
  agents: { label: 'Agentic AI & MCP', color: '#2DD4BF', glow: 'rgba(45,212,191,0.45)' },
  mlops: { label: 'LLMOps & Eval', color: '#F472B6', glow: 'rgba(244,114,182,0.45)' },
  optimization: { label: 'Optimization & Math', color: '#FBBF24', glow: 'rgba(251,191,36,0.45)' },
};

export const KNOWLEDGE_CORPUS: KnowledgeChunk[] = [
  {
    id: 'chk-01',
    title: 'Scaled Dot-Product Attention',
    cluster: 'transformers',
    text: 'Computes Attention(Q, K, V) = softmax(QK^T / sqrt(d_k))V to prevent dot-product variance growth.',
    tokens: 128,
    vector: [0.95, 0.08, 0.05, 0.1, 0.35, 0.22, 0.04, 0.88],
    keywords: ['attention', 'transformer', 'softmax', 'query', 'key', 'value', 'llm', 'dot'],
  },
  {
    id: 'chk-02',
    title: 'Rotary Position Embeddings (RoPE)',
    cluster: 'transformers',
    text: 'Encodes relative token positions via orthogonal rotation matrices in complex space for long-context generalization.',
    tokens: 144,
    vector: [0.91, 0.12, 0.04, 0.08, 0.25, 0.31, 0.05, 0.84],
    keywords: ['rope', 'position', 'embedding', 'context', 'transformer', 'long', 'llm'],
  },
  {
    id: 'chk-03',
    title: 'KV-Cache Memory Compression',
    cluster: 'transformers',
    text: 'Grouped-Query Attention (GQA) and PagedAttention reduce KV-cache VRAM footprint during autoregressive decoding.',
    tokens: 156,
    vector: [0.86, 0.1, 0.08, 0.28, 0.18, 0.92, 0.06, 0.35],
    keywords: ['kv-cache', 'memory', 'vram', 'gqa', 'latency', 'decoding', 'throughput'],
  },
  {
    id: 'chk-04',
    title: 'Speculative Decoding',
    cluster: 'transformers',
    text: 'Uses a small draft model to propose k tokens verified in parallel by the target LLM without altering output distribution.',
    tokens: 136,
    vector: [0.84, 0.06, 0.12, 0.24, 0.2, 0.89, 0.08, 0.42],
    keywords: ['speculative', 'decoding', 'latency', 'draft', 'throughput', 'llm'],
  },
  {
    id: 'chk-05',
    title: 'HNSW Vector Indexing',
    cluster: 'rag',
    text: 'Hierarchical Navigable Small World graphs enable sub-linear approximate nearest neighbor search in high-dimensional spaces.',
    tokens: 162,
    vector: [0.14, 0.96, 0.08, 0.18, 0.12, 0.78, 0.05, 0.56],
    keywords: ['hnsw', 'vector', 'index', 'rag', 'ann', 'search', 'cosine', 'latency'],
  },
  {
    id: 'chk-06',
    title: 'Hybrid BM25 + Dense Retrieval',
    cluster: 'rag',
    text: 'Reciprocal Rank Fusion (RRF) combines lexical BM25 exact-match scores with dense semantic cosine similarity.',
    tokens: 148,
    vector: [0.22, 0.94, 0.12, 0.25, 0.1, 0.45, 0.08, 0.42],
    keywords: ['hybrid', 'bm25', 'rrf', 'rag', 'retrieval', 'dense', 'semantic', 'search'],
  },
  {
    id: 'chk-07',
    title: 'Cross-Encoder Reranking',
    cluster: 'rag',
    text: 'Two-stage retrieval scores top-K candidate chunks jointly with the query using a cross-encoder for high precision.',
    tokens: 134,
    vector: [0.38, 0.91, 0.1, 0.34, 0.15, 0.32, 0.1, 0.38],
    keywords: ['reranking', 'cross-encoder', 'rag', 'precision', 'topk', 'retrieval'],
  },
  {
    id: 'chk-08',
    title: 'Semantic Chunking & Overlap',
    cluster: 'rag',
    text: 'Splits documents at embedding-similarity breakpoints rather than fixed token counts to preserve coherent propositions.',
    tokens: 120,
    vector: [0.25, 0.89, 0.14, 0.22, 0.08, 0.28, 0.06, 0.3],
    keywords: ['chunking', 'context', 'rag', 'overlap', 'tokens', 'embedding'],
  },
  {
    id: 'chk-09',
    title: 'MCP JSON-RPC Tool Protocol',
    cluster: 'agents',
    text: 'Model Context Protocol standardizes host-to-server tool discovery, resource URIs, and typed JSON Schema invocations.',
    tokens: 152,
    vector: [0.24, 0.35, 0.97, 0.28, 0.05, 0.24, 0.62, 0.18],
    keywords: ['mcp', 'protocol', 'json-rpc', 'tool', 'agent', 'schema', 'server'],
  },
  {
    id: 'chk-10',
    title: 'ReAct & Plan-Verify Loops',
    cluster: 'agents',
    text: 'Interleaves chain-of-thought reasoning traces with deterministic tool execution and critic verification steps.',
    tokens: 140,
    vector: [0.42, 0.28, 0.94, 0.36, 0.12, 0.18, 0.48, 0.22],
    keywords: ['react', 'agent', 'planner', 'critic', 'reasoning', 'loop', 'verify'],
  },
  {
    id: 'chk-11',
    title: 'Sandboxed Tool Guardrails',
    cluster: 'agents',
    text: 'Enforces capability-based access control, schema validation, and execution timeouts on autonomous agent actions.',
    tokens: 132,
    vector: [0.18, 0.14, 0.88, 0.42, 0.05, 0.22, 0.95, 0.14],
    keywords: ['sandbox', 'guardrail', 'security', 'agent', 'mcp', 'permission'],
  },
  {
    id: 'chk-12',
    title: 'Multi-Agent Memory Sharing',
    cluster: 'agents',
    text: 'Separates ephemeral working scratchpads from persistent semantic vector memory across specialized subagents.',
    tokens: 146,
    vector: [0.3, 0.62, 0.9, 0.24, 0.08, 0.26, 0.32, 0.2],
    keywords: ['memory', 'multi-agent', 'subagent', 'context', 'vector', 'agent'],
  },
  {
    id: 'chk-13',
    title: 'RAGAS Faithfulness & Grounding',
    cluster: 'mlops',
    text: 'Evaluates whether generated claims are entailed by retrieved context chunks to quantify hallucination rate.',
    tokens: 138,
    vector: [0.32, 0.68, 0.22, 0.94, 0.1, 0.16, 0.58, 0.34],
    keywords: ['ragas', 'faithfulness', 'hallucination', 'eval', 'rag', 'grounding'],
  },
  {
    id: 'chk-14',
    title: 'Embedding Drift Detection',
    cluster: 'mlops',
    text: 'Monitors Population Stability Index (PSI) and cosine centroid shift on production query embeddings over time.',
    tokens: 144,
    vector: [0.15, 0.54, 0.14, 0.93, 0.22, 0.3, 0.35, 0.64],
    keywords: ['drift', 'monitoring', 'mlops', 'psi', 'embedding', 'production'],
  },
  {
    id: 'chk-15',
    title: 'P99 Latency & Token Cost SLOs',
    cluster: 'mlops',
    text: 'Tracks Time-To-First-Token (TTFT), inter-token latency, and semantic cache hit ratios across model tiers.',
    tokens: 150,
    vector: [0.28, 0.22, 0.16, 0.91, 0.12, 0.88, 0.18, 0.28],
    keywords: ['latency', 'ttft', 'cost', 'llmops', 'slo', 'cache', 'p99'],
  },
  {
    id: 'chk-16',
    title: 'Confusion Matrix & ROC-AUC',
    cluster: 'mlops',
    text: 'Evaluates classifier operating points across thresholds using precision, recall, F1, and Matthews correlation.',
    tokens: 126,
    vector: [0.12, 0.14, 0.08, 0.92, 0.38, 0.18, 0.22, 0.78],
    keywords: ['confusion', 'matrix', 'roc', 'auc', 'f1', 'precision', 'recall', 'eval'],
  },
  {
    id: 'chk-17',
    title: 'AdamW & Cosine Annealing',
    cluster: 'optimization',
    text: 'Decouples weight decay from adaptive first/second moment estimates with warmup and cosine learning rate decay.',
    tokens: 130,
    vector: [0.34, 0.06, 0.04, 0.2, 0.97, 0.32, 0.04, 0.85],
    keywords: ['adamw', 'optimizer', 'learning rate', 'gradient', 'cosine', 'training'],
  },
  {
    id: 'chk-18',
    title: 'LoRA Low-Rank Adaptation',
    cluster: 'optimization',
    text: 'Freezes pretrained weights W_0 and trains low-rank decomposition BA (rank r << d) for parameter-efficient fine-tuning.',
    tokens: 142,
    vector: [0.72, 0.08, 0.06, 0.22, 0.92, 0.64, 0.06, 0.76],
    keywords: ['lora', 'fine-tuning', 'low-rank', 'weights', 'peft', 'training'],
  },
  {
    id: 'chk-19',
    title: 'INT4 AWQ Quantization',
    cluster: 'optimization',
    text: 'Activation-aware weight quantization preserves salient 1% weight channels in FP16 while compressing 99% to 4-bit.',
    tokens: 138,
    vector: [0.58, 0.06, 0.06, 0.32, 0.84, 0.95, 0.08, 0.62],
    keywords: ['quantization', 'int4', 'awq', 'vram', 'compression', 'inference'],
  },
  {
    id: 'chk-20',
    title: 'Backpropagation & Gradient Clipping',
    cluster: 'optimization',
    text: 'Applies chain-rule reverse-mode autodiff and global L2 norm clipping to stabilize deep neural network convergence.',
    tokens: 124,
    vector: [0.28, 0.04, 0.04, 0.16, 0.96, 0.22, 0.04, 0.91],
    keywords: ['backprop', 'gradient', 'clipping', 'neural', 'loss', 'convergence'],
  },
];

// Deterministic orthonormal-like 8D -> 3D projection matrix
const PROJ_X = [0.62, -0.48, 0.18, -0.35, 0.31, -0.22, 0.15, 0.28];
const PROJ_Y = [0.28, 0.52, -0.58, 0.18, 0.36, 0.14, -0.29, 0.21];
const PROJ_Z = [-0.22, 0.26, 0.49, 0.56, -0.28, 0.38, 0.24, -0.22];

export function projectTo3D(vec: number[]): [number, number, number] {
  let x = 0, y = 0, z = 0;
  for (let i = 0; i < vec.length; i++) {
    x += vec[i] * PROJ_X[i];
    y += vec[i] * PROJ_Y[i];
    z += vec[i] * PROJ_Z[i];
  }
  return [x, y, z];
}

export function cosineSimilarity(a: number[], b: number[]): number {
  let dot = 0, magA = 0, magB = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    magA += a[i] * a[i];
    magB += b[i] * b[i];
  }
  const denom = Math.sqrt(magA) * Math.sqrt(magB);
  return denom > 1e-9 ? dot / denom : 0;
}

export function vectorizeQuery(query: string): number[] {
  const q = query.toLowerCase();
  const terms = q.split(/[^a-z0-9-]+/).filter(Boolean);
  const vec = new Array(8).fill(0.08);

  // Match against corpus keyword vectors for realistic semantic query embedding
  let matchWeight = 0;
  for (const chunk of KNOWLEDGE_CORPUS) {
    let hits = 0;
    for (const kw of chunk.keywords) {
      if (q.includes(kw)) hits += 1.5;
    }
    for (const t of terms) {
      if (t.length > 2 && (chunk.title.toLowerCase().includes(t) || chunk.text.toLowerCase().includes(t))) {
        hits += 0.8;
      }
    }
    if (hits > 0) {
      matchWeight += hits;
      for (let i = 0; i < 8; i++) {
        vec[i] += chunk.vector[i] * hits;
      }
    }
  }

  if (matchWeight === 0) {
    // Fallback balanced query vector
    return [0.55, 0.65, 0.35, 0.35, 0.2, 0.3, 0.15, 0.3];
  }

  // Normalize to unit-ish scale
  const norm = Math.sqrt(vec.reduce((s, v) => s + v * v, 0));
  return vec.map((v) => v / Math.max(1e-6, norm));
}

export interface RetrievalResult {
  chunk: KnowledgeChunk;
  similarity: number;
  coords3D: [number, number, number];
}

export function runSemanticSearch(
  query: string,
  topK: number,
  threshold: number
): {
  queryVector: number[];
  query3D: [number, number, number];
  allScored: RetrievalResult[];
  retrieved: RetrievalResult[];
} {
  const queryVector = vectorizeQuery(query);
  const query3D = projectTo3D(queryVector);

  const allScored: RetrievalResult[] = KNOWLEDGE_CORPUS.map((chunk) => ({
    chunk,
    similarity: cosineSimilarity(queryVector, chunk.vector),
    coords3D: projectTo3D(chunk.vector),
  })).sort((a, b) => b.similarity - a.similarity);

  const retrieved = allScored
    .filter((item) => item.similarity >= threshold)
    .slice(0, topK);

  return { queryVector, query3D, allScored, retrieved };
}
