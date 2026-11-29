import React, { useEffect, useState } from 'react';
import { Bot, Play, RotateCcw, Terminal, CheckCircle2, Loader2 } from 'lucide-react';
import { MetricTile, ModeBadge, PanelCard, SliderControl } from '../components/ui/Primitives';

interface AgentNode {
  id: string;
  label: string;
  role: string;
  x: number;
  y: number;
  mcpTool?: string;
}

const AGENT_NODES: AgentNode[] = [
  { id: 'planner', label: 'Planner', role: 'Task Decomposition', x: 75, y: 120 },
  {
    id: 'retriever',
    label: 'RAG Agent',
    role: 'Vector Retrieval',
    x: 235,
    y: 55,
    mcpTool: 'mcp://vector-db/hybrid_search',
  },
  {
    id: 'analyst',
    label: 'Eval Analyst',
    role: 'Metrics & Sandbox',
    x: 235,
    y: 185,
    mcpTool: 'mcp://mlops-eval/run_benchmark',
  },
  { id: 'critic', label: 'Critic', role: 'Faithfulness Check', x: 405, y: 120 },
  { id: 'synth', label: 'Synthesizer', role: 'Final Response', x: 555, y: 120 },
];

const EDGES: [string, string][] = [
  ['planner', 'retriever'],
  ['planner', 'analyst'],
  ['retriever', 'critic'],
  ['analyst', 'critic'],
  ['critic', 'synth'],
];

interface ScenarioStep {
  nodeId: string;
  title: string;
  mcpRequest?: object;
  mcpResponse?: object;
  summary: string;
}

const SCENARIOS: Record<string, { name: string; steps: ScenarioStep[] }> = {
  rag_audit: {
    name: 'Audit RAG Hallucination Rate',
    steps: [
      {
        nodeId: 'planner',
        title: 'Decompose hallucination audit plan',
        summary: 'Split task into (1) retrieve latest RAG traces via MCP and (2) compute RAGAS faithfulness score.',
      },
      {
        nodeId: 'retriever',
        title: 'Invoke MCP Vector Store',
        mcpRequest: {
          jsonrpc: '2.0',
          id: 101,
          method: 'tools/call',
          params: {
            name: 'hybrid_search',
            arguments: { index: 'prod-rag-v4', top_k: 5, filter: { env: 'production' } },
          },
        },
        mcpResponse: {
          jsonrpc: '2.0',
          id: 101,
          result: { chunks_returned: 5, avg_cosine: 0.892, latency_ms: 28 },
        },
        summary: 'Retrieved 5 ground-truth context chunks (avg cosine 0.892).',
      },
      {
        nodeId: 'analyst',
        title: 'Run Faithfulness Benchmark via MCP',
        mcpRequest: {
          jsonrpc: '2.0',
          id: 102,
          method: 'tools/call',
          params: {
            name: 'run_benchmark',
            arguments: { suite: 'ragas_faithfulness', sample_size: 200 },
          },
        },
        mcpResponse: {
          jsonrpc: '2.0',
          id: 102,
          result: { faithfulness: 0.941, hallucination_rate: 0.059, p95_ms: 44 },
        },
        summary: 'Computed faithfulness=0.941 (5.9% ungrounded claim rate).',
      },
      {
        nodeId: 'critic',
        title: 'Verify citations & confidence threshold',
        summary: 'All claims verified against retrieved chunks; confidence exceeds strictness threshold.',
      },
      {
        nodeId: 'synth',
        title: 'Emit final engineering report',
        summary: 'Recommendation: Enable cross-encoder reranking to cut hallucination rate below 2.5%.',
      },
    ],
  },
  kv_opt: {
    name: 'Optimize Transformer KV-Cache',
    steps: [
      {
        nodeId: 'planner',
        title: 'Plan KV-cache memory profiling',
        summary: 'Dispatch architecture lookup and GPU VRAM simulation in parallel.',
      },
      {
        nodeId: 'retriever',
        title: 'Fetch GQA & PagedAttention specs',
        mcpRequest: {
          jsonrpc: '2.0',
          id: 201,
          method: 'tools/call',
          params: { name: 'hybrid_search', arguments: { query: 'Grouped-Query Attention KV cache', top_k: 3 } },
        },
        mcpResponse: {
          jsonrpc: '2.0',
          id: 201,
          result: { chunks_returned: 3, avg_cosine: 0.915, latency_ms: 22 },
        },
        summary: 'Loaded GQA-8x + INT8 KV-cache quantization specifications.',
      },
      {
        nodeId: 'analyst',
        title: 'Simulate VRAM & TTFT impact',
        mcpRequest: {
          jsonrpc: '2.0',
          id: 202,
          method: 'tools/call',
          params: { name: 'run_benchmark', arguments: { model: 'NeuralOps-7B', kv_dtype: 'int8', seq_len: 8192 } },
        },
        mcpResponse: {
          jsonrpc: '2.0',
          id: 202,
          result: { vram_saved_pct: 48.5, ttft_ms: 34.2, perplexity_delta: '+0.04' },
        },
        summary: 'INT8 KV-cache saves 48.5% VRAM with negligible +0.04 perplexity impact.',
      },
      {
        nodeId: 'critic',
        title: 'Validate perplexity regression bound',
        summary: 'Perplexity delta (+0.04) is well within 0.15 tolerance.',
      },
      {
        nodeId: 'synth',
        title: 'Deliver deployment config',
        summary: 'Approved: Deploy GQA + INT8 KV-cache with PagedAttention block_size=16.',
      },
    ],
  },
};

export const AgentMcpStudio: React.FC = () => {
  const [scenarioKey, setScenarioKey] = useState<string>('rag_audit');
  const [stepDelayMs, setStepDelayMs] = useState<number>(950);
  const [strictness, setStrictness] = useState<number>(0.85);
  const [activeStepIdx, setActiveStepIdx] = useState<number>(-1);
  const [isRunning, setIsRunning] = useState<boolean>(false);

  const scenario = SCENARIOS[scenarioKey];

  useEffect(() => {
    if (!isRunning) return;
    if (activeStepIdx >= scenario.steps.length - 1) {
      setIsRunning(false);
      return;
    }
    const id = window.setTimeout(() => {
      setActiveStepIdx((i) => i + 1);
    }, stepDelayMs);
    return () => window.clearTimeout(id);
  }, [isRunning, activeStepIdx, stepDelayMs, scenario.steps.length]);

  const handleRun = () => {
    setActiveStepIdx(0);
    setIsRunning(true);
  };

  const handleReset = () => {
    setIsRunning(false);
    setActiveStepIdx(-1);
  };

  const currentStep = activeStepIdx >= 0 ? scenario.steps[activeStepIdx] : null;
  const completedSet = new Set(
    scenario.steps.slice(0, Math.max(0, activeStepIdx)).map((s) => s.nodeId)
  );
  const activeNodeId = currentStep?.nodeId ?? null;

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="flex items-center gap-2.5">
            <Bot className="h-5 w-5 text-teal-400" />
            <h2 className="text-xl font-bold tracking-tight text-white">
              Agentic AI & MCP Protocol Studio
            </h2>
            <ModeBadge
              mode="simulated"
              detail="Simulated multi-agent DAG execution and Model Context Protocol (MCP) JSON-RPC 2.0 tool-call trace"
            />
          </div>
          <p className="mt-1 text-xs text-slate-400">
            Visualize multi-agent task decomposition, parallel MCP tool invocations, and critic verification loops.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <button
            onClick={handleRun}
            className="inline-flex items-center gap-1.5 rounded-lg bg-gradient-to-r from-teal-500 to-sky-500 px-3.5 py-2 text-xs font-semibold text-white shadow-lg shadow-teal-500/20 transition hover:brightness-110"
          >
            <Play className="h-3.5 w-3.5" />
            {isRunning ? 'Running...' : 'Run Workflow'}
          </button>
          <button
            onClick={handleReset}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800/80 px-3 py-2 text-xs font-medium text-slate-200 transition hover:border-sky-500/40"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            Reset
          </button>
        </div>
      </div>

      {/* KPIs */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        <MetricTile
          label="Workflow Progress"
          value={`${Math.max(0, activeStepIdx + 1)} / ${scenario.steps.length}`}
          sub={currentStep ? currentStep.title : 'Ready to execute'}
          accent="sky"
        />
        <MetricTile
          label="MCP Protocol"
          value="JSON-RPC 2.0"
          sub="2 active tool servers"
          accent="violet"
        />
        <MetricTile
          label="Critic Strictness"
          value={`${(strictness * 100).toFixed(0)}%`}
          sub="Verification gate"
          accent="emerald"
        />
        <MetricTile
          label="Step Cadence"
          value={`${stepDelayMs} ms`}
          sub="Simulated hop latency"
          accent="amber"
        />
      </div>

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        {/* DAG Visualizer */}
        <PanelCard
          title="Animated Multi-Agent DAG"
          subtitle="Planner → Parallel MCP Tools → Critic → Synthesizer"
          className="lg:col-span-7"
        >
          <div className="mb-3 flex flex-wrap gap-2">
            {Object.entries(SCENARIOS).map(([key, sc]) => (
              <button
                key={key}
                onClick={() => {
                  setScenarioKey(key);
                  handleReset();
                }}
                className={`rounded-lg border px-3 py-1.5 text-xs font-medium transition ${
                  scenarioKey === key
                    ? 'border-teal-400/60 bg-teal-500/15 text-teal-200'
                    : 'border-slate-800 bg-slate-900/60 text-slate-400 hover:border-slate-700'
                }`}
              >
                {sc.name}
              </button>
            ))}
          </div>

          <div className="rounded-lg border border-slate-800 bg-[#030611] p-3">
            <svg viewBox="0 0 640 240" className="h-60 w-full">
              <defs>
                <marker
                  id="arrow"
                  viewBox="0 0 10 10"
                  refX="8"
                  refY="5"
                  markerWidth="6"
                  markerHeight="6"
                  orient="auto-start-reverse"
                >
                  <path d="M 0 1 L 10 5 L 0 9 z" fill="#38bdf8" />
                </marker>
              </defs>

              {EDGES.map(([fromId, toId]) => {
                const from = AGENT_NODES.find((n) => n.id === fromId)!;
                const to = AGENT_NODES.find((n) => n.id === toId)!;
                const active = completedSet.has(fromId) || activeNodeId === toId;
                return (
                  <g key={`${fromId}-${toId}`}>
                    <line
                      x1={from.x + 48}
                      y1={from.y}
                      x2={to.x - 52}
                      y2={to.y}
                      stroke={active ? '#38bdf8' : 'rgba(148,163,184,0.22)'}
                      strokeWidth={active ? 2.2 : 1.5}
                      strokeDasharray={active ? '6 4' : undefined}
                      className={active ? 'animate-pulse-flow' : ''}
                      markerEnd="url(#arrow)"
                    />
                  </g>
                );
              })}

              {AGENT_NODES.map((node) => {
                const isActive = activeNodeId === node.id;
                const isDone = completedSet.has(node.id);
                const border = isActive
                  ? '#2dd4bf'
                  : isDone
                    ? '#38bdf8'
                    : 'rgba(148,163,184,0.28)';

                return (
                  <g key={node.id} transform={`translate(${node.x - 48}, ${node.y - 26})`}>
                    <rect
                      width={96}
                      height={52}
                      rx={10}
                      fill={isActive ? 'rgba(20, 184, 166, 0.16)' : '#091126'}
                      stroke={border}
                      strokeWidth={isActive ? 2 : 1.2}
                    />
                    <text
                      x={48}
                      y={21}
                      textAnchor="middle"
                      fill="#f8fafc"
                      fontSize="11"
                      fontWeight="600"
                    >
                      {node.label}
                    </text>
                    <text
                      x={48}
                      y={36}
                      textAnchor="middle"
                      fill={node.mcpTool ? '#38bdf8' : '#94a3b8'}
                      fontSize="9"
                    >
                      {node.mcpTool ? 'MCP Tool' : node.role}
                    </text>
                  </g>
                );
              })}
            </svg>
          </div>

          <div className="mt-4 grid grid-cols-1 gap-4 sm:grid-cols-2">
            <SliderControl
              label="Step Latency (ms)"
              value={stepDelayMs}
              min={300}
              max={1800}
              step={100}
              displayValue={`${stepDelayMs} ms`}
              onChange={setStepDelayMs}
            />
            <SliderControl
              label="Critic Strictness"
              value={strictness}
              min={0.5}
              max={0.99}
              step={0.01}
              displayValue={strictness.toFixed(2)}
              onChange={setStrictness}
            />
          </div>
        </PanelCard>

        {/* Live Trace & MCP Inspector */}
        <PanelCard
          title="Execution Trace & MCP Inspector"
          subtitle="Live JSON-RPC 2.0 tool payloads"
          className="flex flex-col justify-between space-y-4 lg:col-span-5"
        >
          <div className="space-y-2">
            {scenario.steps.map((st, idx) => {
              const done = idx < activeStepIdx || (!isRunning && activeStepIdx === scenario.steps.length - 1 && idx <= activeStepIdx);
              const active = idx === activeStepIdx && isRunning;
              return (
                <div
                  key={idx}
                  onClick={() => {
                    setIsRunning(false);
                    setActiveStepIdx(idx);
                  }}
                  className={`cursor-pointer rounded-lg border p-2.5 text-xs transition ${
                    idx === activeStepIdx
                      ? 'border-teal-400/60 bg-teal-500/10'
                      : done
                        ? 'border-sky-500/25 bg-slate-900/70'
                        : 'border-slate-800/80 bg-slate-950/50 opacity-55'
                  }`}
                >
                  <div className="flex items-center justify-between">
                    <span className="font-semibold text-slate-100">
                      {idx + 1}. {st.title}
                    </span>
                    {active ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin text-teal-300" />
                    ) : done ? (
                      <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
                    ) : null}
                  </div>
                  <p className="mt-1 text-[11px] text-slate-400">{st.summary}</p>
                </div>
              );
            })}
          </div>

          <div className="rounded-lg border border-slate-800 bg-[#02050d] p-3">
            <div className="mb-1.5 flex items-center gap-1.5 text-[11px] font-semibold text-sky-300">
              <Terminal className="h-3.5 w-3.5" />
              MCP JSON-RPC 2.0 Payload
            </div>
            <pre className="max-h-40 overflow-auto font-mono text-[10.5px] leading-relaxed text-slate-300">
              {currentStep?.mcpRequest
                ? JSON.stringify(
                    { request: currentStep.mcpRequest, response: currentStep.mcpResponse },
                    null,
                    2
                  )
                : '// Click "Run Workflow" or select an MCP-enabled step to inspect JSON-RPC payloads.'}
            </pre>
          </div>
        </PanelCard>
      </div>
    </div>
  );
};
