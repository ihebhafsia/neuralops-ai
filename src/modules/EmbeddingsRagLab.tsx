import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Box, Search, RotateCw, Layers } from 'lucide-react';
import {
  CLUSTER_META,
  runSemanticSearch,
  type EmbeddingClusterId,
} from '../engine/embeddings';
import { MetricTile, ModeBadge, PanelCard, SliderControl } from '../components/ui/Primitives';

const PRESET_QUERIES = [
  'How does scaled dot-product attention and KV-cache reduce LLM latency?',
  'Hybrid BM25 and cross-encoder reranking for RAG precision',
  'MCP JSON-RPC tool guardrails and multi-agent verification',
  'AdamW optimizer, LoRA fine-tuning, and INT4 quantization',
];

export const EmbeddingsRagLab: React.FC = () => {
  const [query, setQuery] = useState<string>(PRESET_QUERIES[0]);
  const [topK, setTopK] = useState<number>(4);
  const [threshold, setThreshold] = useState<number>(0.45);
  const [contextBudget, setContextBudget] = useState<number>(2048);
  const [autoRotate, setAutoRotate] = useState<boolean>(true);
  const [rot, setRot] = useState<{ yaw: number; pitch: number }>({ yaw: 0.5, pitch: 0.32 });
  const [zoom, setZoom] = useState<number>(1.05);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const dragRef = useRef<{ active: boolean; x: number; y: number }>({ active: false, x: 0, y: 0 });

  const searchResult = useMemo(
    () => runSemanticSearch(query, topK, threshold),
    [query, topK, threshold]
  );

  const retrievedIds = useMemo(
    () => new Set(searchResult.retrieved.map((r) => r.chunk.id)),
    [searchResult]
  );

  // Token budget calculations
  const systemTokens = 280;
  const queryTokens = Math.max(12, Math.ceil(query.split(/\s+/).filter(Boolean).length * 1.4));
  const retrievedTokens = searchResult.retrieved.reduce((sum, r) => sum + r.chunk.tokens, 0);
  const totalUsedTokens = systemTokens + queryTokens + retrievedTokens;
  const budgetPct = Math.min(100, (totalUsedTokens / contextBudget) * 100);

  // Auto-rotation animation
  useEffect(() => {
    if (!autoRotate) return;
    const id = window.setInterval(() => {
      setRot((r) => ({ ...r, yaw: r.yaw + 0.012 }));
    }, 32);
    return () => window.clearInterval(id);
  }, [autoRotate]);

  // Render 3D embedding space on Canvas
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    const cosY = Math.cos(rot.yaw);
    const sinY = Math.sin(rot.yaw);
    const cosP = Math.cos(rot.pitch);
    const sinP = Math.sin(rot.pitch);

    const project = (pt: [number, number, number]) => {
      const [x0, y0, z0] = pt;
      // Rotate around Y (yaw)
      const x1 = x0 * cosY - z0 * sinY;
      const z1 = x0 * sinY + z0 * cosY;
      // Rotate around X (pitch)
      const y2 = y0 * cosP - z1 * sinP;
      const z2 = y0 * sinP + z1 * cosP;

      const scale = (180 * zoom) / (3.1 - z2);
      return {
        sx: w / 2 + x1 * scale,
        sy: h / 2 - y2 * scale,
        depth: z2,
        scale,
      };
    };

    // Draw subtle 3D coordinate axes
    const origin = project([0, 0, 0]);
    const axes: { vec: [number, number, number]; label: string; color: string }[] = [
      { vec: [1.1, 0, 0], label: 'PC1', color: 'rgba(56,189,248,0.28)' },
      { vec: [0, 1.1, 0], label: 'PC2', color: 'rgba(139,92,246,0.28)' },
      { vec: [0, 0, 1.1], label: 'PC3', color: 'rgba(45,212,191,0.28)' },
    ];
    for (const ax of axes) {
      const end = project(ax.vec);
      ctx.beginPath();
      ctx.moveTo(origin.sx, origin.sy);
      ctx.lineTo(end.sx, end.sy);
      ctx.strokeStyle = ax.color;
      ctx.lineWidth = 1;
      ctx.stroke();
      ctx.fillStyle = 'rgba(148,163,184,0.55)';
      ctx.font = '10px JetBrains Mono, monospace';
      ctx.fillText(ax.label, end.sx + 4, end.sy + 3);
    }

    const qProj = project(searchResult.query3D);

    // Draw retrieval rays from Query to Top-K retrieved chunks
    for (const item of searchResult.retrieved) {
      const p = project(item.coords3D);
      ctx.beginPath();
      ctx.moveTo(qProj.sx, qProj.sy);
      ctx.lineTo(p.sx, p.sy);
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.55)';
      ctx.lineWidth = 1.6;
      ctx.setLineDash([4, 3]);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Sort all nodes back-to-front by depth for proper painter's algorithm
    const renderItems = [
      ...searchResult.allScored.map((item) => ({
        kind: 'chunk' as const,
        item,
        proj: project(item.coords3D),
      })),
      {
        kind: 'query' as const,
        proj: qProj,
      },
    ].sort((a, b) => a.proj.depth - b.proj.depth);

    for (const entry of renderItems) {
      if (entry.kind === 'query') {
        const { sx, sy } = entry.proj;
        ctx.beginPath();
        ctx.arc(sx, sy, 12, 0, Math.PI * 2);
        ctx.fillStyle = 'rgba(56, 189, 248, 0.22)';
        ctx.fill();

        ctx.beginPath();
        ctx.arc(sx, sy, 6.5, 0, Math.PI * 2);
        ctx.fillStyle = '#ffffff';
        ctx.fill();
        ctx.lineWidth = 2.5;
        ctx.strokeStyle = '#38bdf8';
        ctx.stroke();

        ctx.fillStyle = '#f8fafc';
        ctx.font = 'bold 11px Inter, sans-serif';
        ctx.fillText('QUERY', sx + 10, sy - 6);
      } else {
        const { item, proj } = entry;
        const meta = CLUSTER_META[item.chunk.cluster];
        const isHit = retrievedIds.has(item.chunk.id);
        const radius = isHit ? 7 : 4.6;

        if (isHit) {
          ctx.beginPath();
          ctx.arc(proj.sx, proj.sy, 12, 0, Math.PI * 2);
          ctx.fillStyle = meta.glow;
          ctx.fill();
        }

        ctx.beginPath();
        ctx.arc(proj.sx, proj.sy, radius, 0, Math.PI * 2);
        ctx.fillStyle = meta.color;
        ctx.globalAlpha = isHit ? 1 : 0.62;
        ctx.fill();
        ctx.globalAlpha = 1;

        if (isHit) {
          ctx.lineWidth = 1.5;
          ctx.strokeStyle = '#ffffff';
          ctx.stroke();
          ctx.fillStyle = '#e2e8f0';
          ctx.font = '10px Inter, sans-serif';
          ctx.fillText(
            `${item.chunk.title.slice(0, 18)} (${item.similarity.toFixed(2)})`,
            proj.sx + 9,
            proj.sy + 3
          );
        }
      }
    }
  }, [rot, zoom, searchResult, retrievedIds]);

  return (
    <div className="space-y-5">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="flex items-center gap-2.5">
            <Box className="h-5 w-5 text-sky-400" />
            <h2 className="text-xl font-bold tracking-tight text-white">
              3D Semantic Embeddings & RAG Context Lab
            </h2>
            <ModeBadge
              mode="real"
              detail="Real 8D cosine similarity ranking, orthonormal 3D projection, and live context-window token accounting"
            />
          </div>
          <p className="mt-1 text-xs text-slate-400">
            Drag the 3D embedding space to orbit clusters, tune Top-K & similarity thresholds, and inspect RAG context budgets.
          </p>
        </div>

        <button
          onClick={() => setAutoRotate((a) => !a)}
          className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-2 text-xs font-medium transition ${
            autoRotate
              ? 'border-sky-400/50 bg-sky-500/15 text-sky-200'
              : 'border-slate-700 bg-slate-800/80 text-slate-300'
          }`}
        >
          <RotateCw className={`h-3.5 w-3.5 ${autoRotate ? 'animate-spin' : ''}`} />
          {autoRotate ? 'Auto-Orbit On' : 'Auto-Orbit Off'}
        </button>
      </div>

      {/* KPIs */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        <MetricTile
          label="Retrieved Chunks"
          value={`${searchResult.retrieved.length} / ${searchResult.allScored.length}`}
          sub={`Top-K=${topK}, τ ≥ ${threshold.toFixed(2)}`}
          accent="sky"
        />
        <MetricTile
          label="Top Cosine Sim"
          value={(searchResult.allScored[0]?.similarity ?? 0).toFixed(4)}
          sub={searchResult.allScored[0]?.chunk.title ?? ''}
          accent="emerald"
        />
        <MetricTile
          label="Context Utilization"
          value={`${totalUsedTokens} tok`}
          sub={`${budgetPct.toFixed(1)}% of ${contextBudget} window`}
          accent={budgetPct > 85 ? 'rose' : 'violet'}
        />
        <MetricTile
          label="Embedding Dim"
          value="8D → 3D"
          sub="Orthonormal PCA basis"
          accent="amber"
        />
      </div>

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        {/* 3D Canvas */}
        <PanelCard
          title="Interactive 3D Embedding Clusters"
          subtitle="Drag to rotate • Cosine-ranked neighbors connected to QUERY"
          className="lg:col-span-7"
          rightSlot={
            <div className="flex flex-wrap gap-2">
              {(Object.keys(CLUSTER_META) as EmbeddingClusterId[]).map((cid) => (
                <span key={cid} className="inline-flex items-center gap-1 text-[10px] text-slate-300">
                  <span
                    className="h-2 w-2 rounded-full"
                    style={{ backgroundColor: CLUSTER_META[cid].color }}
                  />
                  {CLUSTER_META[cid].label.split(' ')[0]}
                </span>
              ))}
            </div>
          }
        >
          <div className="overflow-hidden rounded-lg border border-slate-800 bg-[#030611]">
            <canvas
              ref={canvasRef}
              width={620}
              height={370}
              className="h-[340px] w-full cursor-grab active:cursor-grabbing"
              onMouseDown={(e) => {
                setAutoRotate(false);
                dragRef.current = { active: true, x: e.clientX, y: e.clientY };
              }}
              onMouseMove={(e) => {
                if (!dragRef.current.active) return;
                const dx = e.clientX - dragRef.current.x;
                const dy = e.clientY - dragRef.current.y;
                dragRef.current = { active: true, x: e.clientX, y: e.clientY };
                setRot((r) => ({
                  yaw: r.yaw + dx * 0.01,
                  pitch: Math.max(-1.2, Math.min(1.2, r.pitch + dy * 0.01)),
                }));
              }}
              onMouseUp={() => {
                dragRef.current.active = false;
              }}
              onMouseLeave={() => {
                dragRef.current.active = false;
              }}
            />
          </div>

          <div className="mt-3 grid grid-cols-2 gap-4">
            <SliderControl
              label="3D Zoom"
              value={zoom}
              min={0.7}
              max={1.6}
              step={0.05}
              displayValue={`${zoom.toFixed(2)}x`}
              onChange={setZoom}
            />
            <div className="flex items-end justify-end text-[11px] text-slate-400">
              <span>cos(θ) = (q · d) / (‖q‖ ‖d‖)</span>
            </div>
          </div>
        </PanelCard>

        {/* RAG Query & Context Engineering Controls */}
        <PanelCard
          title="RAG Query & Context Engineering"
          subtitle="Live semantic vectorization & token budget"
          className="space-y-4 lg:col-span-5"
        >
          <div className="space-y-1.5">
            <label className="text-xs font-medium text-slate-300">Semantic Query</label>
            <div className="relative">
              <Search className="pointer-events-none absolute left-3 top-2.5 h-3.5 w-3.5 text-slate-400" />
              <input
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-slate-950/80 py-2 pl-8 pr-3 text-xs text-slate-100 outline-none focus:border-sky-400"
                placeholder="Enter AI engineering query..."
              />
            </div>
            <div className="flex flex-wrap gap-1.5 pt-1">
              {PRESET_QUERIES.map((pq, i) => (
                <button
                  key={i}
                  onClick={() => setQuery(pq)}
                  className="rounded border border-slate-800 bg-slate-900/70 px-2 py-0.5 text-[10px] text-slate-400 transition hover:border-sky-500/40 hover:text-sky-200"
                >
                  Preset {i + 1}
                </button>
              ))}
            </div>
          </div>

          <SliderControl
            label="Top-K Chunks"
            value={topK}
            min={1}
            max={8}
            step={1}
            onChange={setTopK}
          />
          <SliderControl
            label="Similarity Threshold (τ)"
            value={threshold}
            min={0.2}
            max={0.9}
            step={0.05}
            displayValue={threshold.toFixed(2)}
            onChange={setThreshold}
          />

          <div className="space-y-1.5">
            <div className="flex items-center justify-between text-xs">
              <span className="flex items-center gap-1.5 font-medium text-slate-300">
                <Layers className="h-3.5 w-3.5 text-violet-400" /> Context Window Budget
              </span>
              <select
                value={contextBudget}
                onChange={(e) => setContextBudget(Number(e.target.value))}
                className="rounded border border-slate-700 bg-slate-900 px-2 py-0.5 font-mono text-[11px] text-sky-300"
              >
                <option value={1024}>1,024 tok</option>
                <option value={2048}>2,048 tok</option>
                <option value={4096}>4,096 tok</option>
              </select>
            </div>
            <div className="flex h-2.5 w-full overflow-hidden rounded-full bg-slate-800">
              <div
                className="bg-slate-500"
                style={{ width: `${(systemTokens / contextBudget) * 100}%` }}
                title={`System prompt: ${systemTokens} tok`}
              />
              <div
                className="bg-gradient-to-r from-sky-400 to-violet-500 transition-all"
                style={{ width: `${(retrievedTokens / contextBudget) * 100}%` }}
                title={`Retrieved chunks: ${retrievedTokens} tok`}
              />
              <div
                className="bg-emerald-400"
                style={{ width: `${(queryTokens / contextBudget) * 100}%` }}
                title={`Query: ${queryTokens} tok`}
              />
            </div>
            <div className="flex justify-between text-[10px] text-slate-400">
              <span>System: {systemTokens}</span>
              <span className="text-sky-300">Chunks: {retrievedTokens}</span>
              <span className="text-emerald-300">Query: {queryTokens}</span>
            </div>
          </div>

          {/* Retrieved Chunks List */}
          <div className="max-h-44 space-y-2 overflow-y-auto pr-1">
            {searchResult.retrieved.length === 0 ? (
              <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3 text-center text-xs text-slate-400">
                No chunks exceed threshold τ = {threshold.toFixed(2)}. Lower τ to retrieve context.
              </div>
            ) : (
              searchResult.retrieved.map((r, i) => (
                <div
                  key={r.chunk.id}
                  className="rounded-lg border border-slate-800 bg-slate-900/65 p-2.5 text-xs"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-semibold text-slate-100">
                      #{i + 1} {r.chunk.title}
                    </span>
                    <span className="rounded bg-sky-500/15 px-1.5 py-0.5 font-mono text-[11px] font-semibold text-sky-300">
                      cos={r.similarity.toFixed(3)}
                    </span>
                  </div>
                  <p className="mt-1 text-[11px] leading-relaxed text-slate-400">{r.chunk.text}</p>
                </div>
              ))
            )}
          </div>
        </PanelCard>
      </div>
    </div>
  );
};
