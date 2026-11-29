import React, { useState } from 'react';
import {
  Network,
  Sparkles,
  Box,
  Bot,
  BarChart3,
  Activity,
  Cpu,
  Layers,
} from 'lucide-react';
import { NeuralNetLab } from './modules/NeuralNetLab';
import { GenerativeLab } from './modules/GenerativeLab';
import { EmbeddingsRagLab } from './modules/EmbeddingsRagLab';
import { AgentMcpStudio } from './modules/AgentMcpStudio';
import { EvaluationLab } from './modules/EvaluationLab';
import { LlmOpsAnalytics } from './modules/LlmOpsAnalytics';

type ModuleId = 'neural' | 'generative' | 'embeddings' | 'agents' | 'evaluation' | 'llmops';

interface NavItem {
  id: ModuleId;
  label: string;
  short: string;
  tag: 'Real' | 'Hybrid' | 'Sim';
  icon: React.ComponentType<{ className?: string }>;
}

const NAV_ITEMS: NavItem[] = [
  { id: 'neural', label: 'Neural Net & Training', short: 'Neural Net', tag: 'Real', icon: Network },
  { id: 'generative', label: 'GenAI & Decoding', short: 'GenAI', tag: 'Hybrid', icon: Sparkles },
  { id: 'embeddings', label: '3D Embeddings & RAG', short: '3D RAG', tag: 'Real', icon: Box },
  { id: 'agents', label: 'Agentic AI & MCP', short: 'Agents', tag: 'Sim', icon: Bot },
  { id: 'evaluation', label: 'Eval & Confusion Matrix', short: 'Eval', tag: 'Real', icon: BarChart3 },
  { id: 'llmops', label: 'LLMOps & MLOps', short: 'LLMOps', tag: 'Hybrid', icon: Activity },
];

export function App() {
  const [activeModule, setActiveModule] = useState<ModuleId>('neural');

  return (
    <div className="bg-neural-grid min-h-screen text-slate-100 flex flex-col lg:flex-row">
      {/* Sidebar Rail (Desktop) */}
      <aside className="hidden lg:flex lg:w-68 lg:flex-col lg:border-r lg:border-slate-800/80 lg:bg-[#050917]/90 lg:backdrop-blur-xl">
        <div className="flex items-center gap-3 border-b border-slate-800/80 px-5 py-4">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-sky-500 to-violet-600 shadow-lg shadow-sky-500/25">
            <Cpu className="h-5 w-5 text-white" />
          </div>
          <div>
            <div className="text-sm font-bold tracking-tight text-white">NeuralOps AI</div>
            <div className="text-[10px] font-medium uppercase tracking-widest text-sky-400">
              Engineering Studio
            </div>
          </div>
        </div>

        <nav className="flex-1 space-y-1.5 px-3 py-4">
          <div className="px-2 pb-1 text-[10px] font-semibold uppercase tracking-wider text-slate-500">
            Research & Lab Modules
          </div>
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeModule === item.id;
            return (
              <button
                key={item.id}
                onClick={() => setActiveModule(item.id)}
                className={`flex w-full items-center justify-between rounded-xl px-3 py-2.5 text-left text-xs font-medium transition ${
                  active
                    ? 'border border-sky-400/35 bg-gradient-to-r from-sky-500/15 to-violet-500/15 text-white shadow-sm'
                    : 'border border-transparent text-slate-400 hover:bg-slate-900/70 hover:text-slate-200'
                }`}
              >
                <span className="flex items-center gap-2.5">
                  <Icon className={`h-4 w-4 ${active ? 'text-sky-400' : 'text-slate-500'}`} />
                  {item.label}
                </span>
                <span
                  className={`rounded px-1.5 py-0.5 font-mono text-[9px] font-semibold ${
                    item.tag === 'Real'
                      ? 'bg-emerald-500/15 text-emerald-300'
                      : item.tag === 'Sim'
                        ? 'bg-violet-500/15 text-violet-300'
                        : 'bg-sky-500/15 text-sky-300'
                  }`}
                >
                  {item.tag}
                </span>
              </button>
            );
          })}
        </nav>

        <div className="border-t border-slate-800/80 p-4 text-[11px] text-slate-400">
          <div className="flex items-center gap-1.5 font-semibold text-slate-300">
            <Layers className="h-3.5 w-3.5 text-violet-400" />
            Transparency Legend
          </div>
          <p className="mt-1.5 leading-relaxed text-slate-500">
            Every module explicitly tags <span className="text-emerald-300">Real</span> in-browser math vs{' '}
            <span className="text-violet-300">Simulated</span> orchestration & telemetry.
          </p>
        </div>
      </aside>

      {/* Main Content Area */}
      <div className="flex flex-1 flex-col min-w-0">
        {/* Top Mobile/Tablet Header + Nav */}
        <header className="sticky top-0 z-20 border-b border-slate-800/80 bg-[#050917]/90 px-4 py-3 backdrop-blur-xl lg:px-7">
          <div className="flex items-center justify-between gap-3">
            <div className="flex items-center gap-2.5 lg:hidden">
              <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-gradient-to-br from-sky-500 to-violet-600">
                <Cpu className="h-4 w-4 text-white" />
              </div>
              <span className="text-sm font-bold text-white">NeuralOps AI</span>
            </div>

            <div className="hidden items-center gap-2 text-xs text-slate-400 lg:flex">
              <span className="inline-block h-2 w-2 rounded-full bg-emerald-400 shadow-[0_0_8px_#34d399]" />
              <span>Studio Runtime Active</span>
              <span className="text-slate-700">|</span>
              <span className="font-mono text-[11px] text-slate-300">
                Client-Side TypeScript ML & Math Engine
              </span>
            </div>

            <div className="flex items-center gap-2 text-[11px] font-mono text-slate-400">
              <span className="rounded-md border border-slate-800 bg-slate-900/80 px-2.5 py-1">
                v1.0 • Portfolio Lab
              </span>
            </div>
          </div>

          {/* Mobile horizontal tabs */}
          <div className="mt-3 flex gap-1.5 overflow-x-auto pb-1 lg:hidden">
            {NAV_ITEMS.map((item) => {
              const Icon = item.icon;
              const active = activeModule === item.id;
              return (
                <button
                  key={item.id}
                  onClick={() => setActiveModule(item.id)}
                  className={`inline-flex shrink-0 items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium ${
                    active
                      ? 'border-sky-400/50 bg-sky-500/15 text-white'
                      : 'border-slate-800 bg-slate-900/70 text-slate-400'
                  }`}
                >
                  <Icon className="h-3.5 w-3.5" />
                  {item.short}
                </button>
              );
            })}
          </div>
        </header>

        <main className="mx-auto w-full max-w-7xl flex-1 p-4 sm:p-6 lg:p-7">
          {activeModule === 'neural' && <NeuralNetLab />}
          {activeModule === 'generative' && <GenerativeLab />}
          {activeModule === 'embeddings' && <EmbeddingsRagLab />}
          {activeModule === 'agents' && <AgentMcpStudio />}
          {activeModule === 'evaluation' && <EvaluationLab />}
          {activeModule === 'llmops' && <LlmOpsAnalytics />}
        </main>
      </div>
    </div>
  );
}

export default App;
