# NeuralOps AI — Intelligent AI Engineering Studio

[![Live Demo](https://img.shields.io/badge/Demo-Live_on_Vercel-38bdf8?style=for-the-badge&logo=vercel&logoColor=white)](https://neuralops-ai-delta.vercel.app)
[![React](https://img.shields.io/badge/React_18-20232A?style=for-the-badge&logo=react&logoColor=61DAFB)](https://react.dev/)
[![TypeScript](https://img.shields.io/badge/TypeScript_5-007ACC?style=for-the-badge&logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![Vite](https://img.shields.io/badge/Vite_6-646CFF?style=for-the-badge&logo=vite&logoColor=white)](https://vitejs.dev/)
[![TailwindCSS](https://img.shields.io/badge/Tailwind_CSS_4-38B2AC?style=for-the-badge&logo=tailwind-css&logoColor=white)](https://tailwindcss.com/)

**NeuralOps AI** is an interactive, browser-based AI research and engineering laboratory designed to demonstrate modern artificial intelligence concepts with real mathematical computation, interactive visual simulations, and engineering telemetry.

🌐 **Live Demo:** [https://neuralops-ai-delta.vercel.app](https://neuralops-ai-delta.vercel.app)

---

## 🔬 Interactive Research Modules

### 1. Neural Network & Backpropagation Lab *(Real In-Browser Math)*
- **Real-Time MLP Backprop**: Multi-Layer Perceptron trained client-side via mini-batch SGD with binary cross-entropy loss.
- **2D Decision Manifold**: Real-time rendering of decision boundaries across Spiral, XOR, Concentric Circles, and Two Moons datasets.
- **Topology & Activation**: Interactive layer configuration, learning rate tuning, and activations (`tanh`, `ReLU`, `sigmoid`).
- **Live Weight Topology**: Visual edge thicknesses proportional to dynamic weight magnitudes ($|w|$) and colors by sign.
- **Loss Trajectory**: Real-time loss and holdout validation accuracy convergence curves.

### 2. Generative AI & Decoding Lab *(Hybrid Real Softmax + Logit Math)*
- **Decoding Hyperparameters**: Real-time logit scaling via temperature $T$, Top-K truncation, and Top-P (nucleus) sampling.
- **Information Theory**: Exact live calculations for Shannon Entropy $H(P) = -\sum p \log_2(p)$ and Perplexity $2^H$.
- **Nucleus Renormalization**: Step-by-step visual distribution showing pruned vs. active tokens with cumulative probabilities.
- **Token Sampling Engine**: Interactive stochastic sampling directly from the active renormalized distribution.

### 3. 3D Semantic Embeddings & RAG Context Lab *(Real 8D Vector Math)*
- **Interactive 3D Projection**: 8D semantic vectors projected onto an orthonormal 3D coordinate space with mouse drag-to-orbit controls.
- **Cosine Similarity Ranking**: Real cosine similarity calculations connecting query vectors to Top-K nearest chunk neighbors.
- **Context Budget Engineering**: Live token accounting (system prompt, retrieved chunks, query) against configurable context windows (1k, 2k, 4k).

### 4. Agentic AI & MCP Protocol Studio *(Simulated Architecture)*
- **Multi-Agent DAG**: Visualizes Planner $\to$ RAG Agent $\to$ Eval Analyst $\to$ Critic $\to$ Synthesizer execution flows.
- **Model Context Protocol (MCP)**: Step-by-step inspector for JSON-RPC 2.0 tool requests, tool schemas, and responses.
- **Critic Verification**: Adjustable strictness threshold gating autonomous transitions.

### 5. Model Evaluation & Confusion Matrix Lab *(Real Statistical Math)*
- **Interactive Operating Threshold**: Dynamic threshold sweep ($\tau \in [0.05, 0.95]$) over 160 test sample logits.
- **Confusion Matrix**: Live 2x2 matrix calculating exact True Positives, False Positives, False Negatives, and True Negatives.
- **Full Metric Suite**: Precision, Recall (TPR), Specificity (TNR), F1-Score, and Matthews Correlation Coefficient (MCC).
- **ROC-AUC & PR-AUC**: Trapezoidal numerical integration of ROC and Precision-Recall curves with current operating point tracking.

### 6. LLMOps & MLOps Production Analytics *(Hybrid Hardware Math)*
- **Hardware Capacity Equations**: Real VRAM calculations for 7.2B models across FP16, INT8 SmoothQuant, and INT4 AWQ.
- **Financial & Throughput Modeling**: Dynamic token generation rates and daily cloud inference cost projections.
- **Live Latency Telemetry**: Simulated streaming P50 and P95 latency series with automated SLO guardrail alerts.

---

## 🛠️ Tech Stack & Architecture

- **UI / Frontend**: React 18, Vite 6, Tailwind CSS 4, Lucide React
- **Design System**: Futuristic dark theme (`#040712`), electric blue (`#38bdf8`), and neon violet (`#a855f7`) with custom glassmorphism panels.
- **Pure Client Math**: Pure TypeScript engines in `src/engine/` (`neuralNet.ts`, `llmMath.ts`, `embeddings.ts`, `evaluation.ts`) — runs anywhere with zero heavy Python or native binary dependencies.

---

## 🚀 Getting Started

### Prerequisites
- Node.js 18+
- npm or pnpm

### Installation
```bash
# Clone repository
git clone https://github.com/ihebhafsia/neuralops-ai.git
cd neuralops-ai

# Install dependencies
npm install

# Start local development server
npm run dev
```

Visit `http://localhost:5173` in your browser.

### Production Build
```bash
npm run build
```

---

## 📄 License
MIT License. Built for portfolio & AI engineering demonstrations.
