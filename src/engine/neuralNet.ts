export type ActivationType = 'tanh' | 'relu' | 'sigmoid';
export type DatasetType = 'spiral' | 'xor' | 'circle' | 'moons';

export interface DataPoint {
  x: number;
  y: number;
  label: 0 | 1;
}

export interface NetworkConfig {
  hiddenLayers: number[];
  activation: ActivationType;
  learningRate: number;
}

export interface TrainingMetrics {
  epoch: number;
  trainLoss: number;
  valLoss: number;
  trainAcc: number;
  valAcc: number;
}

function activate(x: number, type: ActivationType): number {
  if (type === 'relu') return x > 0 ? x : 0.01 * x; // Leaky ReLU prevents dead neurons
  if (type === 'tanh') return Math.tanh(x);
  return 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, x))));
}

function activateDeriv(activatedVal: number, preAct: number, type: ActivationType): number {
  if (type === 'relu') return preAct > 0 ? 1 : 0.01;
  if (type === 'tanh') return 1 - activatedVal * activatedVal;
  return activatedVal * (1 - activatedVal);
}

function sigmoid(x: number): number {
  return 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, x))));
}

export function generateDataset(type: DatasetType, count = 180): { train: DataPoint[]; val: DataPoint[] } {
  const points: DataPoint[] = [];
  const half = Math.floor(count / 2);

  // Deterministic pseudo-random generator for reproducible datasets
  let seed = type === 'spiral' ? 42 : type === 'xor' ? 101 : type === 'circle' ? 77 : 202;
  const rand = () => {
    seed = (seed * 1664525 + 1013904223) % 4294967296;
    return seed / 4294967296;
  };
  const randn = () => {
    const u1 = Math.max(1e-6, rand());
    const u2 = rand();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  };

  if (type === 'spiral') {
    for (let c = 0; c < 2; c++) {
      for (let i = 0; i < half; i++) {
        const r = (i / half) * 0.85 + 0.05;
        const t = (1.75 * i) / half * 2 * Math.PI + (c === 1 ? Math.PI : 0);
        const x = r * Math.sin(t) + randn() * 0.06;
        const y = r * Math.cos(t) + randn() * 0.06;
        points.push({ x: Math.max(-1, Math.min(1, x)), y: Math.max(-1, Math.min(1, y)), label: c as 0 | 1 });
      }
    }
  } else if (type === 'xor') {
    for (let i = 0; i < count; i++) {
      const qx = rand() > 0.5 ? 1 : -1;
      const qy = rand() > 0.5 ? 1 : -1;
      const x = qx * (0.18 + rand() * 0.68) + randn() * 0.05;
      const y = qy * (0.18 + rand() * 0.68) + randn() * 0.05;
      const label: 0 | 1 = qx * qy > 0 ? 1 : 0;
      points.push({ x: Math.max(-1, Math.min(1, x)), y: Math.max(-1, Math.min(1, y)), label });
    }
  } else if (type === 'circle') {
    for (let i = 0; i < half; i++) {
      const r = rand() * 0.42;
      const a = rand() * 2 * Math.PI;
      points.push({ x: r * Math.cos(a), y: r * Math.sin(a), label: 1 });
    }
    for (let i = 0; i < half; i++) {
      const r = 0.62 + rand() * 0.32;
      const a = rand() * 2 * Math.PI;
      points.push({ x: r * Math.cos(a), y: r * Math.sin(a), label: 0 });
    }
  } else {
    // Two moons
    for (let i = 0; i < half; i++) {
      const a = (i / half) * Math.PI;
      const x = Math.cos(a) * 0.6 - 0.2 + randn() * 0.06;
      const y = Math.sin(a) * 0.6 - 0.1 + randn() * 0.06;
      points.push({ x: Math.max(-1, Math.min(1, x)), y: Math.max(-1, Math.min(1, y)), label: 0 });
    }
    for (let i = 0; i < half; i++) {
      const a = (i / half) * Math.PI;
      const x = 0.2 - Math.cos(a) * 0.6 + randn() * 0.06;
      const y = 0.1 - Math.sin(a) * 0.6 + 0.15 + randn() * 0.06;
      points.push({ x: Math.max(-1, Math.min(1, x)), y: Math.max(-1, Math.min(1, y)), label: 1 });
    }
  }

  // Shuffle deterministically
  for (let i = points.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [points[i], points[j]] = [points[j], points[i]];
  }

  const splitIdx = Math.floor(points.length * 0.8);
  return {
    train: points.slice(0, splitIdx),
    val: points.slice(splitIdx),
  };
}

export class MLPNetwork {
  public layerSizes: number[];
  public weights: number[][][]; // [layer][to][from]
  public biases: number[][]; // [layer][to]
  public activations: number[][]; // [layer][neuron]
  public preActivations: number[][];
  public activationType: ActivationType;
  public learningRate: number;
  public epoch = 0;

  constructor(config: NetworkConfig) {
    this.layerSizes = [2, ...config.hiddenLayers, 1];
    this.activationType = config.activation;
    this.learningRate = config.learningRate;
    this.weights = [];
    this.biases = [];
    this.activations = this.layerSizes.map((n) => new Array(n).fill(0));
    this.preActivations = this.layerSizes.map((n) => new Array(n).fill(0));
    this.initWeights();
  }

  private initWeights(): void {
    this.weights = [];
    this.biases = [];
    for (let l = 1; l < this.layerSizes.length; l++) {
      const prevSize = this.layerSizes[l - 1];
      const currSize = this.layerSizes[l];
      const scale = Math.sqrt(2 / (prevSize + currSize));
      const layerW: number[][] = [];
      const layerB: number[] = [];
      for (let i = 0; i < currSize; i++) {
        const row: number[] = [];
        for (let j = 0; j < prevSize; j++) {
          row.push((Math.random() * 2 - 1) * scale * 1.4);
        }
        layerW.push(row);
        layerB.push((Math.random() * 2 - 1) * 0.15);
      }
      this.weights.push(layerW);
      this.biases.push(layerB);
    }
  }

  public getParameterCount(): number {
    let count = 0;
    for (let l = 0; l < this.weights.length; l++) {
      count += this.weights[l].length * this.weights[l][0].length + this.biases[l].length;
    }
    return count;
  }

  public forward(x: number, y: number): number {
    this.activations[0][0] = x;
    this.activations[0][1] = y;

    for (let l = 0; l < this.weights.length; l++) {
      const isOutput = l === this.weights.length - 1;
      const prevAct = this.activations[l];
      const currAct = this.activations[l + 1];
      const currPre = this.preActivations[l + 1];

      for (let i = 0; i < currAct.length; i++) {
        let sum = this.biases[l][i];
        const wRow = this.weights[l][i];
        for (let j = 0; j < prevAct.length; j++) {
          sum += wRow[j] * prevAct[j];
        }
        currPre[i] = sum;
        currAct[i] = isOutput ? sigmoid(sum) : activate(sum, this.activationType);
      }
    }
    return this.activations[this.activations.length - 1][0];
  }

  public trainEpoch(trainData: DataPoint[], valData: DataPoint[]): TrainingMetrics {
    const lr = this.learningRate;
    const numWeightLayers = this.weights.length;

    // Accumulate gradients over mini-batches of size 16
    const batchSize = 16;
    for (let start = 0; start < trainData.length; start += batchSize) {
      const end = Math.min(start + batchSize, trainData.length);
      const actualBatch = end - start;

      const gradW: number[][][] = this.weights.map((layer) =>
        layer.map((row) => new Array(row.length).fill(0))
      );
      const gradB: number[][] = this.biases.map((b) => new Array(b.length).fill(0));

      for (let idx = start; idx < end; idx++) {
        const pt = trainData[idx];
        const pred = this.forward(pt.x, pt.y);

        // Binary cross-entropy + sigmoid derivative simplifies to (pred - y)
        let deltas: number[] = [pred - pt.label];

        for (let l = numWeightLayers - 1; l >= 0; l--) {
          const prevAct = this.activations[l];
          const nextDeltas = new Array(prevAct.length).fill(0);

          for (let i = 0; i < deltas.length; i++) {
            const d = Math.max(-5, Math.min(5, deltas[i]));
            gradB[l][i] += d;
            for (let j = 0; j < prevAct.length; j++) {
              gradW[l][i][j] += d * prevAct[j];
              if (l > 0) {
                nextDeltas[j] += d * this.weights[l][i][j];
              }
            }
          }

          if (l > 0) {
            for (let j = 0; j < prevAct.length; j++) {
              nextDeltas[j] *= activateDeriv(
                this.activations[l][j],
                this.preActivations[l][j],
                this.activationType
              );
            }
            deltas = nextDeltas;
          }
        }
      }

      // Apply gradient step with slight L2 regularization
      const l2 = 0.0005;
      for (let l = 0; l < numWeightLayers; l++) {
        for (let i = 0; i < this.weights[l].length; i++) {
          this.biases[l][i] -= lr * (gradB[l][i] / actualBatch);
          for (let j = 0; j < this.weights[l][i].length; j++) {
            const g = gradW[l][i][j] / actualBatch + l2 * this.weights[l][i][j];
            this.weights[l][i][j] -= lr * g;
          }
        }
      }
    }

    this.epoch += 1;
    const trainEval = this.evaluate(trainData);
    const valEval = this.evaluate(valData);

    // Restore activations on a representative point for display
    if (trainData.length > 0) {
      this.forward(trainData[0].x, trainData[0].y);
    }

    return {
      epoch: this.epoch,
      trainLoss: trainEval.loss,
      valLoss: valEval.loss,
      trainAcc: trainEval.acc,
      valAcc: valEval.acc,
    };
  }

  public evaluate(data: DataPoint[]): { loss: number; acc: number } {
    let totalLoss = 0;
    let correct = 0;
    const eps = 1e-7;
    for (const pt of data) {
      const p = Math.max(eps, Math.min(1 - eps, this.forward(pt.x, pt.y)));
      totalLoss += -(pt.label * Math.log(p) + (1 - pt.label) * Math.log(1 - p));
      if ((p >= 0.5 ? 1 : 0) === pt.label) correct++;
    }
    return {
      loss: totalLoss / Math.max(1, data.length),
      acc: correct / Math.max(1, data.length),
    };
  }
}
