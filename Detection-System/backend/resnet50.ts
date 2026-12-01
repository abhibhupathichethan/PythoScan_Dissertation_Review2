import fs from 'fs';
import path from 'path';
import { pathToFileURL } from 'url';
import JSZip from 'jszip';
import sharp from 'sharp';
import * as tf from '@tensorflow/tfjs';
import '@tensorflow/tfjs-backend-wasm';
import { setWasmPaths } from '@tensorflow/tfjs-backend-wasm';
import {
  PLANT_VILLAGE_CLASSES,
  PLANT_VILLAGE_CLASS_MAP,
} from '../shared/plantVillage.ts';
import type { ConfidenceTier } from '../shared/types/diagnostics.ts';

interface NpyMeta {
  shape: number[];
  data: Float32Array;
}

interface ConvWeights {
  kernel: tf.Tensor4D;
  bias: tf.Tensor1D;
}

interface BnWeights {
  scale: tf.Tensor1D; // gamma / sqrt(var + eps)
  offset: tf.Tensor1D; // beta - mean * scale
}

interface BottleneckBlockWeights {
  conv1: ConvWeights;
  bn1: BnWeights;
  conv2: ConvWeights;
  bn2: BnWeights;
  conv3: ConvWeights;
  bn3: BnWeights;
  conv0?: ConvWeights;
  bn0?: BnWeights;
}

interface ResNet50ModelWeights {
  stemConv: ConvWeights;
  stemBn: BnWeights;
  stages: BottleneckBlockWeights[][];
  headDenseKernel: tf.Tensor2D;
  headDenseBias: tf.Tensor1D;
  predKernel: tf.Tensor2D;
  predBias: tf.Tensor1D;
  headDenseKernelArr: Float32Array;
  predKernelArr: Float32Array;
  trainedClassCount: number;
  catalogClassCount: number;
  trainedMask: Uint8Array;
  temperature: number;
}

export interface ResNetPredictionOutput {
  predictedClass: string;
  readablePrediction: string;
  crop: string;
  conditionName: string;
  pathogen: string;
  isHealthy: boolean;
  confidence: number;
  topMargin: number;
  viewAgreement: number;
  normalizedEntropy: number;
  confidenceTier: ConfidenceTier;
  abstainRecommended: boolean;
  trainedClassCount: number;
  catalogClassCount: number;
  topPredictions: Array<{ classId: string; probability: number }>;
  gradCamGrid: number[]; // 28x28 flattened row-major [0..1]
  gradCamGridSize: number;
  leafCoverageEstimate: number;
  visualObservations: string[];
  inferenceMs: number;
  imageWidth: number;
  imageHeight: number;
}

const BN_EPSILON = 1.001e-5;
const NUM_CLASSES = PLANT_VILLAGE_CLASSES.length;
const BASE_NPZ_CLASSES = 38;

let cachedWeightsPromise: Promise<ResNet50ModelWeights> | null = null;

function parseNpyFloat32(buffer: Buffer): NpyMeta {
  const major = buffer[6];
  let headerLen: number;
  let dataStart: number;
  if (major === 1) {
    headerLen = buffer.readUInt16LE(8);
    dataStart = 10 + headerLen;
  } else {
    headerLen = buffer.readUInt32LE(8);
    dataStart = 12 + headerLen;
  }

  const headerStr = buffer.subarray(major === 1 ? 10 : 12, dataStart).toString('latin1');
  const shapeMatch = headerStr.match(/'shape':\s*\(([^)]*)\)/);
  const shape = shapeMatch
    ? shapeMatch[1]
        .split(',')
        .map((s) => s.trim())
        .filter(Boolean)
        .map((n) => Number(n))
    : [];

  const rawSlice = buffer.subarray(dataStart);
  const alignedCopy = new Uint8Array(rawSlice.length);
  alignedCopy.set(rawSlice);
  const data = new Float32Array(alignedCopy.buffer);

  return { shape, data };
}

function makeConv(arrays: NpyMeta[], idx: number): { conv: ConvWeights; next: number } {
  const k = arrays[idx];
  const b = arrays[idx + 1];
  const kernel = tf.tensor4d(
    k.data,
    k.shape as [number, number, number, number]
  );
  const bias = tf.tensor1d(b.data);
  return { conv: { kernel, bias }, next: idx + 2 };
}

function makeBn(arrays: NpyMeta[], idx: number): { bn: BnWeights; next: number } {
  const gamma = arrays[idx].data;
  const beta = arrays[idx + 1].data;
  const mean = arrays[idx + 2].data;
  const variance = arrays[idx + 3].data;

  const len = gamma.length;
  const scaleArr = new Float32Array(len);
  const offsetArr = new Float32Array(len);

  // Pre-fold BatchNorm inference: y = x * scale + offset
  for (let i = 0; i < len; i++) {
    const s = gamma[i] / Math.sqrt(variance[i] + BN_EPSILON);
    scaleArr[i] = s;
    offsetArr[i] = beta[i] - mean[i] * s;
  }

  return {
    bn: {
      scale: tf.tensor1d(scaleArr),
      offset: tf.tensor1d(offsetArr),
    },
    next: idx + 4,
  };
}

function parseBlock(
  arrays: NpyMeta[],
  startIdx: number,
  hasShortcut: boolean
): { block: BottleneckBlockWeights; next: number } {
  let idx = startIdx;
  const c1 = makeConv(arrays, idx);
  idx = c1.next;
  const b1 = makeBn(arrays, idx);
  idx = b1.next;

  const c2 = makeConv(arrays, idx);
  idx = c2.next;
  const b2 = makeBn(arrays, idx);
  idx = b2.next;

  let conv0: ConvWeights | undefined;
  let bn0: BnWeights | undefined;
  if (hasShortcut) {
    const c0 = makeConv(arrays, idx);
    conv0 = c0.conv;
    idx = c0.next;
  }

  const c3 = makeConv(arrays, idx);
  idx = c3.next;

  if (hasShortcut) {
    const b0 = makeBn(arrays, idx);
    bn0 = b0.bn;
    idx = b0.next;
  }

  const b3 = makeBn(arrays, idx);
  idx = b3.next;

  return {
    block: {
      conv1: c1.conv,
      bn1: b1.bn,
      conv2: c2.conv,
      bn2: b2.bn,
      conv3: c3.conv,
      bn3: b3.bn,
      conv0,
      bn0,
    },
    next: idx,
  };
}

async function initBackend(): Promise<void> {
  try {
    const wasmDir = path.resolve(
      process.cwd(),
      'node_modules/@tensorflow/tfjs-backend-wasm/dist/'
    );
    if (fs.existsSync(wasmDir)) {
      const dirUrl = pathToFileURL(wasmDir).href;
      setWasmPaths(dirUrl.endsWith('/') ? dirUrl : `${dirUrl}/`);
    }
    await tf.setBackend('wasm');
    await tf.ready();
  } catch {
    await tf.setBackend('cpu');
    await tf.ready();
  }
}

const WEIGHTS_URL =
  'https://raw.githubusercontent.com/Ishaaq09/Automated_plant_disease_detection_using_Deep_Learning_and_Transfer_Learning/main/resnet_weights.npz';

export function getHeadLayoutInfo(): {
  trainedClassCount: number;
  catalogClassCount: number;
  headFilePresent: boolean;
  weightsFilePresent: boolean;
} {
  const ftWeightsPath = path.resolve(process.cwd(), 'models/resnet_weights_finetuned.npz');
  const weightsPath = path.resolve(process.cwd(), 'models/resnet_weights.npz');
  const ftPath = path.resolve(process.cwd(), 'models/resnet_head_finetuned.bin');
  const expectedBytes = (2048 * 256 + 256 + 256 * NUM_CLASSES + NUM_CLASSES) * 4;
  let trainedClassCount = BASE_NPZ_CLASSES;
  const headFilePresent = fs.existsSync(ftPath);
  if (headFilePresent && fs.statSync(ftPath).size === expectedBytes) {
    trainedClassCount = NUM_CLASSES;
    const calibPath = path.resolve(process.cwd(), 'models/calibration.json');
    if (fs.existsSync(calibPath)) {
      try {
        const parsed = JSON.parse(fs.readFileSync(calibPath, 'utf-8')) as {
          maskedClassIndices?: number[];
        };
        if (Array.isArray(parsed.maskedClassIndices)) {
          const validMasked = parsed.maskedClassIndices.filter(
            (i) => Number.isInteger(i) && i >= 0 && i < NUM_CLASSES
          );
          trainedClassCount = Math.max(1, NUM_CLASSES - validMasked.length);
        }
      } catch {
        // Ignore malformed optional calibration file
      }
    }
  }
  const weightsFilePresent =
    (fs.existsSync(ftWeightsPath) && fs.statSync(ftWeightsPath).size > 50_000_000) ||
    (fs.existsSync(weightsPath) && fs.statSync(weightsPath).size > 50_000_000);
  return {
    trainedClassCount,
    catalogClassCount: NUM_CLASSES,
    headFilePresent,
    weightsFilePresent,
  };
}

async function ensureWeightsFile(weightsPath: string): Promise<void> {
  if (fs.existsSync(weightsPath) && fs.statSync(weightsPath).size > 50_000_000) {
    return;
  }
  fs.mkdirSync(path.dirname(weightsPath), { recursive: true });
  console.log('[ResNet50] Downloading trained ResNet50 weights (~93 MB)...');
  const res = await fetch(WEIGHTS_URL);
  if (!res.ok) {
    throw new Error(
      `Failed to download ResNet50 weights (${res.status} ${res.statusText}).`
    );
  }
  const buf = Buffer.from(await res.arrayBuffer());
  const tmpPath = `${weightsPath}.tmp`;
  fs.writeFileSync(tmpPath, buf);
  fs.renameSync(tmpPath, weightsPath);
  console.log('[ResNet50] Weights downloaded to', weightsPath);
}

export async function loadResNet50Model(): Promise<ResNet50ModelWeights> {
  if (cachedWeightsPromise) {
    return cachedWeightsPromise;
  }

  cachedWeightsPromise = (async () => {
    try {
      await initBackend();

      const ftWeightsPath = path.resolve(process.cwd(), 'models/resnet_weights_finetuned.npz');
      const baseWeightsPath = path.resolve(process.cwd(), 'models/resnet_weights.npz');
      let weightsPath = baseWeightsPath;
      if (fs.existsSync(ftWeightsPath) && fs.statSync(ftWeightsPath).size > 50_000_000) {
        weightsPath = ftWeightsPath;
        console.log('[ResNet50] Using locally fine-tuned backbone archive:', ftWeightsPath);
      } else {
        await ensureWeightsFile(baseWeightsPath);
      }

      const zipBuffer = fs.readFileSync(weightsPath);
      const zip = await JSZip.loadAsync(zipBuffer);

      const arrays: NpyMeta[] = [];
      for (let i = 0; i < 322; i++) {
        const entry = zip.file(`arr_${i}.npy`);
        if (!entry) {
          throw new Error(`Missing arr_${i}.npy inside resnet_weights.npz`);
        }
        const buf = await entry.async('nodebuffer');
        arrays.push(parseNpyFloat32(buf));
      }

      let idx = 0;
      const stemC = makeConv(arrays, idx);
      idx = stemC.next;
      const stemB = makeBn(arrays, idx);
      idx = stemB.next;

      const stageBlockCounts = [3, 4, 6, 3];
      const stages: BottleneckBlockWeights[][] = [];

      for (const count of stageBlockCounts) {
        const stageBlocks: BottleneckBlockWeights[] = [];
        for (let b = 0; b < count; b++) {
          const parsed = parseBlock(arrays, idx, b === 0);
          stageBlocks.push(parsed.block);
          idx = parsed.next;
        }
        stages.push(stageBlocks);
      }

      let hdKernelData = arrays[idx++].data; // (2048, 256)
      let hdBiasData = arrays[idx++].data; // (256,)
      const npzPredKernel = arrays[idx++].data; // (256, 38)
      const npzPredBias = arrays[idx++].data; // (38,)

      let predKernelData = new Float32Array(256 * NUM_CLASSES);
      let predBiasData = new Float32Array(NUM_CLASSES);
      for (let r = 0; r < 256; r++) {
        for (let c = 0; c < BASE_NPZ_CLASSES; c++) {
          predKernelData[r * NUM_CLASSES + c] = npzPredKernel[r * BASE_NPZ_CLASSES + c];
        }
      }
      for (let c = 0; c < BASE_NPZ_CLASSES; c++) {
        predBiasData[c] = npzPredBias[c];
      }

      let trainedClassCount = BASE_NPZ_CLASSES;

      // Load multi-domain fine-tuned classifier head if present
      const ftPath = path.resolve(process.cwd(), 'models/resnet_head_finetuned.bin');
      if (fs.existsSync(ftPath)) {
        const ftBuf = fs.readFileSync(ftPath);
        const expectedBytes = (2048 * 256 + 256 + 256 * NUM_CLASSES + NUM_CLASSES) * 4;
        const legacyBytes = (2048 * 256 + 256 + 256 * BASE_NPZ_CLASSES + BASE_NPZ_CLASSES) * 4;
        if (ftBuf.byteLength === expectedBytes) {
          const aligned = new Uint8Array(ftBuf.byteLength);
          aligned.set(ftBuf);
          const f32 = new Float32Array(aligned.buffer);
          let off = 0;
          hdKernelData = f32.slice(off, off + 2048 * 256);
          off += 2048 * 256;
          hdBiasData = f32.slice(off, off + 256);
          off += 256;
          predKernelData = f32.slice(off, off + 256 * NUM_CLASSES);
          off += 256 * NUM_CLASSES;
          predBiasData = f32.slice(off, off + NUM_CLASSES);
          trainedClassCount = NUM_CLASSES;
          console.log(`[ResNet50] Loaded multi-domain fine-tuned ${NUM_CLASSES}-class classifier head.`);
        } else if (ftBuf.byteLength === legacyBytes) {
          const aligned = new Uint8Array(ftBuf.byteLength);
          aligned.set(ftBuf);
          const f32 = new Float32Array(aligned.buffer);
          let off = 0;
          hdKernelData = f32.slice(off, off + 2048 * 256);
          off += 2048 * 256;
          hdBiasData = f32.slice(off, off + 256);
          off += 256;
          const legacyPredW = f32.slice(off, off + 256 * BASE_NPZ_CLASSES);
          off += 256 * BASE_NPZ_CLASSES;
          const legacyPredB = f32.slice(off, off + BASE_NPZ_CLASSES);
          for (let r = 0; r < 256; r++) {
            for (let c = 0; c < BASE_NPZ_CLASSES; c++) {
              predKernelData[r * NUM_CLASSES + c] = legacyPredW[r * BASE_NPZ_CLASSES + c];
            }
          }
          for (let c = 0; c < BASE_NPZ_CLASSES; c++) {
            predBiasData[c] = legacyPredB[c];
          }
          trainedClassCount = BASE_NPZ_CLASSES;
          console.log('[ResNet50] Loaded legacy 38-class head into expanded 47-class catalog (untrained classes masked from softmax).');
        }
      }

      let temperature = 1.0;
      const trainedMask = new Uint8Array(NUM_CLASSES);
      for (let c = 0; c < trainedClassCount; c++) {
        trainedMask[c] = 1;
      }
      const calibPath = path.resolve(process.cwd(), 'models/calibration.json');
      if (fs.existsSync(calibPath)) {
        try {
          const parsed = JSON.parse(fs.readFileSync(calibPath, 'utf-8')) as {
            temperature?: number;
            maskedClassIndices?: number[];
          };
          if (
            typeof parsed.temperature === 'number' &&
            Number.isFinite(parsed.temperature) &&
            parsed.temperature >= 0.25 &&
            parsed.temperature <= 5.0
          ) {
            temperature = parsed.temperature;
            console.log(`[ResNet50] Loaded calibration temperature T=${temperature.toFixed(3)}.`);
          }
          if (trainedClassCount === NUM_CLASSES && Array.isArray(parsed.maskedClassIndices)) {
            let unmaskedCount = 0;
            for (const idxMask of parsed.maskedClassIndices) {
              if (Number.isInteger(idxMask) && idxMask >= 0 && idxMask < NUM_CLASSES) {
                trainedMask[idxMask] = 0;
              }
            }
            for (let c = 0; c < NUM_CLASSES; c++) {
              if (trainedMask[c]) unmaskedCount++;
            }
            trainedClassCount = unmaskedCount;
          }
        } catch {
          // Ignore malformed optional calibration file
        }
      }

      return {
        stemConv: stemC.conv,
        stemBn: stemB.bn,
        stages,
        headDenseKernel: tf.tensor2d(hdKernelData, [2048, 256]),
        headDenseBias: tf.tensor1d(hdBiasData),
        predKernel: tf.tensor2d(predKernelData, [256, NUM_CLASSES]),
        predBias: tf.tensor1d(predBiasData),
        headDenseKernelArr: hdKernelData,
        predKernelArr: predKernelData,
        trainedClassCount,
        catalogClassCount: NUM_CLASSES,
        trainedMask,
        temperature,
      };
    } catch (err) {
      cachedWeightsPromise = null;
      throw err;
    }
  })();

  return cachedWeightsPromise;
}

function applyConvBn(
  x: tf.Tensor4D,
  conv: ConvWeights,
  bn: BnWeights,
  strides: [number, number] = [1, 1],
  padding: 'valid' | 'same' = 'valid',
  withRelu = true
): tf.Tensor4D {
  return tf.tidy(() => {
    let out = tf.conv2d(x, conv.kernel, strides, padding);
    out = tf.add(out, conv.bias) as tf.Tensor4D;
    out = tf.add(tf.mul(out, bn.scale), bn.offset) as tf.Tensor4D;
    if (withRelu) {
      out = tf.relu(out) as tf.Tensor4D;
    }
    return out;
  });
}

function runBottleneckBlock(
  input: tf.Tensor4D,
  block: BottleneckBlockWeights,
  stride1: number
): tf.Tensor4D {
  return tf.tidy(() => {
    let x = applyConvBn(
      input,
      block.conv1,
      block.bn1,
      [stride1, stride1],
      'valid',
      true
    );
    x = applyConvBn(x, block.conv2, block.bn2, [1, 1], 'same', true);
    x = applyConvBn(x, block.conv3, block.bn3, [1, 1], 'valid', false);

    let shortcut = input;
    if (block.conv0 && block.bn0) {
      shortcut = applyConvBn(
        input,
        block.conv0,
        block.bn0,
        [stride1, stride1],
        'valid',
        false
      );
    }

    return tf.relu(tf.add(shortcut, x)) as tf.Tensor4D;
  });
}

/**
 * Compute per-pixel local edge sharpness (7x7 box-averaged RGB gradient)
 * on a 224x224 buffer, plus the 75th percentile reference sharpness.
 * In-focus leaves & lesions have sharp venation/borders, whereas studio backdrops
 * and out-of-focus outdoor bokeh are smooth/low-frequency.
 */
function computeLocalSharpness224(rgb224: Uint8Array | Buffer): {
  sharpness: Float32Array;
  sharpP75: number;
} {
  const W = 224;
  const H = 224;
  const N = W * H;
  const rawGrad = new Float32Array(N);

  for (let y = 1; y < H - 1; y++) {
    for (let x = 1; x < W - 1; x++) {
      const idx = y * W + x;
      const pr = (idx + 1) * 3;
      const pl = (idx - 1) * 3;
      const pd = (idx + W) * 3;
      const pu = (idx - W) * 3;
      const gx =
        Math.abs(rgb224[pr] - rgb224[pl]) +
        Math.abs(rgb224[pr + 1] - rgb224[pl + 1]) +
        Math.abs(rgb224[pr + 2] - rgb224[pl + 2]);
      const gy =
        Math.abs(rgb224[pd] - rgb224[pu]) +
        Math.abs(rgb224[pd + 1] - rgb224[pu + 1]) +
        Math.abs(rgb224[pd + 2] - rgb224[pu + 2]);
      rawGrad[idx] = Math.min(240, (gx + gy) * 0.5);
    }
  }

  // O(N) sliding-window separable 7x7 box blur (radius = 3)
  const temp = new Float32Array(N);
  const sharpness = new Float32Array(N);
  const R = 3;

  for (let y = 0; y < H; y++) {
    const rowOff = y * W;
    let sum = 0;
    for (let kx = 0; kx <= R; kx++) {
      sum += rawGrad[rowOff + kx];
    }
    for (let x = 0; x < W; x++) {
      if (x > R) sum -= rawGrad[rowOff + x - R - 1];
      if (x + R < W && x > 0) sum += rawGrad[rowOff + x + R];
      const cnt = Math.min(W - 1, x + R) - Math.max(0, x - R) + 1;
      temp[rowOff + x] = sum / cnt;
    }
  }

  const hist = new Uint32Array(241);
  for (let x = 0; x < W; x++) {
    let sum = 0;
    for (let ky = 0; ky <= R; ky++) {
      sum += temp[ky * W + x];
    }
    for (let y = 0; y < H; y++) {
      if (y > R) sum -= temp[(y - R - 1) * W + x];
      if (y + R < H && y > 0) sum += temp[(y + R) * W + x];
      const cnt = Math.min(H - 1, y + R) - Math.max(0, y - R) + 1;
      const val = sum / cnt;
      const idx = y * W + x;
      sharpness[idx] = val;
      hist[Math.min(240, Math.round(val))]++;
    }
  }

  const target75 = Math.floor(N * 0.75);
  let cum = 0;
  let sharpP75 = 30;
  for (let b = 0; b <= 240; b++) {
    cum += hist[b];
    if (cum >= target75) {
      sharpP75 = b;
      break;
    }
  }

  return { sharpness, sharpP75 };
}

/**
 * Detect exterior border-connected background mask on a 224x224 RGB buffer.
 * Combines color/chroma gates with local focus sharpness so both uniform studio
 * backdrops AND blurry out-of-focus outdoor bokeh (including blurry green/brown
 * background foliage) are cleanly peeled away from the in-focus leaf blade.
 * Returns Uint8Array where 1 = exterior background, 0 = leaf foreground.
 */
function detectExteriorBackgroundMask(
  rgb224: Uint8Array | Buffer,
  precomputedSharp?: { sharpness: Float32Array; sharpP75: number }
): Uint8Array {
  const N = 224 * 224;
  const bgMask = new Uint8Array(N);
  const { sharpness, sharpP75 } =
    precomputedSharp ?? computeLocalSharpness224(rgb224);
  const lowFocusThresh = Math.max(11, Math.min(22, sharpP75 * 0.35));

  const isGreenFoliageWall = (idx: number): boolean => {
    const p = idx * 3;
    const r = rgb224[p];
    const g = rgb224[p + 1];
    const b = rgb224[p + 2];
    const exG = (2 * g - r - b) / 255;
    if (!(exG > 0.048 && g > b + 4 && g > r - 6)) return false;
    // Allow very blurry pale/olive bokeh to be peeled if it's clearly out of focus
    const sh = sharpness[idx];
    if (sharpP75 >= 24 && sh < lowFocusThresh * 0.72 && exG < 0.14) {
      return false;
    }
    return true;
  };

  const isNonFoliagePixel = (idx: number): boolean => {
    if (isGreenFoliageWall(idx)) return false;
    const p = idx * 3;
    const r = rgb224[p];
    const g = rgb224[p + 1];
    const b = rgb224[p + 2];
    const exG = (2 * g - r - b) / 255;
    const maxC = Math.max(r, g, b);
    const minC = Math.min(r, g, b);
    const sat = maxC > 0 ? (maxC - minC) / maxC : 0;
    const luma = (r + g + b) / 3;
    const sh = sharpness[idx];

    // Out-of-focus bokeh touching exterior (soil, dead grass, pale/olive blur)
    if (sharpP75 >= 24 && sh < lowFocusThresh && exG < 0.14) {
      return true;
    }
    // Cool pale-blue / cyan / neutral gray studio shadow
    if (b >= g - 3 && r <= g + 4 && luma > 120 && sat < 0.32) {
      return true;
    }
    // Bright white, light gray, or pale studio backdrop
    if (luma > 168 && sat < 0.25 && exG < 0.045 && g - b < 15 && r - b < 16) {
      return true;
    }
    // Warm out-of-focus outdoor bokeh / soil / wall / cream backdrop touching border
    if (luma > 92 && exG < 0.032 && r - g < 44 && sat < 0.48 && sh < Math.max(24, sharpP75 * 0.48)) {
      return true;
    }
    // Neutral mid/dark gray or black studio backdrop
    if (exG < 0.042 && g - b < 15 && r - b < 18 && sat < 0.24) {
      return true;
    }
    // Border brown soil/bark/twigs touching exterior
    if (exG < 0.015 && r >= g && sat < 0.55) {
      return true;
    }
    return false;
  };

  // Collect representative non-foliage border swatches (squared Euclidean distance for fast BFS)
  const swatches: number[] = [];
  const queue = new Int32Array(N);
  let head = 0;
  let tail = 0;

  const trySeed = (x: number, y: number) => {
    const idx = y * 224 + x;
    if (bgMask[idx]) return;
    if (!isNonFoliagePixel(idx)) return;

    bgMask[idx] = 1;
    queue[tail++] = idx;

    if (swatches.length < 36 && (x + y) % 16 === 0) {
      const p = idx * 3;
      swatches.push(rgb224[p], rgb224[p + 1], rgb224[p + 2]);
    }
  };

  for (let x = 0; x < 224; x++) {
    trySeed(x, 0);
    trySeed(x, 223);
  }
  for (let y = 1; y < 223; y++) {
    trySeed(0, y);
    trySeed(223, y);
  }

  const dx = [1, -1, 0, 0];
  const dy = [0, 0, 1, -1];
  const swatchLen = swatches.length;

  while (head < tail) {
    const cur = queue[head++];
    const cx = cur % 224;
    const cy = (cur - cx) / 224;
    const cp = cur * 3;
    const cr = rgb224[cp];
    const cg = rgb224[cp + 1];
    const cb = rgb224[cp + 2];

    for (let dir = 0; dir < 4; dir++) {
      const nx = cx + dx[dir];
      const ny = cy + dy[dir];
      if (nx < 0 || nx >= 224 || ny < 0 || ny >= 224) continue;
      const nIdx = ny * 224 + nx;
      if (bgMask[nIdx]) continue;
      if (!isNonFoliagePixel(nIdx)) continue;

      const np = nIdx * 3;
      const nr = rgb224[np];
      const ng = rgb224[np + 1];
      const nb = rgb224[np + 2];

      const dr = nr - cr;
      const dg = ng - cg;
      const db = nb - cb;
      const stepDistSq = dr * dr + dg * dg + db * db;
      if (stepDistSq < 576) {
        bgMask[nIdx] = 1;
        queue[tail++] = nIdx;
        continue;
      }

      const luma = (nr + ng + nb) / 3;
      const maxC = Math.max(nr, ng, nb);
      const minC = Math.min(nr, ng, nb);
      const sat = maxC > 0 ? (maxC - minC) / maxC : 0;
      const exG = (2 * ng - nr - nb) / 255;
      if (luma > 172 && sat < 0.24 && exG < 0.03) {
        bgMask[nIdx] = 1;
        queue[tail++] = nIdx;
        continue;
      }

      let minSwatchDistSq = 999999;
      for (let s = 0; s < swatchLen; s += 3) {
        const sr = nr - swatches[s];
        const sg = ng - swatches[s + 1];
        const sb = nb - swatches[s + 2];
        const d2 = sr * sr + sg * sg + sb * sb;
        if (d2 < minSwatchDistSq) {
          minSwatchDistSq = d2;
          if (d2 < 1936) break;
        }
      }

      const sh = sharpness[nIdx];
      const isBlurryBokeh =
        sharpP75 >= 24 && sh < lowFocusThresh && minSwatchDistSq < 2704;
      if (minSwatchDistSq < 1936 || isBlurryBokeh) {
        bgMask[nIdx] = 1;
        queue[tail++] = nIdx;
      }
    }
  }

  // Sanity guard: if flood fill ever consumed >88% of the frame, revert to safe bright-neutral exclusion
  let bgCount = 0;
  for (let i = 0; i < N; i++) bgCount += bgMask[i];
  if (bgCount > N * 0.88) {
    bgMask.fill(0);
    for (let i = 0; i < N; i++) {
      const p = i * 3;
      const r = rgb224[p];
      const g = rgb224[p + 1];
      const b = rgb224[p + 2];
      const maxC = Math.max(r, g, b);
      const minC = Math.min(r, g, b);
      const sat = maxC > 0 ? (maxC - minC) / maxC : 0;
      const luma = (r + g + b) / 3;
      const exG = (2 * g - r - b) / 255;
      if (luma > 178 && sat < 0.22 && exG < 0.03) {
        bgMask[i] = 1;
      }
    }
  }

  // Strip contiguous interior soil/bark/sky/deep-shadow pockets (>=140px) trapped behind border foliage
  const clutterCandidate = new Uint8Array(N);
  for (let i = 0; i < N; i++) {
    if (bgMask[i]) continue;
    const p = i * 3;
    const r = rgb224[p];
    const g = rgb224[p + 1];
    const b = rgb224[p + 2];
    const exG = (2 * g - r - b) / 255;
    const luma = (r + g + b) / 3;
    const maxC = Math.max(r, g, b);
    const minC = Math.min(r, g, b);
    const sat = maxC > 0 ? (maxC - minC) / maxC : 0;
    if (
      (exG < 0.015 && luma > 96 && sat < 0.36) ||
      (exG < 0.038 && r >= g + 4 && luma > 120 && sat < 0.28) ||
      (luma < 22 && maxC < 32)
    ) {
      clutterCandidate[i] = 1;
    }
  }
  const vis = new Uint8Array(N);
  const compQueue = new Int32Array(N);
  for (let i = 0; i < N; i++) {
    if (!clutterCandidate[i] || vis[i]) continue;
    let cHead = 0;
    let cTail = 0;
    vis[i] = 1;
    compQueue[cTail++] = i;
    while (cHead < cTail) {
      const cur = compQueue[cHead++];
      const cx = cur % 224;
      const cy = (cur - cx) / 224;
      for (let dir = 0; dir < 4; dir++) {
        const nx = cx + dx[dir];
        const ny = cy + dy[dir];
        if (nx >= 0 && nx < 224 && ny >= 0 && ny < 224) {
          const ni = ny * 224 + nx;
          if (clutterCandidate[ni] && !vis[ni]) {
            vis[ni] = 1;
            compQueue[cTail++] = ni;
          }
        }
      }
    }
    if (cTail >= 140) {
      for (let k = 0; k < cTail; k++) {
        bgMask[compQueue[k]] = 1;
      }
    }
  }

  return bgMask;
}

function writeRgbToBgrFloat32(
  rgb224: Uint8Array | Buffer,
  out: Float32Array,
  offset: number
): void {
  const N = 224 * 224;
  for (let i = 0; i < N; i++) {
    const r = rgb224[i * 3];
    const g = rgb224[i * 3 + 1];
    const b = rgb224[i * 3 + 2];
    const o = offset + i * 3;
    out[o] = b - 103.939;
    out[o + 1] = g - 116.779;
    out[o + 2] = r - 123.68;
  }
}

/**
 * Exact Keras resnet50.preprocess_input(caffe) across 4 complementary views:
 *   View 0: fit='fill' (1:1 aligned with frontend Grad-CAM canvas)
 *   View 1: fit='cover' (aspect-ratio-preserving center crop)
 *   View 2: horizontally flipped View 1 (center-cover TTA)
 *   View 3: fit='contain' + studio-gray (128,128,128) padding (full uncropped leaf)
 */
async function preprocessImageViewsToTensor(imageBuffer: Buffer): Promise<{
  tensorBatch: tf.Tensor4D;
  width: number;
  height: number;
  rgb224: Buffer;
  sharpInfoFill: { sharpness: Float32Array; sharpP75: number };
  bgMaskFill: Uint8Array;
}> {
  const rawMeta = await sharp(imageBuffer).metadata();
  const oriented = await sharp(imageBuffer)
    .rotate()
    .removeAlpha()
    .resize(640, 640, { fit: 'inside', withoutEnlargement: true })
    .png()
    .toBuffer({ resolveWithObject: true });

  const orientedW = oriented.info.width;
  const orientedH = oriented.info.height;
  const base = sharp(oriented.data);

  const [rgbFill, rgbCover, rgbContain] = await Promise.all([
    base.clone().resize(224, 224, { fit: 'fill' }).raw().toBuffer(),
    base
      .clone()
      .resize(224, 224, { fit: 'cover', position: 'centre' })
      .raw()
      .toBuffer(),
    base
      .clone()
      .resize(224, 224, {
        fit: 'contain',
        background: { r: 128, g: 128, b: 128 },
      })
      .raw()
      .toBuffer(),
  ]);

  // Compute sharpness & foreground mask once for View 0 and reuse inside Grad-CAM (~45% faster)
  const sharpInfoFill = computeLocalSharpness224(rgbFill);
  const bgMaskFill = detectExteriorBackgroundMask(rgbFill, sharpInfoFill);

  // View 2: Horizontally flipped center-cover view for 4-view TTA (matches training eval)
  const rgbCoverFlip = Buffer.allocUnsafe(224 * 224 * 3);
  for (let y = 0; y < 224; y++) {
    const rowOff = y * 224 * 3;
    for (let x = 0; x < 224; x++) {
      const src = rowOff + x * 3;
      const dst = rowOff + (223 - x) * 3;
      rgbCoverFlip[dst] = rgbCover[src];
      rgbCoverFlip[dst + 1] = rgbCover[src + 1];
      rgbCoverFlip[dst + 2] = rgbCover[src + 2];
    }
  }

  const stride = 224 * 224 * 3;
  const batchBgr = new Float32Array(4 * stride);
  writeRgbToBgrFloat32(rgbFill, batchBgr, 0);
  writeRgbToBgrFloat32(rgbCover, batchBgr, stride);
  writeRgbToBgrFloat32(rgbCoverFlip, batchBgr, 2 * stride);
  writeRgbToBgrFloat32(rgbContain, batchBgr, 3 * stride);

  return {
    tensorBatch: tf.tensor4d(batchBgr, [4, 224, 224, 3]),
    width: rawMeta.width || orientedW,
    height: rawMeta.height || orientedH,
    rgb224: rgbFill,
    sharpInfoFill,
    bgMaskFill,
  };
}

/**
 * Contrastive Pre-Softmax Logit Grad-CAM on conv5_block3_out [7, 7, 2048]
 * (cancels out shared healthy-lamina crop features against same-crop healthy weights)
 * refined onto a 28x28 leaf-foreground-gated activation grid so studio corners
 * never leak halos and disease lesions stay sharp.
 */
function computeRefinedGradCam(
  conv5Data: Float32Array,
  headPreRelu: Float32Array,
  predictedIdx: number,
  weights: ResNet50ModelWeights,
  rgb224: Buffer,
  isHealthy: boolean,
  cropName: string,
  precomputedSharp?: { sharpness: Float32Array; sharpP75: number },
  precomputedBgMask?: Uint8Array
): { gradCamGrid: number[]; gradCamGridSize: number; leafCoverageEstimate: number } {
  const w2 = weights.predKernelArr; // [256, NUM_CLASSES]
  const w1 = weights.headDenseKernelArr; // [2048, 256]

  // Locate matching healthy class index for contrastive disease vs healthy gradient filtering
  let healthyContrastIdx = -1;
  if (!isHealthy) {
    healthyContrastIdx = PLANT_VILLAGE_CLASSES.findIndex(
      (c) => c.crop === cropName && c.isHealthy
    );
  }

  // 1. Pre-softmax logit gradient + contrastive healthy suppression (skip inactive ReLU neurons)
  const activeIndices: number[] = [];
  const dHeadStd = new Float32Array(256);
  const dHeadDiff = new Float32Array(256);
  for (let i = 0; i < 256; i++) {
    if (headPreRelu[i] > 0) {
      const targetGrad = w2[i * NUM_CLASSES + predictedIdx];
      dHeadStd[i] = targetGrad;
      if (healthyContrastIdx >= 0 && healthyContrastIdx !== predictedIdx) {
        const healthyGrad = w2[i * NUM_CLASSES + healthyContrastIdx];
        dHeadDiff[i] = targetGrad - 0.55 * healthyGrad;
      } else {
        dHeadDiff[i] = targetGrad;
      }
      activeIndices.push(i);
    }
  }

  // 2. Sparse backprop over active ReLU neurons through head_dense (2048 -> 256) and GAP (1/49)
  const pooledStd = new Float32Array(2048);
  const pooledDiff = new Float32Array(2048);
  const inv49 = 1 / 49;
  for (let k = 0; k < 2048; k++) {
    let sumStd = 0;
    let sumDiff = 0;
    const rowOff = k * 256;
    for (let a = 0; a < activeIndices.length; a++) {
      const i = activeIndices[a];
      const w = w1[rowOff + i];
      sumStd += dHeadStd[i] * w;
      sumDiff += dHeadDiff[i] * w;
    }
    pooledStd[k] = sumStd * inv49;
    pooledDiff[k] = sumDiff * inv49;
  }

  // 3. Raw 7x7 conv5_block3_out Contrastive Grad-CAM + positive-channel LayerCAM fusion
  const cam7 = new Float32Array(49);
  for (let p = 0; p < 49; p++) {
    const featOff = p * 2048;
    let accStd = 0;
    let accDiff = 0;
    let accLayerPos = 0;
    for (let k = 0; k < 2048; k++) {
      const f = conv5Data[featOff + k];
      if (f === 0) continue;
      const wDiff = pooledDiff[k];
      accStd += pooledStd[k] * f;
      accDiff += wDiff * f;
      if (wDiff > 0) accLayerPos += wDiff * f;
    }
    const stdPos = Math.max(0, accStd);
    const diffPos = Math.max(0, accDiff);
    cam7[p] =
      !isHealthy && healthyContrastIdx >= 0
        ? 0.50 * diffPos + 0.25 * accLayerPos + 0.25 * stdPos
        : 0.70 * stdPos + 0.30 * accLayerPos;
  }

  // 4. Reuse sharpness + exterior background & soil-pocket mask computed during preprocessing
  const sharpInfo = precomputedSharp ?? computeLocalSharpness224(rgb224);
  const bgMask224 =
    precomputedBgMask ?? detectExteriorBackgroundMask(rgb224, sharpInfo);

  // 5. Build 224x224 foreground leaf mask, green-lamina mask, and leaf-relative lesion map
  const leafMask224 = new Uint8Array(224 * 224);
  const greenMask224 = new Uint8Array(224 * 224);
  const lesion224 = new Float32Array(224 * 224);
  let greenCountTotal = 0;
  let greenSumR = 0;
  let greenSumG = 0;
  let greenSumB = 0;
  let greenSumSat = 0;

  for (let i = 0; i < 224 * 224; i++) {
    if (bgMask224[i] === 0) {
      const p = i * 3;
      const r = rgb224[p];
      const g = rgb224[p + 1];
      const b = rgb224[p + 2];
      const exG = (2 * g - r - b) / 255;

      leafMask224[i] = 1;
      if (exG > 0.055 && g > b + 4 && g > r - 5) {
        greenMask224[i] = 1;
        greenCountTotal++;
        greenSumR += r;
        greenSumG += g;
        greenSumB += b;
        const maxC = Math.max(r, g, b);
        const minC = Math.min(r, g, b);
        greenSumSat += maxC > 0 ? (maxC - minC) / maxC : 0;
      }
    }
  }

  const refGreenR = greenCountTotal > 0 ? greenSumR / greenCountTotal : 65;
  const refGreenG = greenCountTotal > 0 ? greenSumG / greenCountTotal : 115;
  const refGreenB = greenCountTotal > 0 ? greenSumB / greenCountTotal : 50;
  const refExG = (2 * refGreenG - refGreenR - refGreenB) / 255;
  const refLuma = (refGreenR + refGreenG + refGreenB) / 3;
  const refSat = greenCountTotal > 0 ? greenSumSat / greenCountTotal : 0.35;

  if (!isHealthy) {
    const focusGateThresh = Math.max(10, sharpInfo.sharpP75 * 0.25);
    for (let i = 0; i < 224 * 224; i++) {
      if (!leafMask224[i]) continue;
      const p = i * 3;
      const r = rgb224[p];
      const g = rgb224[p + 1];
      const b = rgb224[p + 2];
      const exG = (2 * g - r - b) / 255;
      const luma = (r + g + b) / 3;
      const maxC = Math.max(r, g, b);
      const minC = Math.min(r, g, b);
      const sat = maxC > 0 ? (maxC - minC) / maxC : 0;

      // Rust / necrotic reddish-brown lesions relative to healthy leaf lamina (exclude pale stone/soil glare)
      const necrosis =
        r > g + 8 && luma < 172 && sat > 0.22
          ? Math.max(0, (r - g * 0.88) / 62)
          : 0;
      const chlorosis =
        r > 108 && g > 100 && b < 95 && exG < 0.22 && sat > 0.24
          ? Math.max(0, (r - b) / 135) * 0.85
          : 0;
      // Dark scab / black rot / blight spots relative to healthy green lamina brightness
      const exGDrop = Math.max(0, refExG - exG);
      const darkSpot =
        (exG < Math.min(0.11, refExG * 0.65) &&
          luma < Math.max(118, refGreenG * 0.92) &&
          maxC < 145) ||
        (luma < Math.min(64, refLuma * 0.65) && maxC < 92)
          ? Math.min(1, Math.max(0, (124 - luma) / 56) + exGDrop * 2.2)
          : 0;
      // White / ashy powdery mildew relative to underlying green leaf lamina (neutral/cool sheen, never warm tan soil)
      const lumaBoost = luma - refLuma;
      const satDrop = refSat - sat;
      const isCoolNeutralMildewTone = r <= g + 6 && b >= r - 6;
      const powderyOnGreen =
        isCoolNeutralMildewTone &&
        luma > Math.max(106, refLuma + 22) &&
        sat < Math.min(0.34, Math.max(0.22, refSat * 0.85)) &&
        (b >= g * 0.72 || exG < refExG * 0.88)
          ? Math.min(
              1,
              (lumaBoost / 52) * 0.62 + Math.max(0, satDrop / 0.22) * 0.38
            )
          : 0;
      const classicMildew =
        isCoolNeutralMildewTone && r > 162 && g > 162 && b > 152 && exG < 0.12
          ? 0.78
          : 0;
      const mildew = Math.max(powderyOnGreen, classicMildew);

      let score = Math.min(1, Math.max(necrosis + chlorosis, darkSpot, mildew));
      // Downweight blurry low-frequency outdoor pixels so out-of-focus background fragments cannot steal peak activation
      if (sharpInfo.sharpP75 >= 24 && sharpInfo.sharpness[i] < focusGateThresh) {
        score *= 0.20;
      }
      lesion224[i] = score;
    }

    // Suppress false lesion spikes near leaf/background boundary (4px cast-shadow margin)
    for (let y = 4; y < 220; y++) {
      for (let x = 4; x < 220; x++) {
        const idx = y * 224 + x;
        if (lesion224[idx] > 0) {
          const borderCheck =
            leafMask224[(y - 4) * 224 + x] +
            leafMask224[(y + 4) * 224 + x] +
            leafMask224[y * 224 + (x - 4)] +
            leafMask224[y * 224 + (x + 4)];
          if (borderCheck < 4) {
            lesion224[idx] *= 0.12;
          }
        }
      }
    }
  }

  // 6. Normalize 7x7 cam7 using interior leaf-covered cells so empty/bokeh corners cannot crush leaf activations
  let maxLeafCam7 = 0;
  let maxInteriorLeafCam7 = 0;
  let maxAnyCam7 = 0;
  for (let gy = 0; gy < 7; gy++) {
    for (let gx = 0; gx < 7; gx++) {
      const v = cam7[gy * 7 + gx];
      if (v > maxAnyCam7) maxAnyCam7 = v;
      let leafPx = 0;
      for (let py = gy * 32; py < (gy + 1) * 32; py++) {
        for (let px = gx * 32; px < (gx + 1) * 32; px++) {
          leafPx += leafMask224[py * 224 + px];
        }
      }
      const frac = leafPx / (32 * 32);
      if (frac >= 0.45 && v > maxLeafCam7) {
        maxLeafCam7 = v;
      }
      if (frac >= 0.60 && gx >= 1 && gx <= 5 && gy >= 1 && gy <= 5 && v > maxInteriorLeafCam7) {
        maxInteriorLeafCam7 = v;
      }
    }
  }

  const bestCamDenom =
    maxInteriorLeafCam7 > 1e-6
      ? maxInteriorLeafCam7
      : maxLeafCam7 > 1e-6
      ? maxLeafCam7
      : maxAnyCam7;
  const denom7 = bestCamDenom + 1e-8;
  const cam7Norm = new Float32Array(49);
  for (let p = 0; p < 49; p++) {
    cam7Norm[p] = Math.min(1, cam7[p] / denom7);
  }

  // 7. Upsample onto a high-res 28x28 grid (8x8 px per cell) fused with leaf-gated lesion saliency
  const gridSize = 28;
  const cellPx = 224 / gridSize; // 8
  const cellArea = cellPx * cellPx; // 64
  const rawGrid = new Float32Array(gridSize * gridSize);
  const cellLeafGate = new Float32Array(gridSize * gridSize);
  const cellGreenFrac = new Float32Array(gridSize * gridSize);
  const cellLesionAvg = new Float32Array(gridSize * gridSize);
  const cellCam7Val = new Float32Array(gridSize * gridSize);

  for (let r = 0; r < gridSize; r++) {
    const fy = Math.max(0, Math.min(6, ((r + 0.5) / gridSize) * 7 - 0.5));
    const y0 = Math.floor(fy);
    const y1 = Math.min(6, y0 + 1);
    const wy = fy - y0;

    for (let c = 0; c < gridSize; c++) {
      const fx = Math.max(0, Math.min(6, ((c + 0.5) / gridSize) * 7 - 0.5));
      const x0 = Math.floor(fx);
      const x1 = Math.min(6, x0 + 1);
      const wx = fx - x0;

      const c7 =
        (cam7Norm[y0 * 7 + x0] * (1 - wx) + cam7Norm[y0 * 7 + x1] * wx) *
          (1 - wy) +
        (cam7Norm[y1 * 7 + x0] * (1 - wx) + cam7Norm[y1 * 7 + x1] * wx) * wy;

      let leafPxCell = 0;
      let greenPxCell = 0;
      let lesionSum = 0;
      for (let py = r * cellPx; py < (r + 1) * cellPx; py++) {
        for (let px = c * cellPx; px < (c + 1) * cellPx; px++) {
          const idx = py * 224 + px;
          if (leafMask224[idx]) {
            leafPxCell++;
            greenPxCell += greenMask224[idx];
            lesionSum += lesion224[idx];
          }
        }
      }

      const cellIdx = r * gridSize + c;
      const leafFrac = leafPxCell / cellArea;
      cellGreenFrac[cellIdx] = greenPxCell / cellArea;
      cellLesionAvg[cellIdx] = leafPxCell > 0 ? lesionSum / leafPxCell : 0;
      cellCam7Val[cellIdx] = c7;
      cellLeafGate[cellIdx] = leafFrac < 0.14 ? 0 : Math.min(1, leafFrac / 0.45);
    }
  }

  // Primary subject-leaf connected-component isolation (rejects detached peripheral leaves in outdoor shots)
  const compId = new Int32Array(gridSize * gridSize).fill(-1);
  const compScores: number[] = [];
  const bfsQueue = new Int32Array(gridSize * gridSize);
  for (let i = 0; i < gridSize * gridSize; i++) {
    if (cellLeafGate[i] === 0 || compId[i] >= 0) continue;
    const cid = compScores.length;
    let qh = 0;
    let qt = 0;
    compId[i] = cid;
    bfsQueue[qt++] = i;
    let centerScore = 0;
    while (qh < qt) {
      const u = bfsQueue[qh++];
      const ur = Math.floor(u / gridSize);
      const uc = u % gridSize;
      const d = Math.hypot(ur - 13.5, uc - 13.5) / 14;
      centerScore += Math.exp(-1.1 * d * d);
      const nbs = [
        ur > 0 ? (ur - 1) * gridSize + uc : -1,
        ur < gridSize - 1 ? (ur + 1) * gridSize + uc : -1,
        uc > 0 ? ur * gridSize + (uc - 1) : -1,
        uc < gridSize - 1 ? ur * gridSize + (uc + 1) : -1,
      ];
      for (const v of nbs) {
        if (v >= 0 && cellLeafGate[v] > 0 && compId[v] < 0) {
          compId[v] = cid;
          bfsQueue[qt++] = v;
        }
      }
    }
    compScores.push(centerScore);
  }
  const bestCompScore = compScores.reduce((m, s) => (s > m ? s : m), 0);

  const hasGreenFoliage = greenCountTotal > 224 * 224 * 0.12;
  for (let r = 0; r < gridSize; r++) {
    for (let c = 0; c < gridSize; c++) {
      const cellIdx = r * gridSize + c;
      const gate = cellLeafGate[cellIdx];
      if (gate === 0) {
        rawGrid[cellIdx] = 0;
        continue;
      }

      let greenNb = 0;
      let nbCount = 0;
      for (let dr = -2; dr <= 2; dr++) {
        for (let dc = -2; dc <= 2; dc++) {
          const nr = r + dr;
          const nc = c + dc;
          if (nr >= 0 && nr < gridSize && nc >= 0 && nc < gridSize) {
            greenNb += cellGreenFrac[nr * gridSize + nc];
            nbCount++;
          }
        }
      }
      const localGreenSupport = nbCount > 0 ? greenNb / nbCount : 0;
      // Stronger penalty for non-leaf regions lacking surrounding green lamina (e.g. corner background patches)
      const foliageSupportWeight = hasGreenFoliage
        ? Math.max(0.02, Math.min(1, localGreenSupport / 0.34))
        : 1;
      const cid = compId[cellIdx];
      const subjectCompWeight =
        cid >= 0 && compScores[cid] >= bestCompScore * 0.45 ? 1.0 : 0.05;
      // Attenuate outer 1-cell border zero-padding edge artifacts unless leaf fills the border strongly
      const isOuterEdge = r === 0 || r === gridSize - 1 || c === 0 || c === gridSize - 1;
      const edgeWeight = isOuterEdge ? 0.35 : 1.0;

      const c7 = cellCam7Val[cellIdx];
      const avgLesion = cellLesionAvg[cellIdx] * foliageSupportWeight;
      rawGrid[cellIdx] = isHealthy
        ? gate * subjectCompWeight * c7 * 0.25
        : gate *
          subjectCompWeight *
          edgeWeight *
          foliageSupportWeight *
          (Math.pow(c7, 0.9) * 0.20 +
            avgLesion * 0.66 +
            c7 * avgLesion * 0.62);
    }
  }

  // Smooth 3x3 only within leaf tissue, then re-apply strict leafGate so NO halo bleeds into background
  const smoothed = new Float32Array(gridSize * gridSize);
  let maxSmoothed = 0;
  for (let r = 0; r < gridSize; r++) {
    for (let c = 0; c < gridSize; c++) {
      const centerIdx = r * gridSize + c;
      if (cellLeafGate[centerIdx] === 0) {
        smoothed[centerIdx] = 0;
        continue;
      }
      let acc = 0;
      let wSum = 0;
      for (let dr = -1; dr <= 1; dr++) {
        for (let dc = -1; dc <= 1; dc++) {
          const nr = r + dr;
          const nc = c + dc;
          if (nr >= 0 && nr < gridSize && nc >= 0 && nc < gridSize) {
            const nIdx = nr * gridSize + nc;
            if (cellLeafGate[nIdx] === 0) continue;
            const wt = dr === 0 && dc === 0 ? 4 : dr === 0 || dc === 0 ? 2 : 1;
            acc += rawGrid[nIdx] * wt;
            wSum += wt;
          }
        }
      }
      const v = (wSum > 0 ? acc / wSum : 0) * cellLeafGate[centerIdx];
      smoothed[centerIdx] = v;
      if (v > maxSmoothed) maxSmoothed = v;
    }
  }

  const gradCamGrid: number[] = new Array(gridSize * gridSize);
  const normDenom = isHealthy
    ? Math.max(0.28, maxSmoothed)
    : Math.max(0.14, maxSmoothed) + 1e-8;
  for (let i = 0; i < gradCamGrid.length; i++) {
    if (cellLeafGate[i] === 0) {
      gradCamGrid[i] = 0;
      continue;
    }
    const rawRatio = smoothed[i] / normDenom;
    const scaled = isHealthy
      ? Math.min(0.26, (smoothed[i] / (maxSmoothed + 1e-8)) * 0.25)
      : Math.pow(Math.max(0, Math.min(1, rawRatio)), 1.2);
    gradCamGrid[i] = Number(Math.max(0, Math.min(1, scaled)).toFixed(4));
  }

  // 8. Compute symptomatic leaf coverage directly from foreground pixels with focal Grad-CAM activation
  let totalLeafPixels = 0;
  let activeLesionPixels = 0;
  if (!isHealthy) {
    for (let y = 0; y < 224; y++) {
      const gy = Math.min(gridSize - 1, Math.floor((y / 224) * gridSize));
      for (let x = 0; x < 224; x++) {
        if (leafMask224[y * 224 + x]) {
          totalLeafPixels++;
          const gx = Math.min(gridSize - 1, Math.floor((x / 224) * gridSize));
          if (gradCamGrid[gy * gridSize + gx] >= 0.38) {
            activeLesionPixels++;
          }
        }
      }
    }
  }

  const leafCoverageEstimate =
    isHealthy || totalLeafPixels === 0
      ? 0
      : Math.max(
          1,
          Math.min(95, Math.round((activeLesionPixels / totalLeafPixels) * 100))
        );

  return { gradCamGrid, gradCamGridSize: gridSize, leafCoverageEstimate };
}

export async function analyzeLeafWithResNet50(
  imageBuffer: Buffer
): Promise<ResNetPredictionOutput> {
  const t0 = Date.now();
  const weights = await loadResNet50Model();
  const { tensorBatch, width, height, rgb224, sharpInfoFill, bgMaskFill } =
    await preprocessImageViewsToTensor(imageBuffer);

  try {
    const { conv5Data, headPreRelu, probsData, perViewLogitsData } = tf.tidy(() => {
      // Stem: ZeroPadding2D(3) -> Conv7x7/s2 -> BN -> ReLU -> ZeroPadding2D(1) -> MaxPool3x3/s2
      let x = tf.pad(tensorBatch, [
        [0, 0],
        [3, 3],
        [3, 3],
        [0, 0],
      ]) as tf.Tensor4D;
      x = applyConvBn(x, weights.stemConv, weights.stemBn, [2, 2], 'valid', true);
      x = tf.pad(x, [
        [0, 0],
        [1, 1],
        [1, 1],
        [0, 0],
      ]) as tf.Tensor4D;
      x = tf.maxPool(x, [3, 3], [2, 2], 'valid') as tf.Tensor4D;

      const stageStrides = [1, 2, 2, 2];
      for (let s = 0; s < weights.stages.length; s++) {
        const blocks = weights.stages[s];
        for (let b = 0; b < blocks.length; b++) {
          x = runBottleneckBlock(x, blocks[b], b === 0 ? stageStrides[s] : 1);
        }
      }

      // x is conv5_block3_out: [4, 7, 7, 2048]
      const conv5Out = x;
      const gap = tf.mean(conv5Out, [1, 2]) as tf.Tensor2D; // [4, 2048]
      const hdPre = tf.add(
        tf.matMul(gap, weights.headDenseKernel),
        weights.headDenseBias
      ) as tf.Tensor2D; // [4, 256]
      const hdRelu = tf.relu(hdPre) as tf.Tensor2D;
      const logits = tf.add(
        tf.matMul(hdRelu, weights.predKernel),
        weights.predBias
      ) as tf.Tensor2D; // [4, NUM_CLASSES]

      // Weighted 4-view TTA logit ensemble (fill: 0.15, cover: 0.35, cover-flip: 0.25, contain: 0.25)
      const viewWeights = tf.tensor2d([[0.15, 0.35, 0.25, 0.25]]); // [1, 4]
      let ensembleLogits = tf.matMul(viewWeights, logits) as tf.Tensor2D; // [1, NUM_CLASSES]
      if (weights.temperature !== 1.0) {
        ensembleLogits = tf.div(
          ensembleLogits,
          tf.scalar(weights.temperature)
        ) as tf.Tensor2D;
      }

      // Mask untrained output columns so zero-initialized logits cannot dilute softmax probabilities
      if (weights.trainedClassCount < weights.catalogClassCount) {
        const maskArr = new Float32Array(NUM_CLASSES);
        for (let c = 0; c < NUM_CLASSES; c++) {
          if (!weights.trainedMask[c]) {
            maskArr[c] = -1e9;
          }
        }
        ensembleLogits = tf.add(
          ensembleLogits,
          tf.tensor2d(maskArr, [1, NUM_CLASSES])
        ) as tf.Tensor2D;
      }

      const probs = tf.softmax(ensembleLogits) as tf.Tensor2D;

      // View 0 conv5 & headPreRelu keep 1:1 spatial alignment with the uncropped image
      const conv5View0 = tf.slice(conv5Out, [0, 0, 0, 0], [1, 7, 7, 2048]);
      const hdPreView0 = tf.slice(hdPre, [0, 0], [1, 256]);

      return {
        conv5Data: conv5View0.dataSync() as Float32Array,
        headPreRelu: hdPreView0.dataSync() as Float32Array,
        probsData: probs.dataSync() as Float32Array,
        perViewLogitsData: logits.dataSync() as Float32Array,
      };
    });

    // Rank all 47 crop pathology classes
    const indexed = Array.from({ length: NUM_CLASSES }, (_, i) => ({
      index: i,
      classId: PLANT_VILLAGE_CLASSES[i].id,
      probability: weights.trainedMask[i] ? Number(probsData[i].toFixed(6)) : 0,
    }));
    indexed.sort((a, b) => b.probability - a.probability);

    const best = indexed[0];
    const canonical =
      PLANT_VILLAGE_CLASS_MAP[best.classId] ?? PLANT_VILLAGE_CLASSES[0];

    // Compute 4-view TTA agreement and normalized Shannon entropy
    let agreeingViews = 0;
    for (let v = 0; v < 4; v++) {
      const off = v * NUM_CLASSES;
      let vBestIdx = 0;
      let vBestVal = -Infinity;
      for (let c = 0; c < NUM_CLASSES; c++) {
        if (weights.trainedMask[c] && perViewLogitsData[off + c] > vBestVal) {
          vBestVal = perViewLogitsData[off + c];
          vBestIdx = c;
        }
      }
      if (vBestIdx === best.index) agreeingViews++;
    }
    const viewAgreement = Number((agreeingViews / 4).toFixed(2));

    let rawEntropy = 0;
    for (let c = 0; c < NUM_CLASSES; c++) {
      if (!weights.trainedMask[c]) continue;
      const p = probsData[c];
      if (p > 1e-12) rawEntropy -= p * Math.log(p);
    }
    const maxEntropy = Math.log(Math.max(2, weights.trainedClassCount));
    const normalizedEntropy = Number(
      Math.max(0, Math.min(1, rawEntropy / maxEntropy)).toFixed(4)
    );

    const { gradCamGrid, gradCamGridSize, leafCoverageEstimate } =
      computeRefinedGradCam(
        conv5Data,
        headPreRelu,
        best.index,
        weights,
        rgb224,
        canonical.isHealthy,
        canonical.crop,
        sharpInfoFill,
        bgMaskFill
      );

    const second = indexed[1];
    const secondInfo = PLANT_VILLAGE_CLASS_MAP[second.classId];
    const topMargin = Number(
      Math.max(0, best.probability - second.probability).toFixed(6)
    );
    const confidenceTier: ConfidenceTier =
      best.probability >= 0.65 &&
      topMargin >= 0.20 &&
      viewAgreement >= 0.75 &&
      normalizedEntropy <= 0.45
        ? 'high'
        : best.probability >= 0.35 &&
          topMargin >= 0.10 &&
          viewAgreement >= 0.50 &&
          normalizedEntropy <= 0.72
        ? 'moderate'
        : 'low';
    const abstainRecommended = confidenceTier === 'low';

    const visualObservations: string[] = canonical.isHealthy
      ? [
          canonical.visualSignature,
          `ResNet50 conv5_block3_out activations remain diffuse across healthy lamina (${(best.probability * 100).toFixed(2)}% confidence, ${agreeingViews}/4 TTA views agree).`,
          `Next closest class (${secondInfo ? `${secondInfo.crop} — ${secondInfo.condition}` : second.classId}) scored ${(second.probability * 100).toFixed(3)}%.`,
        ]
      : [
          canonical.visualSignature,
          `Grad-CAM (conv5_block3_out, ${gradCamGridSize}×${gradCamGridSize} grid) localized symptomatic regions covering approximately ${leafCoverageEstimate}% of the leaf surface.`,
          `Top-1 ResNet50 score ${(best.probability * 100).toFixed(2)}% (${agreeingViews}/4 TTA views agree) vs runner-up ${secondInfo ? `${secondInfo.crop} — ${secondInfo.condition}` : second.classId} (${(second.probability * 100).toFixed(3)}%).`,
        ];

    if (abstainRecommended) {
      visualObservations.push(
        `Low-confidence alert: score ${(best.probability * 100).toFixed(2)}% (${agreeingViews}/4 TTA agreement, ${(topMargin * 100).toFixed(2)} pp margin, entropy ${normalizedEntropy}). Upload a clearer single-leaf photograph or consult an agronomist.`
      );
    }

    return {
      predictedClass: canonical.id,
      readablePrediction: canonical.readableDescription,
      crop: canonical.crop,
      conditionName: canonical.condition,
      pathogen: canonical.pathogen,
      isHealthy: canonical.isHealthy,
      confidence: best.probability,
      topMargin,
      viewAgreement,
      normalizedEntropy,
      confidenceTier,
      abstainRecommended,
      trainedClassCount: weights.trainedClassCount,
      catalogClassCount: weights.catalogClassCount,
      topPredictions: indexed.map((item) => ({
        classId: item.classId,
        probability: item.probability,
      })),
      gradCamGrid,
      gradCamGridSize,
      leafCoverageEstimate,
      visualObservations,
      inferenceMs: Date.now() - t0,
      imageWidth: width,
      imageHeight: height,
    };
  } finally {
    tensorBatch.dispose();
  }
}
