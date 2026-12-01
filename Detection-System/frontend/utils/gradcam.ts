export function jetColorMap(t: number): [number, number, number] {
  const v = Math.max(0, Math.min(1, t));
  const r = Math.max(0, Math.min(1, 1.5 - Math.abs(4 * v - 3)));
  const g = Math.max(0, Math.min(1, 1.5 - Math.abs(4 * v - 2)));
  const b = Math.max(0, Math.min(1, 1.5 - Math.abs(4 * v - 1)));
  return [Math.round(r * 255), Math.round(g * 255), Math.round(b * 255)];
}

export interface GradCamField {
  gridWidth: number;
  gridHeight: number;
  values: Float32Array;
  heatCanvas: HTMLCanvasElement | null;
}

/**
 * Lightweight exterior border flood-fill on a small targetSize x targetSize RGBA buffer
 * so Grad-CAM heatmaps never spill purple/blue halos onto white or studio backgrounds.
 */
function buildForegroundLeafMask(
  rgba: Uint8ClampedArray,
  w: number,
  h: number
): Uint8Array {
  const N = w * h;
  const bg = new Uint8Array(N);

  // Compute local edge sharpness (5x5 average gradient) so blurry bokeh is separated from sharp foliage
  const rawGrad = new Float32Array(N);
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const idx = y * w + x;
      const pr = (idx + 1) * 4;
      const pl = (idx - 1) * 4;
      const pd = (idx + w) * 4;
      const pu = (idx - w) * 4;
      const gx =
        Math.abs(rgba[pr] - rgba[pl]) +
        Math.abs(rgba[pr + 1] - rgba[pl + 1]) +
        Math.abs(rgba[pr + 2] - rgba[pl + 2]);
      const gy =
        Math.abs(rgba[pd] - rgba[pu]) +
        Math.abs(rgba[pd + 1] - rgba[pu + 1]) +
        Math.abs(rgba[pd + 2] - rgba[pu + 2]);
      rawGrad[idx] = Math.min(240, (gx + gy) * 0.5);
    }
  }

  const tempSharp = new Float32Array(N);
  const sharp = new Float32Array(N);
  const hist = new Uint32Array(241);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      const x0 = Math.max(0, x - 2);
      const x1 = Math.min(w - 1, x + 2);
      let s = 0;
      for (let kx = x0; kx <= x1; kx++) {
        s += rawGrad[row + kx];
      }
      tempSharp[row + x] = s / (x1 - x0 + 1);
    }
  }
  for (let y = 0; y < h; y++) {
    const y0 = Math.max(0, y - 2);
    const y1 = Math.min(h - 1, y + 2);
    const denomY = y1 - y0 + 1;
    for (let x = 0; x < w; x++) {
      let s = 0;
      for (let ky = y0; ky <= y1; ky++) {
        s += tempSharp[ky * w + x];
      }
      const val = s / denomY;
      const idx = y * w + x;
      sharp[idx] = val;
      hist[Math.min(240, Math.round(val))]++;
    }
  }

  let cum = 0;
  let sharpP75 = 24;
  const target75 = Math.floor(N * 0.75);
  for (let b = 0; b <= 240; b++) {
    cum += hist[b];
    if (cum >= target75) {
      sharpP75 = b;
      break;
    }
  }
  const lowFocusThresh = Math.max(10, Math.min(20, sharpP75 * 0.35));

  const isGreenWall = (idx: number): boolean => {
    const p = idx * 4;
    const r = rgba[p];
    const g = rgba[p + 1];
    const b = rgba[p + 2];
    const exG = (2 * g - r - b) / 255;
    if (!(exG > 0.048 && g > b + 4 && g > r - 6)) return false;
    if (sharpP75 >= 22 && sharp[idx] < lowFocusThresh * 0.72 && exG < 0.14) return false;
    return true;
  };

  const isStudioBgPixel = (idx: number): boolean => {
    if (isGreenWall(idx)) return false;
    const p = idx * 4;
    const a = rgba[p + 3];
    if (a < 32) return true;
    const r = rgba[p];
    const g = rgba[p + 1];
    const b = rgba[p + 2];
    const maxC = Math.max(r, g, b);
    const minC = Math.min(r, g, b);
    const sat = maxC > 0 ? (maxC - minC) / maxC : 0;
    const luma = (r + g + b) / 3;
    const exG = (2 * g - r - b) / 255;

    if (sharpP75 >= 22 && sharp[idx] < lowFocusThresh && exG < 0.14) return true;
    if (b >= g - 3 && r <= g + 4 && luma > 120 && sat < 0.32) return true;
    if (luma > 170 && sat < 0.25 && exG < 0.04 && g - b < 14 && r - b < 16) return true;
    if (luma > 92 && exG < 0.032 && r - g < 44 && sat < 0.48 && sharp[idx] < Math.max(22, sharpP75 * 0.48)) return true;
    if (exG < 0.015 && r >= g && sat < 0.55) return true;
    return false;
  };

  const queue = new Int32Array(N);
  let head = 0;
  let tail = 0;
  let borderNonLeaf = 0;

  const trySeed = (x: number, y: number) => {
    const idx = y * w + x;
    if (bg[idx] || !isStudioBgPixel(idx)) return;
    bg[idx] = 1;
    queue[tail++] = idx;
    borderNonLeaf++;
  };

  for (let x = 0; x < w; x++) {
    trySeed(x, 0);
    trySeed(x, h - 1);
  }
  for (let y = 1; y < h - 1; y++) {
    trySeed(0, y);
    trySeed(w - 1, y);
  }

  const dx = [1, -1, 0, 0];
  const dy = [0, 0, 1, -1];

  // Flood fill exterior studio/bokeh backgrounds when exterior border has non-foliage pixels
  if (borderNonLeaf >= Math.round((w + h) * 0.10)) {
    while (head < tail) {
      const cur = queue[head++];
      const cx = cur % w;
      const cy = (cur - cx) / w;
      const cp = cur * 4;
      const cr = rgba[cp];
      const cg = rgba[cp + 1];
      const cb = rgba[cp + 2];

      for (let dir = 0; dir < 4; dir++) {
        const nx = cx + dx[dir];
        const ny = cy + dy[dir];
        if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
        const nIdx = ny * w + nx;
        if (bg[nIdx] || !isStudioBgPixel(nIdx)) continue;
        const np = nIdx * 4;
        const dr = rgba[np] - cr;
        const dg = rgba[np + 1] - cg;
        const db = rgba[np + 2] - cb;
        const distSq = dr * dr + dg * dg + db * db;
        const luma = (rgba[np] + rgba[np + 1] + rgba[np + 2]) / 3;
        const maxC = Math.max(rgba[np], rgba[np + 1], rgba[np + 2]);
        const minC = Math.min(rgba[np], rgba[np + 1], rgba[np + 2]);
        const sat = maxC > 0 ? (maxC - minC) / maxC : 0;
        const exG = (2 * rgba[np + 1] - rgba[np] - rgba[np + 2]) / 255;
        const isBlurry = sharpP75 >= 22 && sharp[nIdx] < lowFocusThresh && distSq < 576;
        if (
          distSq < 676 ||
          (luma > 185 && sat < 0.22) ||
          (luma > 92 && exG < 0.032 && distSq < 576) ||
          isBlurry
        ) {
          bg[nIdx] = 1;
          queue[tail++] = nIdx;
        }
      }
    }
  }

  // Strip contiguous interior soil/bark/deep-shadow pockets (>=80px at targetSize=168) behind edge foliage
  const clutter = new Uint8Array(N);
  for (let i = 0; i < N; i++) {
    if (bg[i]) continue;
    const p = i * 4;
    const r = rgba[p];
    const g = rgba[p + 1];
    const b = rgba[p + 2];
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
      clutter[i] = 1;
    }
  }
  const vis = new Uint8Array(N);
  const compQ = new Int32Array(N);
  for (let i = 0; i < N; i++) {
    if (!clutter[i] || vis[i]) continue;
    let ch = 0;
    let ct = 0;
    vis[i] = 1;
    compQ[ct++] = i;
    while (ch < ct) {
      const cur = compQ[ch++];
      const cx = cur % w;
      const cy = (cur - cx) / w;
      for (let d = 0; d < 4; d++) {
        const nx = cx + dx[d];
        const ny = cy + dy[d];
        if (nx >= 0 && nx < w && ny >= 0 && ny < h) {
          const ni = ny * w + nx;
          if (clutter[ni] && !vis[ni]) {
            vis[ni] = 1;
            compQ[ct++] = ni;
          }
        }
      }
    }
    if (ct >= 80) {
      for (let k = 0; k < ct; k++) bg[compQ[k]] = 1;
    }
  }

  const fg = new Uint8Array(N);
  let fgCount = 0;
  for (let i = 0; i < N; i++) {
    fg[i] = bg[i] ? 0 : 1;
    fgCount += fg[i];
  }
  if (fgCount < N * 0.08) {
    fg.fill(1);
  }
  return fg;
}

/**
 * Smoothly upsamples the ResNet50 Grad-CAM activation grid and pre-bakes a cached
 * leaf-masked COLORMAP_JET offscreen canvas so opacity slider drags run at 60fps in <1ms.
 */
export function computeGradCamField(
  img: HTMLImageElement,
  gradCamGrid: number[] | undefined,
  sourceGridSize = 28,
  isHealthy = false,
  targetSize = 168,
  threshold = 0.20
): GradCamField {
  const w = targetSize;
  const h = targetSize;
  const values = new Float32Array(w * h);

  if (!Array.isArray(gradCamGrid) || gradCamGrid.length === 0) {
    return { gridWidth: w, gridHeight: h, values, heatCanvas: null };
  }

  // Extract pixel-aligned foreground leaf mask directly from the rendered RGB image
  let fgMask: Uint8Array | null = null;
  try {
    const sampleCanvas = document.createElement('canvas');
    sampleCanvas.width = w;
    sampleCanvas.height = h;
    const sCtx = sampleCanvas.getContext('2d');
    if (sCtx) {
      sCtx.fillStyle = '#ffffff';
      sCtx.fillRect(0, 0, w, h);
      sCtx.drawImage(img, 0, 0, w, h);
      const imgData = sCtx.getImageData(0, 0, w, h);
      fgMask = buildForegroundLeafMask(imgData.data, w, h);
    }
  } catch {
    fgMask = null;
  }

  const gSize = Math.max(
    1,
    Math.round(sourceGridSize || Math.sqrt(gradCamGrid.length))
  );

  for (let y = 0; y < h; y++) {
    const fy = Math.max(
      0,
      Math.min(gSize - 1, ((y + 0.5) / h) * gSize - 0.5)
    );
    const y0 = Math.floor(fy);
    const y1 = Math.min(gSize - 1, y0 + 1);
    const ty = fy - y0;
    const wy = ty * ty * (3 - 2 * ty);

    for (let x = 0; x < w; x++) {
      const idx = y * w + x;
      if (fgMask && fgMask[idx] === 0) {
        values[idx] = 0;
        continue;
      }

      const fx = Math.max(
        0,
        Math.min(gSize - 1, ((x + 0.5) / w) * gSize - 0.5)
      );
      const x0 = Math.floor(fx);
      const x1 = Math.min(gSize - 1, x0 + 1);
      const tx = fx - x0;
      const wx = tx * tx * (3 - 2 * tx);

      const v00 = gradCamGrid[y0 * gSize + x0] ?? 0;
      const v10 = gradCamGrid[y0 * gSize + x1] ?? 0;
      const v01 = gradCamGrid[y1 * gSize + x0] ?? 0;
      const v11 = gradCamGrid[y1 * gSize + x1] ?? 0;

      const top = v00 * (1 - wx) + v10 * wx;
      const bottom = v01 * (1 - wx) + v11 * wx;
      const interpolated = top * (1 - wy) + bottom * wy;

      values[idx] = Math.max(
        0,
        Math.min(1, isHealthy ? Math.min(0.28, interpolated) : interpolated)
      );
    }
  }

  // Pre-render the COLORMAP_JET layer once per analysis
  const heatCanvas = document.createElement('canvas');
  heatCanvas.width = w;
  heatCanvas.height = h;
  const heatCtx = heatCanvas.getContext('2d');
  if (heatCtx) {
    const heatImg = heatCtx.createImageData(w, h);
    const { data } = heatImg;
    const effThresh = isHealthy ? 0.16 : threshold;

    for (let i = 0; i < values.length; i++) {
      const val = values[i];
      const p = i * 4;
      if (val < effThresh || (fgMask && fgMask[i] === 0)) {
        data[p] = 0;
        data[p + 1] = 0;
        data[p + 2] = 0;
        data[p + 3] = 0;
        continue;
      }

      const [r, g, b] = jetColorMap(val);
      data[p] = r;
      data[p + 1] = g;
      data[p + 2] = b;

      const ramp = Math.min(1, (val - effThresh) / Math.max(0.08, 1 - effThresh));
      const baseOpacity = isHealthy
        ? 0.18 + 0.35 * ramp
        : 0.22 + 0.78 * Math.pow(ramp, 0.75);
      data[p + 3] = Math.round(baseOpacity * 255);
    }

    heatCtx.putImageData(heatImg, 0, 0);
  }

  return { gridWidth: w, gridHeight: h, values, heatCanvas };
}

export function clearGradCamCanvas(
  canvas: HTMLCanvasElement,
  img?: HTMLImageElement | null
): void {
  const natW = img?.naturalWidth || 512;
  const natH = img?.naturalHeight || 512;
  const maxDim = 512;
  const scale = maxDim / Math.max(natW, natH);
  const cw = Math.max(1, Math.round(natW * scale));
  const ch = Math.max(1, Math.round(natH * scale));
  canvas.width = cw;
  canvas.height = ch;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  ctx.clearRect(0, 0, cw, ch);
  if (img) {
    ctx.drawImage(img, 0, 0, cw, ch);
  }
}

export function renderGradCamToCanvas(
  canvas: HTMLCanvasElement,
  img: HTMLImageElement,
  field: GradCamField,
  alpha: number
): void {
  const natW = img.naturalWidth || 512;
  const natH = img.naturalHeight || 512;
  const maxDim = 512;
  const scale = maxDim / Math.max(natW, natH);
  const cw = Math.max(1, Math.round(natW * scale));
  const ch = Math.max(1, Math.round(natH * scale));

  if (canvas.width !== cw || canvas.height !== ch) {
    canvas.width = cw;
    canvas.height = ch;
  }

  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  ctx.clearRect(0, 0, cw, ch);
  ctx.drawImage(img, 0, 0, cw, ch);

  if (field.heatCanvas) {
    ctx.save();
    ctx.globalAlpha = Math.max(0, Math.min(1, alpha));
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(field.heatCanvas, 0, 0, cw, ch);
    ctx.restore();
  }
}

export function buildCompressedThumbnail(img: HTMLImageElement, size = 256): string {
  const natW = img.naturalWidth || size;
  const natH = img.naturalHeight || size;
  const scale = size / Math.max(natW, natH);
  const w = Math.max(1, Math.round(natW * scale));
  const h = Math.max(1, Math.round(natH * scale));
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  if (!ctx) return '';
  ctx.drawImage(img, 0, 0, w, h);
  return canvas.toDataURL('image/jpeg', 0.8);
}

export function buildCompressedGradCamThumbnail(
  sourceCanvas: HTMLCanvasElement,
  size = 256
): string {
  const sw = sourceCanvas.width || size;
  const sh = sourceCanvas.height || size;
  const scale = size / Math.max(sw, sh);
  const w = Math.max(1, Math.round(sw * scale));
  const h = Math.max(1, Math.round(sh * scale));
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  if (!ctx) return '';
  ctx.drawImage(sourceCanvas, 0, 0, w, h);
  return canvas.toDataURL('image/jpeg', 0.82);
}
