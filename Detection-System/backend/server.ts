import express, { type Request, type Response, type NextFunction } from 'express';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import dotenv from 'dotenv';
import JSZip from 'jszip';
import {
  analyzeLeafWithResNet50,
  getHeadLayoutInfo,
  loadResNet50Model,
} from './resnet50.ts';
import {
  generatePlantCareGuidance,
  getPlantCareMode,
} from './plantCare.ts';
import {
  authenticateUser,
  clearUserDiagnoses,
  createSession,
  deleteUserDiagnosis,
  getSessionUser,
  listUserDiagnoses,
  registerUser,
  revokeSession,
  updateUserDiagnosisPlantCare,
  updateUserDiagnosisSnapshots,
  upsertUserDiagnosis,
  type AuthUser,
} from './authDb.ts';
import type {
  DiagnosisRecord,
  LeafAnalysisResult,
} from '../shared/types/diagnostics.ts';

dotenv.config();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const SESSION_COOKIE_NAME = 'phytoscan_session';
const SESSION_MAX_AGE_SECONDS = 7 * 24 * 60 * 60;

const app = express();
app.set('trust proxy', 1);
app.use(express.json({ limit: '15mb' }));

let weightsLoaded = false;
let weightsError: string | null = null;

interface AuthenticatedRequest extends Request {
  authUser?: AuthUser;
  sessionToken?: string;
}

function parseCookies(cookieHeader: string | undefined): Record<string, string> {
  const out: Record<string, string> = {};
  if (!cookieHeader) return out;
  for (const part of cookieHeader.split(';')) {
    const eq = part.indexOf('=');
    if (eq <= 0) continue;
    const key = part.slice(0, eq).trim();
    const val = part.slice(eq + 1).trim();
    if (!key) continue;
    try {
      out[key] = decodeURIComponent(val);
    } catch {
      out[key] = val;
    }
  }
  return out;
}

function isHttpsRequest(req: Request): boolean {
  const proto = String(req.headers['x-forwarded-proto'] || '').toLowerCase();
  return req.secure || proto.split(',')[0].trim() === 'https';
}

function setSessionCookie(req: Request, res: Response, token: string): void {
  const parts = [
    `${SESSION_COOKIE_NAME}=${encodeURIComponent(token)}`,
    'Path=/',
    'HttpOnly',
    `Max-Age=${SESSION_MAX_AGE_SECONDS}`,
  ];
  if (isHttpsRequest(req)) {
    parts.push('SameSite=None', 'Secure', 'Partitioned');
  } else {
    parts.push('SameSite=Lax');
  }
  res.setHeader('Set-Cookie', parts.join('; '));
}

function clearSessionCookie(req: Request, res: Response): void {
  const parts = [
    `${SESSION_COOKIE_NAME}=`,
    'Path=/',
    'HttpOnly',
    'Max-Age=0',
  ];
  if (isHttpsRequest(req)) {
    parts.push('SameSite=None', 'Secure', 'Partitioned');
  } else {
    parts.push('SameSite=Lax');
  }
  res.setHeader('Set-Cookie', parts.join('; '));
}

function requireSameOriginClient(
  req: Request,
  res: Response,
  next: NextFunction
): void {
  if (req.headers['x-phytoscan-client'] !== '1') {
    res.status(403).json({ error: 'Missing required client request header.' });
    return;
  }

  const originHeader = req.headers.origin;
  if (originHeader) {
    try {
      const originHost = new URL(originHeader).host.toLowerCase();
      const forwardedHost = String(req.headers['x-forwarded-host'] || '')
        .split(',')[0]
        .trim()
        .toLowerCase();
      const hostHeader = String(req.headers.host || '').trim().toLowerCase();
      const allowedHosts = new Set([forwardedHost, hostHeader].filter(Boolean));
      if (allowedHosts.size > 0 && !allowedHosts.has(originHost)) {
        res.status(403).json({ error: 'Invalid request origin.' });
        return;
      }
    } catch {
      res.status(403).json({ error: 'Malformed Origin header.' });
      return;
    }
  }

  next();
}

function extractRequestToken(req: Request): string | undefined {
  const authHeader = req.headers.authorization;
  if (typeof authHeader === 'string' && /^Bearer\s+/i.test(authHeader)) {
    const bearer = authHeader.replace(/^Bearer\s+/i, '').trim();
    if (bearer) return bearer;
  }
  const cookies = parseCookies(req.headers.cookie);
  return cookies[SESSION_COOKIE_NAME];
}

function requireAuth(
  req: AuthenticatedRequest,
  res: Response,
  next: NextFunction
): void {
  const token = extractRequestToken(req);
  const user = getSessionUser(token);
  if (!user) {
    res.status(401).json({ error: 'Authentication required. Please sign in.' });
    return;
  }
  req.authUser = user;
  req.sessionToken = token;
  next();
}

app.get('/api/health', (_req, res) => {
  const headInfo = getHeadLayoutInfo();
  const plantCareMode = getPlantCareMode();
  res.json({
    status: 'ok',
    service: 'PhytoScan Local ResNet50 Detection, Grad-CAM & Plant-Care',
    model: `ResNet50-PlantPathology-${headInfo.trainedClassCount}/${headInfo.catalogClassCount}`,
    auth: 'sqlite-session',
    inferenceEngine: 'local-resnet50-tfjs',
    weightsLoaded,
    plantCareMode: plantCareMode.mode,
    ...(plantCareMode.ollamaModel ? { ollamaModel: plantCareMode.ollamaModel } : {}),
    ...headInfo,
    ...(weightsError ? { weightsError } : {}),
  });
});

app.get('/api/auth/me', (req: AuthenticatedRequest, res) => {
  const token = extractRequestToken(req);
  const user = getSessionUser(token);
  res.json({ user: user ?? null });
});

app.post('/api/auth/register', requireSameOriginClient, async (req, res) => {
  try {
    const { email, password, displayName } = req.body ?? {};
    const result = await registerUser({ email, password, displayName });
    if (!result.user) {
      return res.status(result.status ?? 400).json({ error: result.error });
    }
    const { token } = createSession(result.user.id);
    setSessionCookie(req, res, token);
    return res.status(201).json({ user: result.user, sessionToken: token });
  } catch (err: unknown) {
    const message =
      err instanceof Error ? err.message : 'Unable to register account.';
    console.error('[auth/register] error:', message);
    return res.status(500).json({ error: 'Unable to register account.' });
  }
});

app.post('/api/auth/login', requireSameOriginClient, async (req, res) => {
  try {
    const { email, password } = req.body ?? {};
    const result = await authenticateUser({ email, password });
    if (!result.user) {
      return res.status(result.status ?? 401).json({ error: result.error });
    }
    const { token } = createSession(result.user.id);
    setSessionCookie(req, res, token);
    return res.json({ user: result.user, sessionToken: token });
  } catch (err: unknown) {
    const message =
      err instanceof Error ? err.message : 'Unable to sign in.';
    console.error('[auth/login] error:', message);
    return res.status(500).json({ error: 'Unable to sign in.' });
  }
});

app.post('/api/auth/logout', requireSameOriginClient, (req, res) => {
  const token = extractRequestToken(req);
  revokeSession(token);
  clearSessionCookie(req, res);
  return res.json({ ok: true });
});

app.get('/api/diagnoses', requireAuth, (req: AuthenticatedRequest, res) => {
  try {
    const records = listUserDiagnoses(req.authUser!.id);
    return res.json({ records });
  } catch (err: unknown) {
    console.error('[diagnoses/list] error:', err);
    return res.status(500).json({ error: 'Unable to load saved diagnoses.' });
  }
});

app.post(
  '/api/diagnoses',
  requireSameOriginClient,
  requireAuth,
  (req: AuthenticatedRequest, res) => {
    try {
      const { record, ifMissing } = req.body ?? {};
      if (!record || typeof record !== 'object' || !record.analysis) {
        return res.status(400).json({ error: 'Invalid diagnosis payload.' });
      }
      const saved = upsertUserDiagnosis(
        req.authUser!.id,
        record as DiagnosisRecord,
        { ifMissing: Boolean(ifMissing) }
      );
      return res.json({ record: saved });
    } catch (err: unknown) {
      console.error('[diagnoses/save] error:', err);
      return res.status(500).json({ error: 'Unable to save diagnosis.' });
    }
  }
);

app.patch(
  '/api/diagnoses/:id/snapshots',
  requireSameOriginClient,
  requireAuth,
  (req: AuthenticatedRequest, res) => {
    try {
      const { thumbnailDataUrl, gradCamDataUrl } = req.body ?? {};
      const updated = updateUserDiagnosisSnapshots(
        req.authUser!.id,
        req.params.id,
        thumbnailDataUrl,
        gradCamDataUrl
      );
      return res.json({ ok: updated });
    } catch (err: unknown) {
      console.error('[diagnoses/snapshots] error:', err);
      return res.status(500).json({ error: 'Unable to update diagnosis snapshots.' });
    }
  }
);

app.patch(
  '/api/diagnoses/:id/plant-care',
  requireSameOriginClient,
  requireAuth,
  (req: AuthenticatedRequest, res) => {
    try {
      const { plantCare } = req.body ?? {};
      const updated = updateUserDiagnosisPlantCare(
        req.authUser!.id,
        req.params.id,
        plantCare
      );
      return res.json({ ok: updated });
    } catch (err: unknown) {
      console.error('[diagnoses/plant-care] error:', err);
      return res.status(500).json({ error: 'Unable to save plant-care guidance.' });
    }
  }
);

app.delete(
  '/api/diagnoses/:id',
  requireSameOriginClient,
  requireAuth,
  (req: AuthenticatedRequest, res) => {
    try {
      const deleted = deleteUserDiagnosis(req.authUser!.id, req.params.id);
      return res.json({ ok: deleted });
    } catch (err: unknown) {
      console.error('[diagnoses/delete] error:', err);
      return res.status(500).json({ error: 'Unable to delete diagnosis.' });
    }
  }
);

app.delete(
  '/api/diagnoses',
  requireSameOriginClient,
  requireAuth,
  (req: AuthenticatedRequest, res) => {
    try {
      const deletedCount = clearUserDiagnoses(req.authUser!.id);
      return res.json({ ok: true, deletedCount });
    } catch (err: unknown) {
      console.error('[diagnoses/clear] error:', err);
      return res.status(500).json({ error: 'Unable to clear diagnoses.' });
    }
  }
);

function addDirectoryToZip(zip: JSZip, dirPath: string, zipPrefix: string): void {
  if (!fs.existsSync(dirPath)) return;
  for (const entry of fs.readdirSync(dirPath, { withFileTypes: true })) {
    if (
      entry.name === 'node_modules' ||
      entry.name === 'dist' ||
      entry.name === '.git' ||
      entry.name === '.DS_Store' ||
      entry.name === 'data'
    ) {
      continue;
    }
    const fullPath = path.join(dirPath, entry.name);
    const relZipPath = zipPrefix ? `${zipPrefix}/${entry.name}` : entry.name;
    if (entry.isDirectory()) {
      addDirectoryToZip(zip, fullPath, relZipPath);
    } else if (entry.isFile()) {
      zip.file(relZipPath, fs.readFileSync(fullPath));
    }
  }
}

app.get('/api/download-source', async (_req, res) => {
  try {
    const rootDir = process.cwd();
    const zip = new JSZip();

    const rootFiles = [
      'package.json',
      'tsconfig.json',
      'vite.config.ts',
      'index.html',
      'metadata.json',
      '.env.example',
      '.gitignore',
      'README_MAC_M2.md',
    ];

    for (const fileName of rootFiles) {
      const fullPath = path.join(rootDir, fileName);
      if (fs.existsSync(fullPath) && fs.statSync(fullPath).isFile()) {
        zip.file(fileName, fs.readFileSync(fullPath));
      }
    }

    addDirectoryToZip(zip, path.join(rootDir, 'backend'), 'backend');
    addDirectoryToZip(zip, path.join(rootDir, 'frontend'), 'frontend');
    addDirectoryToZip(zip, path.join(rootDir, 'database'), 'database');
    addDirectoryToZip(zip, path.join(rootDir, 'shared'), 'shared');
    addDirectoryToZip(zip, path.join(rootDir, 'ml'), 'ml');

    const fineTunedHeadPath = path.join(
      rootDir,
      'models',
      'resnet_head_finetuned.bin'
    );
    if (fs.existsSync(fineTunedHeadPath)) {
      zip.file(
        'models/resnet_head_finetuned.bin',
        fs.readFileSync(fineTunedHeadPath)
      );
    }

    const zipBuffer = await zip.generateAsync({
      type: 'nodebuffer',
      compression: 'DEFLATE',
      compressionOptions: { level: 6 },
    });

    res.setHeader('Content-Type', 'application/zip');
    res.setHeader(
      'Content-Disposition',
      'attachment; filename="phytoscan-resnet50.zip"'
    );
    res.setHeader('Content-Length', String(zipBuffer.length));
    return res.send(zipBuffer);
  } catch (err: unknown) {
    const message =
      err instanceof Error ? err.message : 'Failed to build source archive.';
    console.error('[download-source] error:', message);
    return res.status(500).json({ error: message });
  }
});

app.post('/api/analyze-leaf', async (req, res) => {
  try {
    const { imageBase64, imageWidth, imageHeight } = req.body ?? {};

    if (!imageBase64 || typeof imageBase64 !== 'string') {
      return res
        .status(400)
        .json({ error: 'Missing base64-encoded leaf image.' });
    }

    const cleanBase64 = imageBase64.replace(/^data:image\/[a-z0-9.+-]+;base64,/i, '');
    const imageBuffer = Buffer.from(cleanBase64, 'base64');

    if (imageBuffer.length === 0) {
      return res
        .status(400)
        .json({ error: 'Uploaded leaf image payload is empty or invalid.' });
    }

    const result = await analyzeLeafWithResNet50(imageBuffer);
    weightsLoaded = true;

    return res.json({
      predictedClass: result.predictedClass,
      readablePrediction: result.readablePrediction,
      crop: result.crop,
      conditionName: result.conditionName,
      pathogen: result.pathogen,
      isHealthy: result.isHealthy,
      confidence: result.confidence,
      topMargin: result.topMargin,
      viewAgreement: result.viewAgreement,
      normalizedEntropy: result.normalizedEntropy,
      confidenceTier: result.confidenceTier,
      abstainRecommended: result.abstainRecommended,
      trainedClassCount: result.trainedClassCount,
      catalogClassCount: result.catalogClassCount,
      topPredictions: result.topPredictions,
      gradCamGrid: result.gradCamGrid,
      gradCamGridSize: result.gradCamGridSize,
      leafCoverageEstimate: result.leafCoverageEstimate,
      visualObservations: result.visualObservations,
      inferenceMs: result.inferenceMs,
      analyzedAt: new Date().toISOString(),
      imageWidth: Number(imageWidth) || result.imageWidth,
      imageHeight: Number(imageHeight) || result.imageHeight,
    });
  } catch (err: unknown) {
    const message =
      err instanceof Error
        ? err.message
        : 'Unexpected server error during ResNet50 leaf analysis.';
    console.error('[analyze-leaf] error:', message);
    return res.status(500).json({ error: message });
  }
});

app.post('/api/plant-care', async (req, res) => {
  try {
    const { analysis } = req.body ?? {};
    if (
      !analysis ||
      typeof analysis !== 'object' ||
      typeof (analysis as LeafAnalysisResult).predictedClass !== 'string'
    ) {
      return res.status(400).json({ error: 'Missing leaf analysis payload.' });
    }

    const guidance = await generatePlantCareGuidance(
      analysis as LeafAnalysisResult
    );
    return res.json({ guidance });
  } catch (err: unknown) {
    const message =
      err instanceof Error
        ? err.message
        : 'Unable to generate plant-care guidance.';
    console.error('[plant-care] error:', message);
    return res.status(500).json({ error: message });
  }
});

async function startServer() {
  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.resolve(__dirname, '..', 'dist');
    app.use(express.static(distPath));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  app.listen(PORT, () => {
    console.log(`PhytoScan ResNet50 server running at http://localhost:${PORT}`);
    setTimeout(() => {
      loadResNet50Model()
        .then(() => {
          weightsLoaded = true;
          console.log('[ResNet50] PlantPathology 47-class weights loaded and ready.');
        })
        .catch((err: unknown) => {
          weightsError =
            err instanceof Error ? err.message : 'Failed to load ResNet50 weights.';
          console.error('[ResNet50] Weight warmup error:', weightsError);
        });
    }, 300);
  });
}

startServer();
