import crypto from 'crypto';
import fs from 'fs';
import path from 'path';
import { DatabaseSync } from 'node:sqlite';
import type {
  ConfidenceTier,
  DiagnosisRecord,
  PlantCareGuidance,
} from '../shared/types/diagnostics.ts';

export interface AuthUser {
  id: string;
  email: string;
  displayName: string;
}

const SESSION_TTL_MS = 7 * 24 * 60 * 60 * 1000; // 7 days
const MAX_ID_LEN = 128;
const MAX_LABEL_LEN = 160;
const MAX_CLASS_LEN = 80;
const MAX_PRED_LEN = 200;
const MAX_CROP_LEN = 64;
const MAX_TEXT_LEN = 120;
const MAX_OBS_LEN = 400;
const MAX_DATA_URI_LEN = 180_000;

const DUMMY_HASH =
  'scrypt$00000000000000000000000000000000$' +
  '0000000000000000000000000000000000000000000000000000000000000000' +
  '0000000000000000000000000000000000000000000000000000000000000000';

let dbInstance: DatabaseSync | null = null;

function getDb(): DatabaseSync {
  if (dbInstance) return dbInstance;

  const dataDir = path.resolve(process.cwd(), 'data');
  fs.mkdirSync(dataDir, { recursive: true });
  const dbPath = path.join(dataDir, 'phytoscan.db');

  const db = new DatabaseSync(dbPath);
  db.exec(`
    PRAGMA journal_mode = WAL;
    PRAGMA foreign_keys = ON;

    CREATE TABLE IF NOT EXISTS users (
      id TEXT PRIMARY KEY,
      email TEXT NOT NULL UNIQUE COLLATE NOCASE,
      display_name TEXT NOT NULL,
      password_hash TEXT NOT NULL,
      created_at TEXT NOT NULL,
      updated_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS sessions (
      token_hash TEXT PRIMARY KEY,
      user_id TEXT NOT NULL,
      expires_at INTEGER NOT NULL,
      created_at TEXT NOT NULL,
      FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
    );

    CREATE INDEX IF NOT EXISTS idx_sessions_user_id ON sessions(user_id);
    CREATE INDEX IF NOT EXISTS idx_sessions_expires_at ON sessions(expires_at);

    CREATE TABLE IF NOT EXISTS diagnoses (
      id TEXT NOT NULL,
      user_id TEXT NOT NULL,
      specimen_label TEXT NOT NULL,
      thumbnail_data_url TEXT NOT NULL,
      gradcam_data_url TEXT,
      payload_json TEXT NOT NULL,
      analyzed_at TEXT NOT NULL,
      updated_at TEXT NOT NULL,
      PRIMARY KEY (id, user_id),
      FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
    );

    CREATE INDEX IF NOT EXISTS idx_diagnoses_user_time
      ON diagnoses(user_id, analyzed_at DESC);
  `);

  dbInstance = db;
  return db;
}

function scryptAsync(password: string, salt: string): Promise<Buffer> {
  return new Promise((resolve, reject) => {
    crypto.scrypt(password, salt, 64, { N: 16384, r: 8, p: 1 }, (err, key) => {
      if (err) reject(err);
      else resolve(key);
    });
  });
}

async function hashPassword(password: string): Promise<string> {
  const salt = crypto.randomBytes(16).toString('hex');
  const derived = await scryptAsync(password, salt);
  return `scrypt$${salt}$${derived.toString('hex')}`;
}

async function verifyPassword(password: string, storedHash: string): Promise<boolean> {
  const parts = storedHash.split('$');
  if (parts.length !== 3 || parts[0] !== 'scrypt') {
    await scryptAsync(password, '00000000000000000000000000000000');
    return false;
  }
  const [, salt, hexKey] = parts;
  const derived = await scryptAsync(password, salt);
  const expected = Buffer.from(hexKey, 'hex');
  if (derived.length !== expected.length) return false;
  return crypto.timingSafeEqual(derived, expected);
}

function hashSessionToken(token: string): string {
  return crypto.createHash('sha256').update(token, 'utf8').digest('hex');
}

export function normalizeEmail(raw: unknown): string | null {
  if (typeof raw !== 'string') return null;
  const email = raw.trim().toLowerCase();
  if (!email || email.length > 254) return null;
  if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email)) return null;
  return email;
}

export function normalizeDisplayName(raw: unknown, email: string): string {
  const cleaned =
    typeof raw === 'string'
      ? raw.replace(/[\u0000-\u001F\u007F]/g, '').trim().slice(0, 80)
      : '';
  if (cleaned) return cleaned;
  const localPart = email.split('@')[0] || 'PhytoScan User';
  return localPart.slice(0, 80);
}

export function sanitizeDiagnosisId(raw: unknown): string {
  const str = typeof raw === 'string' ? raw : '';
  const cleaned = str.replace(/[^a-zA-Z0-9_-]/g, '_').slice(0, MAX_ID_LEN);
  return cleaned.length > 0 ? cleaned : `diag_${Date.now()}`;
}

function clampString(val: unknown, maxLen: number, fallback: string): string {
  const str = typeof val === 'string' ? val.trim() : '';
  if (!str) return fallback;
  return str.slice(0, maxLen);
}

function finiteOr(val: unknown, fallback: number): number {
  const n = Number(val);
  return Number.isFinite(n) ? n : fallback;
}

export function sanitizeImageDataUri(val: unknown): string {
  if (typeof val !== 'string') return '';
  if (val.length > MAX_DATA_URI_LEN) return '';
  if (!/^data:image\/(png|jpeg|jpg|webp);base64,[A-Za-z0-9+/=]+$/i.test(val)) {
    return '';
  }
  return val;
}

export async function registerUser(params: {
  email: unknown;
  password: unknown;
  displayName?: unknown;
}): Promise<{ user?: AuthUser; error?: string; status?: number }> {
  const email = normalizeEmail(params.email);
  if (!email) {
    return { error: 'Please enter a valid email address.', status: 400 };
  }

  if (typeof params.password !== 'string') {
    return { error: 'Password is required.', status: 400 };
  }
  if (params.password.length < 8) {
    return { error: 'Password must be at least 8 characters long.', status: 400 };
  }
  if (params.password.length > 128) {
    return { error: 'Password must be 128 characters or fewer.', status: 400 };
  }

  const db = getDb();
  const existing = db
    .prepare('SELECT id FROM users WHERE email = ?')
    .get(email) as { id: string } | undefined;
  if (existing) {
    return {
      error: 'An account with this email already exists. Please sign in instead.',
      status: 409,
    };
  }

  const id = `usr_${crypto.randomUUID()}`;
  const displayName = normalizeDisplayName(params.displayName, email);
  const passwordHash = await hashPassword(params.password);
  const now = new Date().toISOString();

  db.prepare(
    `INSERT INTO users (id, email, display_name, password_hash, created_at, updated_at)
     VALUES (?, ?, ?, ?, ?, ?)`
  ).run(id, email, displayName, passwordHash, now, now);

  return { user: { id, email, displayName } };
}

export async function authenticateUser(params: {
  email: unknown;
  password: unknown;
}): Promise<{ user?: AuthUser; error?: string; status?: number }> {
  const email = normalizeEmail(params.email);
  if (!email || typeof params.password !== 'string' || params.password.length === 0) {
    return { error: 'Email and password are required.', status: 400 };
  }
  if (params.password.length > 128) {
    return { error: 'Invalid email or password.', status: 401 };
  }

  const db = getDb();
  const row = db
    .prepare(
      'SELECT id, email, display_name, password_hash FROM users WHERE email = ?'
    )
    .get(email) as
    | { id: string; email: string; display_name: string; password_hash: string }
    | undefined;

  const isMatch = await verifyPassword(
    params.password,
    row ? row.password_hash : DUMMY_HASH
  );

  if (!row || !isMatch) {
    return { error: 'Invalid email or password.', status: 401 };
  }

  return {
    user: {
      id: row.id,
      email: row.email,
      displayName: row.display_name,
    },
  };
}

export function createSession(userId: string): {
  token: string;
  expiresAt: number;
} {
  const db = getDb();
  const token = crypto.randomBytes(32).toString('base64url');
  const tokenHash = hashSessionToken(token);
  const nowMs = Date.now();
  const expiresAt = nowMs + SESSION_TTL_MS;
  const nowIso = new Date(nowMs).toISOString();

  db.prepare('DELETE FROM sessions WHERE expires_at <= ?').run(nowMs);
  db.prepare(
    `INSERT INTO sessions (token_hash, user_id, expires_at, created_at)
     VALUES (?, ?, ?, ?)`
  ).run(tokenHash, userId, expiresAt, nowIso);

  return { token, expiresAt };
}

export function getSessionUser(token: string | undefined | null): AuthUser | null {
  if (!token || typeof token !== 'string' || token.length < 16) return null;

  const db = getDb();
  const tokenHash = hashSessionToken(token);
  const nowMs = Date.now();

  const row = db
    .prepare(
      `SELECT u.id, u.email, u.display_name, s.expires_at
       FROM sessions s
       JOIN users u ON u.id = s.user_id
       WHERE s.token_hash = ?`
    )
    .get(tokenHash) as
    | { id: string; email: string; display_name: string; expires_at: number }
    | undefined;

  if (!row) return null;

  if (row.expires_at <= nowMs) {
    db.prepare('DELETE FROM sessions WHERE token_hash = ?').run(tokenHash);
    return null;
  }

  return {
    id: row.id,
    email: row.email,
    displayName: row.display_name,
  };
}

export function revokeSession(token: string | undefined | null): void {
  if (!token || typeof token !== 'string') return;
  const db = getDb();
  db.prepare('DELETE FROM sessions WHERE token_hash = ?').run(hashSessionToken(token));
}

function normalizeDiagnosisRecord(rawRecord: DiagnosisRecord): DiagnosisRecord {
  const id = sanitizeDiagnosisId(rawRecord.id);
  const a = rawRecord.analysis;
  const predictedClass = clampString(a?.predictedClass, MAX_CLASS_LEN, 'Tomato___healthy')
    .replace(/[^A-Za-z0-9_(), -]/g, '_');

  const rawGrid = Array.isArray(a?.gradCamGrid) ? a.gradCamGrid.slice(0, 1024) : [];
  const gradCamGrid =
    rawGrid.length > 0
      ? rawGrid.map((v) => Math.max(0, Math.min(1, finiteOr(v, 0))))
      : [0];

  const rawPreds = Array.isArray(a?.topPredictions) ? a.topPredictions.slice(0, 47) : [];
  const topPredictions =
    rawPreds.length > 0
      ? rawPreds.map((p) => ({
          classId: clampString(p?.classId, MAX_CLASS_LEN, predictedClass),
          probability: Math.max(0, Math.min(1, finiteOr(p?.probability, 0))),
        }))
      : [{ classId: predictedClass, probability: 1 }];

  const rawObs = Array.isArray(a?.visualObservations) ? a.visualObservations.slice(0, 6) : [];
  const visualObservations =
    rawObs.length > 0
      ? rawObs.map((o) => clampString(o, MAX_OBS_LEN, 'Observed leaf characteristics.'))
      : ['Classification generated by ResNet50.'];

  const analyzedAtRaw = clampString(a?.analyzedAt, 64, new Date().toISOString());
  const analyzedAt = Number.isNaN(Date.parse(analyzedAtRaw))
    ? new Date().toISOString()
    : analyzedAtRaw;

  const thumbnailDataUrl = sanitizeImageDataUri(rawRecord.thumbnailDataUrl);
  const gradCamCleaned = sanitizeImageDataUri(rawRecord.gradCamDataUrl);
  const confidence = Math.max(0, Math.min(1, finiteOr(a?.confidence, 0)));
  const topMargin =
    typeof a?.topMargin === 'number' && Number.isFinite(a.topMargin)
      ? Math.max(0, Math.min(1, a.topMargin))
      : undefined;
  const viewAgreement =
    typeof a?.viewAgreement === 'number' && Number.isFinite(a.viewAgreement)
      ? Math.max(0, Math.min(1, a.viewAgreement))
      : undefined;
  const normalizedEntropy =
    typeof a?.normalizedEntropy === 'number' && Number.isFinite(a.normalizedEntropy)
      ? Math.max(0, Math.min(1, a.normalizedEntropy))
      : undefined;
  const confidenceTier: ConfidenceTier | undefined =
    a?.confidenceTier === 'high' ||
    a?.confidenceTier === 'moderate' ||
    a?.confidenceTier === 'low'
      ? a.confidenceTier
      : undefined;
  const abstainRecommended =
    typeof a?.abstainRecommended === 'boolean'
      ? a.abstainRecommended
      : undefined;
  const trainedClassCount =
    typeof a?.trainedClassCount === 'number' && Number.isFinite(a.trainedClassCount)
      ? Math.max(1, Math.min(100, Math.round(a.trainedClassCount)))
      : undefined;
  const catalogClassCount =
    typeof a?.catalogClassCount === 'number' && Number.isFinite(a.catalogClassCount)
      ? Math.max(1, Math.min(100, Math.round(a.catalogClassCount)))
      : undefined;
  const plantCare = sanitizePlantCare(a?.plantCare);

  return {
    id,
    specimenLabel: clampString(rawRecord.specimenLabel, MAX_LABEL_LEN, 'Leaf Specimen'),
    thumbnailDataUrl,
    gradCamDataUrl: gradCamCleaned || null,
    analysis: {
      predictedClass,
      readablePrediction: clampString(a?.readablePrediction, MAX_PRED_LEN, predictedClass),
      crop: clampString(a?.crop, MAX_CROP_LEN, 'Plant'),
      conditionName: clampString(a?.conditionName, MAX_TEXT_LEN, 'Condition'),
      pathogen: clampString(a?.pathogen, MAX_TEXT_LEN, 'None'),
      isHealthy: Boolean(a?.isHealthy),
      confidence,
      ...(topMargin !== undefined ? { topMargin } : {}),
      ...(viewAgreement !== undefined ? { viewAgreement } : {}),
      ...(normalizedEntropy !== undefined ? { normalizedEntropy } : {}),
      ...(confidenceTier !== undefined ? { confidenceTier } : {}),
      ...(abstainRecommended !== undefined ? { abstainRecommended } : {}),
      ...(trainedClassCount !== undefined ? { trainedClassCount } : {}),
      ...(catalogClassCount !== undefined ? { catalogClassCount } : {}),
      topPredictions,
      gradCamGrid,
      gradCamGridSize: Math.max(1, Math.min(32, Math.round(finiteOr(a?.gradCamGridSize, 28)))),
      visualObservations,
      leafCoverageEstimate: Math.max(
        0,
        Math.min(100, finiteOr(a?.leafCoverageEstimate, 0))
      ),
      inferenceMs:
        typeof a?.inferenceMs === 'number' && Number.isFinite(a.inferenceMs)
          ? Math.max(0, a.inferenceMs)
          : undefined,
      analyzedAt,
      imageWidth: Math.max(1, Math.round(finiteOr(a?.imageWidth, 224))),
      imageHeight: Math.max(1, Math.round(finiteOr(a?.imageHeight, 224))),
      ...(plantCare ? { plantCare } : {}),
    },
  };
}

function sanitizePlantCare(raw: unknown): PlantCareGuidance | undefined {
  if (!raw || typeof raw !== 'object') return undefined;
  const pc = raw as Record<string, unknown>;
  const source =
    pc.source === 'local-ollama' ||
    pc.source === 'abstention-gate' ||
    pc.source === 'local-pathology-kb'
      ? pc.source
      : null;
  if (!source) return undefined;

  const sanitizeList = (arr: unknown): string[] =>
    Array.isArray(arr)
      ? arr
          .slice(0, 8)
          .map((item) => clampString(item, 400, ''))
          .filter(Boolean)
      : [];

  return {
    source,
    modelName:
      typeof pc.modelName === 'string'
        ? clampString(pc.modelName, 80, '') || undefined
        : undefined,
    generatedAt: clampString(pc.generatedAt, 64, new Date().toISOString()),
    confidenceStatus:
      pc.confidenceStatus === 'uncertain' ? 'uncertain' : 'sufficient',
    summary: clampString(pc.summary, 1200, ''),
    symptomsToConfirm: sanitizeList(pc.symptomsToConfirm),
    nonChemicalManagement: sanitizeList(pc.nonChemicalManagement),
    preventiveCare: sanitizeList(pc.preventiveCare),
    chemicalSafetyNote: clampString(pc.chemicalSafetyNote, 800, ''),
    expertReferral: clampString(pc.expertReferral, 800, ''),
    disclaimer: clampString(pc.disclaimer, 800, ''),
    warning:
      typeof pc.warning === 'string'
        ? clampString(pc.warning, 600, '') || undefined
        : undefined,
  };
}

export function listUserDiagnoses(userId: string): DiagnosisRecord[] {
  const db = getDb();
  const rows = db
    .prepare(
      `SELECT id, specimen_label, thumbnail_data_url, gradcam_data_url, payload_json
       FROM diagnoses
       WHERE user_id = ?
       ORDER BY analyzed_at DESC
       LIMIT 25`
    )
    .all(userId) as Array<{
    id: string;
    specimen_label: string;
    thumbnail_data_url: string;
    gradcam_data_url: string | null;
    payload_json: string;
  }>;

  const records: DiagnosisRecord[] = [];
  for (const row of rows) {
    try {
      const analysis = JSON.parse(row.payload_json) as DiagnosisRecord['analysis'];
      records.push({
        id: row.id,
        specimenLabel: row.specimen_label,
        thumbnailDataUrl: row.thumbnail_data_url || '',
        gradCamDataUrl: row.gradcam_data_url || null,
        analysis,
      });
    } catch {
      // Skip malformed legacy row
    }
  }
  return records;
}

export function upsertUserDiagnosis(
  userId: string,
  rawRecord: DiagnosisRecord,
  options?: { ifMissing?: boolean }
): DiagnosisRecord {
  const db = getDb();
  const record = normalizeDiagnosisRecord(rawRecord);
  const now = new Date().toISOString();
  const payloadJson = JSON.stringify(record.analysis);

  if (options?.ifMissing) {
    db.prepare(
      `INSERT OR IGNORE INTO diagnoses (
         id, user_id, specimen_label, thumbnail_data_url, gradcam_data_url,
         payload_json, analyzed_at, updated_at
       ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)`
    ).run(
      record.id,
      userId,
      record.specimenLabel,
      record.thumbnailDataUrl,
      record.gradCamDataUrl,
      payloadJson,
      record.analysis.analyzedAt,
      now
    );
  } else {
    db.prepare(
      `INSERT INTO diagnoses (
         id, user_id, specimen_label, thumbnail_data_url, gradcam_data_url,
         payload_json, analyzed_at, updated_at
       ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
       ON CONFLICT(id, user_id) DO UPDATE SET
         specimen_label = excluded.specimen_label,
         thumbnail_data_url = CASE
           WHEN excluded.thumbnail_data_url != '' THEN excluded.thumbnail_data_url
           ELSE diagnoses.thumbnail_data_url
         END,
         gradcam_data_url = COALESCE(excluded.gradcam_data_url, diagnoses.gradcam_data_url),
         payload_json = excluded.payload_json,
         analyzed_at = excluded.analyzed_at,
         updated_at = excluded.updated_at`
    ).run(
      record.id,
      userId,
      record.specimenLabel,
      record.thumbnailDataUrl,
      record.gradCamDataUrl,
      payloadJson,
      record.analysis.analyzedAt,
      now
    );
  }

  return record;
}

export function updateUserDiagnosisSnapshots(
  userId: string,
  diagnosisId: string,
  thumbnailDataUrl: unknown,
  gradCamDataUrl: unknown
): boolean {
  const db = getDb();
  const safeId = sanitizeDiagnosisId(diagnosisId);
  const thumb = sanitizeImageDataUri(thumbnailDataUrl);
  const gradCam = sanitizeImageDataUri(gradCamDataUrl);
  if (!thumb && !gradCam) return false;

  const result = db
    .prepare(
      `UPDATE diagnoses
       SET thumbnail_data_url = CASE WHEN ? != '' THEN ? ELSE thumbnail_data_url END,
           gradcam_data_url = CASE WHEN ? != '' THEN ? ELSE gradcam_data_url END,
           updated_at = ?
       WHERE id = ? AND user_id = ?`
    )
    .run(thumb, thumb, gradCam, gradCam, new Date().toISOString(), safeId, userId);

  return Number(result.changes) > 0;
}

export function updateUserDiagnosisPlantCare(
  userId: string,
  diagnosisId: string,
  rawPlantCare: unknown
): boolean {
  const db = getDb();
  const safeId = sanitizeDiagnosisId(diagnosisId);
  const plantCare = sanitizePlantCare(rawPlantCare);
  if (!plantCare) return false;

  const row = db
    .prepare('SELECT payload_json FROM diagnoses WHERE id = ? AND user_id = ?')
    .get(safeId, userId) as { payload_json: string } | undefined;
  if (!row) return false;

  try {
    const analysis = JSON.parse(row.payload_json) as DiagnosisRecord['analysis'];
    analysis.plantCare = plantCare;
    const result = db
      .prepare(
        'UPDATE diagnoses SET payload_json = ?, updated_at = ? WHERE id = ? AND user_id = ?'
      )
      .run(JSON.stringify(analysis), new Date().toISOString(), safeId, userId);
    return Number(result.changes) > 0;
  } catch {
    return false;
  }
}

export function deleteUserDiagnosis(userId: string, diagnosisId: string): boolean {
  const db = getDb();
  const safeId = sanitizeDiagnosisId(diagnosisId);
  const result = db
    .prepare('DELETE FROM diagnoses WHERE id = ? AND user_id = ?')
    .run(safeId, userId);
  return Number(result.changes) > 0;
}

export function clearUserDiagnoses(userId: string): number {
  const db = getDb();
  const result = db.prepare('DELETE FROM diagnoses WHERE user_id = ?').run(userId);
  return Number(result.changes);
}
