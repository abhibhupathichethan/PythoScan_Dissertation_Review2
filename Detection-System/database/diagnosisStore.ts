import type {
  DiagnosisRecord,
  LeafAnalysisResult,
  PlantCareGuidance,
} from '../shared/types/diagnostics';

export interface AuthUser {
  id: string;
  email: string;
  displayName: string;
}

export class UnauthorizedError extends Error {
  constructor(message = 'Authentication required. Please sign in.') {
    super(message);
    this.name = 'UnauthorizedError';
  }
}

// Held strictly in JS memory (never localStorage or sessionStorage)
let memorySessionToken: string | null = null;
let sessionExpiredHandler: (() => void) | null = null;

export function setSessionExpiredHandler(handler: (() => void) | null): void {
  sessionExpiredHandler = handler;
}

export function sanitizeRecordId(raw: string): string {
  const cleaned = raw.replace(/[^a-zA-Z0-9_-]/g, '_').slice(0, 128);
  return cleaned.length > 0 ? cleaned : `diag_${Date.now()}`;
}

async function apiRequest<T>(
  url: string,
  options: RequestInit = {}
): Promise<T> {
  const headers = new Headers(options.headers);
  headers.set('X-PhytoScan-Client', '1');
  if (memorySessionToken && !headers.has('Authorization')) {
    headers.set('Authorization', `Bearer ${memorySessionToken}`);
  }
  if (options.body && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json');
  }

  const res = await fetch(url, {
    ...options,
    headers,
    credentials: 'same-origin',
  });

  const text = await res.text();
  let data: Record<string, unknown> | null = null;
  try {
    data = text ? (JSON.parse(text) as Record<string, unknown>) : null;
  } catch {
    data = null;
  }

  if (!res.ok) {
    const message =
      (data && typeof data.error === 'string' && data.error) ||
      `Request failed (${res.status})`;
    if (res.status === 401) {
      memorySessionToken = null;
      sessionExpiredHandler?.();
      throw new UnauthorizedError(message);
    }
    throw new Error(message);
  }

  return (data ?? {}) as T;
}

export async function getCurrentUser(): Promise<AuthUser | null> {
  const res = await apiRequest<{ user: AuthUser | null }>('/api/auth/me', {
    method: 'GET',
  });
  return res.user ?? null;
}

export async function registerWithEmail(params: {
  email: string;
  password: string;
  displayName?: string;
}): Promise<AuthUser> {
  const res = await apiRequest<{ user: AuthUser; sessionToken?: string }>(
    '/api/auth/register',
    {
      method: 'POST',
      body: JSON.stringify(params),
    }
  );
  memorySessionToken = res.sessionToken ?? null;
  return res.user;
}

export async function loginWithEmail(params: {
  email: string;
  password: string;
}): Promise<AuthUser> {
  const res = await apiRequest<{ user: AuthUser; sessionToken?: string }>(
    '/api/auth/login',
    {
      method: 'POST',
      body: JSON.stringify(params),
    }
  );
  memorySessionToken = res.sessionToken ?? null;
  return res.user;
}

export async function logoutSession(): Promise<void> {
  try {
    await apiRequest<{ ok: boolean }>('/api/auth/logout', {
      method: 'POST',
    });
  } finally {
    memorySessionToken = null;
  }
}

export async function fetchDiagnosesFromServer(): Promise<DiagnosisRecord[]> {
  const res = await apiRequest<{ records: DiagnosisRecord[] }>('/api/diagnoses', {
    method: 'GET',
  });
  return Array.isArray(res.records) ? res.records : [];
}

export async function saveDiagnosisToServer(
  record: DiagnosisRecord
): Promise<void> {
  await apiRequest<{ record: DiagnosisRecord }>('/api/diagnoses', {
    method: 'POST',
    body: JSON.stringify({ record }),
  });
}

export async function saveDiagnosisIfMissingOnServer(
  record: DiagnosisRecord
): Promise<void> {
  await apiRequest<{ record: DiagnosisRecord }>('/api/diagnoses', {
    method: 'POST',
    body: JSON.stringify({ record, ifMissing: true }),
  });
}

export async function updateDiagnosisSnapshotsOnServer(
  diagnosisId: string,
  thumbnailDataUrl: string | null,
  gradCamDataUrl: string | null
): Promise<void> {
  const safeId = sanitizeRecordId(diagnosisId);
  await apiRequest<{ ok: boolean }>(
    `/api/diagnoses/${encodeURIComponent(safeId)}/snapshots`,
    {
      method: 'PATCH',
      body: JSON.stringify({ thumbnailDataUrl, gradCamDataUrl }),
    }
  );
}

export async function deleteDiagnosisFromServer(
  diagnosisId: string
): Promise<void> {
  const safeId = sanitizeRecordId(diagnosisId);
  await apiRequest<{ ok: boolean }>(
    `/api/diagnoses/${encodeURIComponent(safeId)}`,
    {
      method: 'DELETE',
    }
  );
}

export async function clearDiagnosesFromServer(): Promise<void> {
  await apiRequest<{ ok: boolean }>('/api/diagnoses', {
    method: 'DELETE',
  });
}

export async function requestPlantCareGuidance(
  analysis: LeafAnalysisResult
): Promise<PlantCareGuidance> {
  const res = await apiRequest<{ guidance: PlantCareGuidance }>('/api/plant-care', {
    method: 'POST',
    body: JSON.stringify({ analysis }),
  });
  return res.guidance;
}

export async function updateDiagnosisPlantCareOnServer(
  diagnosisId: string,
  plantCare: PlantCareGuidance
): Promise<void> {
  const safeId = sanitizeRecordId(diagnosisId);
  await apiRequest<{ ok: boolean }>(
    `/api/diagnoses/${encodeURIComponent(safeId)}/plant-care`,
    {
      method: 'PATCH',
      body: JSON.stringify({ plantCare }),
    }
  );
}
