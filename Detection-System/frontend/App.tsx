import { useCallback, useEffect, useRef, useState } from 'react';
import { LogIn, LogOut } from 'lucide-react';
import { AnalyzeView } from './components/AnalyzeView';
import { AuthModal } from './components/AuthModal';
import { HistoryView } from './components/HistoryView';
import { ReportView } from './components/ReportView';
import { SAMPLE_SPECIMENS } from './data/sampleSpecimens';
import {
  clearDiagnosesFromServer,
  deleteDiagnosisFromServer,
  fetchDiagnosesFromServer,
  getCurrentUser,
  logoutSession,
  requestPlantCareGuidance,
  sanitizeRecordId,
  saveDiagnosisToServer,
  setSessionExpiredHandler,
  UnauthorizedError,
  updateDiagnosisPlantCareOnServer,
  updateDiagnosisSnapshotsOnServer,
  type AuthUser,
} from '../database/diagnosisStore';
import type { DiagnosisRecord, LeafAnalysisResult } from '../shared/types/diagnostics';

type ActiveTab = 'analyze' | 'history' | 'report';

const LEGACY_HISTORY_STORAGE_KEY = 'phytoscan_resnet50_history_v1';
const GUEST_HISTORY_STORAGE_KEY = 'phytoscan_guest_history_v1';

async function imageUrlToBase64(
  src: string
): Promise<{ base64: string; mimeType: string; width: number; height: number }> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    if (/^https?:\/\//i.test(src)) {
      img.crossOrigin = 'anonymous';
    }
    img.onload = () => {
      const maxDim = 768;
      const scale = Math.min(
        1,
        maxDim / Math.max(img.naturalWidth, img.naturalHeight)
      );
      const w = Math.max(1, Math.round(img.naturalWidth * scale));
      const h = Math.max(1, Math.round(img.naturalHeight * scale));
      const canvas = document.createElement('canvas');
      canvas.width = w;
      canvas.height = h;
      const ctx = canvas.getContext('2d');
      if (!ctx) {
        reject(new Error('Could not initialize image canvas context.'));
        return;
      }
      ctx.fillStyle = '#808080';
      ctx.fillRect(0, 0, w, h);
      ctx.drawImage(img, 0, 0, w, h);
      const dataUrl = canvas.toDataURL('image/jpeg', 0.9);
      const base64 = dataUrl.split(',')[1] ?? '';
      resolve({
        base64,
        mimeType: 'image/jpeg',
        width: img.naturalWidth,
        height: img.naturalHeight,
      });
    };
    img.onerror = () => reject(new Error('Failed to load selected leaf image.'));
    img.src = src;
  });
}

function loadGuestHistory(): DiagnosisRecord[] {
  try {
    // Clear legacy unscoped key so prior user histories never leak across sessions
    localStorage.removeItem(LEGACY_HISTORY_STORAGE_KEY);
    const raw = localStorage.getItem(GUEST_HISTORY_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function clearGuestStorage(): void {
  try {
    localStorage.removeItem(LEGACY_HISTORY_STORAGE_KEY);
    localStorage.removeItem(GUEST_HISTORY_STORAGE_KEY);
  } catch {
    // Ignore storage errors
  }
}

export default function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>('analyze');
  const [history, setHistory] = useState<DiagnosisRecord[]>([]);
  const [activeRecordId, setActiveRecordId] = useState<string | null>(null);

  const [user, setUser] = useState<AuthUser | null>(null);
  const [authReady, setAuthReady] = useState<boolean>(false);
  const [accountSynced, setAccountSynced] = useState<boolean>(false);
  const [authModalOpen, setAuthModalOpen] = useState<boolean>(false);
  const [authError, setAuthError] = useState<string | null>(null);

  const [activeImageSrc, setActiveImageSrc] = useState<string | null>(
    SAMPLE_SPECIMENS[0].imageUrl
  );
  const [activeSpecimenLabel, setActiveSpecimenLabel] = useState<string>(
    SAMPLE_SPECIMENS[0].label
  );
  const [analysis, setAnalysis] = useState<LeafAnalysisResult | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [isGeneratingCare, setIsGeneratingCare] = useState<boolean>(false);
  const [careError, setCareError] = useState<string | null>(null);

  const requestCounterRef = useRef(0);
  const activeLabelRef = useRef(activeSpecimenLabel);
  activeLabelRef.current = activeSpecimenLabel;
  const userRef = useRef<AuthUser | null>(user);
  userRef.current = user;
  const pendingCreatePromisesRef = useRef<Map<string, Promise<void>>>(new Map());
  const bootAnalysisStartedRef = useRef(false);

  // Only persist history to guest localStorage when explicitly in unauthenticated guest mode
  useEffect(() => {
    if (!authReady || user !== null) return;
    try {
      localStorage.setItem(
        GUEST_HISTORY_STORAGE_KEY,
        JSON.stringify(history.slice(0, 25))
      );
    } catch {
      // Ignore quota errors
    }
  }, [history, authReady, user]);

  const loadAccountHistory = useCallback(async (activeUser: AuthUser) => {
    userRef.current = activeUser;
    setUser(activeUser);
    setAuthError(null);
    // Wipe guest localStorage & in-memory history before loading this user's private records
    clearGuestStorage();
    setHistory([]);
    setActiveRecordId(null);

    try {
      const serverRecords = await fetchDiagnosesFromServer();
      if (userRef.current?.id !== activeUser.id) return;
      setAccountSynced(true);
      setHistory(serverRecords.slice(0, 25));
      if (serverRecords.length > 0) {
        const latest = serverRecords[0];
        setActiveRecordId(latest.id);
        if (latest.thumbnailDataUrl) {
          setActiveImageSrc(latest.thumbnailDataUrl);
        }
        setActiveSpecimenLabel(latest.specimenLabel);
        setAnalysis(latest.analysis);
      } else {
        setActiveImageSrc(SAMPLE_SPECIMENS[0].imageUrl);
        setActiveSpecimenLabel(SAMPLE_SPECIMENS[0].label);
        setAnalysis(null);
      }
    } catch (err: unknown) {
      if (!(err instanceof UnauthorizedError)) {
        console.error('Failed to load user diagnoses from SQLite:', err);
      }
      setAccountSynced(false);
    }
  }, []);

  // Restore SQLite Express session on page load
  useEffect(() => {
    setSessionExpiredHandler(() => {
      userRef.current = null;
      setUser(null);
      setAccountSynced(false);
      setHistory([]);
      setActiveRecordId(null);
      clearGuestStorage();
    });

    let cancelled = false;
    (async () => {
      try {
        const current = await getCurrentUser();
        if (cancelled) return;
        if (current) {
          setAuthReady(true);
          await loadAccountHistory(current);
        } else {
          const guestRecords = loadGuestHistory();
          setUser(null);
          setAccountSynced(false);
          setHistory(guestRecords);
          if (guestRecords.length > 0) {
            const latest = guestRecords[0];
            setActiveRecordId(latest.id);
            if (latest.thumbnailDataUrl) {
              setActiveImageSrc(latest.thumbnailDataUrl);
            }
            setActiveSpecimenLabel(latest.specimenLabel);
            setAnalysis(latest.analysis);
          }
          setAuthReady(true);
        }
      } catch {
        if (!cancelled) {
          setUser(null);
          setAccountSynced(false);
          setHistory(loadGuestHistory());
          setAuthReady(true);
        }
      }
    })();

    return () => {
      cancelled = true;
      setSessionExpiredHandler(null);
    };
  }, [loadAccountHistory]);

  const handleOpenSignIn = useCallback(() => {
    setAuthError(null);
    setAuthModalOpen(true);
  }, []);

  const handleAuthenticated = useCallback(
    (signedInUser: AuthUser) => {
      void loadAccountHistory(signedInUser);
    },
    [loadAccountHistory]
  );

  const handleSignOut = useCallback(async () => {
    setAuthError(null);
    try {
      await logoutSession();
    } catch (err: unknown) {
      setAuthError(err instanceof Error ? err.message : 'Unable to sign out.');
    } finally {
      // Strictly clear authenticated user's history from memory and browser storage on logout
      userRef.current = null;
      setUser(null);
      setAccountSynced(false);
      setHistory([]);
      setActiveRecordId(null);
      setAnalysis(null);
      setActiveImageSrc(SAMPLE_SPECIMENS[0].imageUrl);
      setActiveSpecimenLabel(SAMPLE_SPECIMENS[0].label);
      clearGuestStorage();
    }
  }, []);

  const persistNewRecord = useCallback(async (record: DiagnosisRecord, expectedUserId: string) => {
    if (userRef.current?.id !== expectedUserId) return;

    const safeId = sanitizeRecordId(record.id);
    const task = saveDiagnosisToServer({ ...record, id: safeId });
    pendingCreatePromisesRef.current.set(safeId, task);
    try {
      await task;
      if (userRef.current?.id === expectedUserId) {
        setAccountSynced(true);
      }
    } catch (err) {
      if (!(err instanceof UnauthorizedError)) {
        console.error('Failed to persist diagnosis to SQLite:', err);
      }
    } finally {
      pendingCreatePromisesRef.current.delete(safeId);
    }
  }, []);

  const generateCareForAnalysis = useCallback(
    async (
      targetAnalysis: LeafAnalysisResult,
      targetRecordId: string | null,
      expectedUserId: string | null
    ) => {
      setIsGeneratingCare(true);
      setCareError(null);
      try {
        const guidance = await requestPlantCareGuidance(targetAnalysis);
        if ((userRef.current?.id ?? null) !== expectedUserId) return;

        setAnalysis((prev) => {
          if (!prev || prev.analyzedAt !== targetAnalysis.analyzedAt) return prev;
          return { ...prev, plantCare: guidance };
        });

        if (targetRecordId) {
          setHistory((prev) =>
            prev.map((rec) =>
              rec.id === targetRecordId
                ? { ...rec, analysis: { ...rec.analysis, plantCare: guidance } }
                : rec
            )
          );

          if (expectedUserId) {
            const safeId = sanitizeRecordId(targetRecordId);
            const pending = pendingCreatePromisesRef.current.get(safeId);
            if (pending) {
              await pending;
            }
            if ((userRef.current?.id ?? null) === expectedUserId) {
              await updateDiagnosisPlantCareOnServer(safeId, guidance);
            }
          }
        }
      } catch (err: unknown) {
        if (!(err instanceof UnauthorizedError)) {
          setCareError(
            err instanceof Error
              ? err.message
              : 'Unable to load plant-care guidance.'
          );
        }
      } finally {
        setIsGeneratingCare(false);
      }
    },
    []
  );

  const runDiagnosisForImage = useCallback(
    async (src: string, label: string, options?: { recordInHistory?: boolean }) => {
      const recordInHistory = options?.recordInHistory ?? true;
      const reqId = ++requestCounterRef.current;
      const initiatedUserId = userRef.current?.id ?? null;
      setIsAnalyzing(true);
      setError(null);
      setCareError(null);

      try {
        const { base64, mimeType, width, height } = await imageUrlToBase64(src);
        const requestBody = JSON.stringify({
          imageBase64: base64,
          mimeType,
          imageWidth: width,
          imageHeight: height,
        });

        let response: Response | null = null;
        let rawText = '';
        for (let attempt = 0; attempt < 3; attempt++) {
          response = await fetch('/api/analyze-leaf', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: requestBody,
          });
          if (reqId !== requestCounterRef.current) return;

          rawText = await response.text();
          const isTransientProxy =
            response.status === 429 ||
            response.status === 502 ||
            response.status === 503 ||
            /rate exceeded/i.test(rawText);

          if (!isTransientProxy || attempt === 2) {
            break;
          }
          await new Promise((r) => setTimeout(r, 900 * (attempt + 1)));
          if (reqId !== requestCounterRef.current) return;
        }

        if (!response) {
          throw new Error('No response received from analysis server.');
        }

        let payload: Record<string, unknown> | null = null;
        try {
          payload = rawText ? (JSON.parse(rawText) as Record<string, unknown>) : null;
        } catch {
          payload = null;
        }

        if (!response.ok || !payload) {
          const errText =
            (payload && typeof payload.error === 'string' && payload.error) ||
            (rawText && rawText.trim().slice(0, 140)) ||
            `Server responded with ${response.status}`;
          throw new Error(errText);
        }

        const result = payload as unknown as LeafAnalysisResult;
        setAnalysis(result);

        if (!recordInHistory) {
          void generateCareForAnalysis(result, null, initiatedUserId);
          return;
        }

        // Ignore if user signed in/out/switched mid-analysis
        if ((userRef.current?.id ?? null) !== initiatedUserId) {
          return;
        }

        const newRecordId = `diag_${Date.now()}_${Math.random()
          .toString(36)
          .slice(2, 7)}`;

        const newRecord: DiagnosisRecord = {
          id: newRecordId,
          specimenLabel: label,
          thumbnailDataUrl: src.startsWith('data:') ? src : '',
          gradCamDataUrl: null,
          analysis: result,
        };

        setActiveRecordId(newRecordId);
        setHistory((prev) => [newRecord, ...prev.slice(0, 24)]);

        if (initiatedUserId) {
          void persistNewRecord(newRecord, initiatedUserId);
        }
        void generateCareForAnalysis(result, newRecordId, initiatedUserId);
      } catch (err: unknown) {
        if (reqId !== requestCounterRef.current) return;
        const msg =
          err instanceof Error ? err.message : 'Unable to complete leaf diagnosis.';
        setError(msg);
        setAnalysis(null);
      } finally {
        if (reqId === requestCounterRef.current) {
          setIsAnalyzing(false);
        }
      }
    },
    [persistNewRecord, generateCareForAnalysis]
  );

  // Run an initial non-persisted preview analysis once auth state finishes resolving if nothing is loaded yet
  useEffect(() => {
    if (!authReady || bootAnalysisStartedRef.current) return;
    bootAnalysisStartedRef.current = true;
    if (!analysis && history.length === 0) {
      void runDiagnosisForImage(
        SAMPLE_SPECIMENS[0].imageUrl,
        SAMPLE_SPECIMENS[0].label,
        { recordInHistory: false }
      );
    }
  }, [authReady, analysis, history.length, runDiagnosisForImage]);

  const handleSelectImage = useCallback(
    (imageSrc: string, label: string, autoAnalyze = true) => {
      setActiveImageSrc(imageSrc);
      setActiveSpecimenLabel(label);
      setAnalysis(null);
      setActiveRecordId(null);
      if (autoAnalyze) {
        void runDiagnosisForImage(imageSrc, label, { recordInHistory: true });
      }
    },
    [runDiagnosisForImage]
  );

  const handleRunCurrentAnalysis = useCallback(() => {
    if (activeImageSrc) {
      void runDiagnosisForImage(activeImageSrc, activeLabelRef.current, {
        recordInHistory: true,
      });
    }
  }, [activeImageSrc, runDiagnosisForImage]);

  const handleSnapshotsReady = useCallback(
    (thumbUrl: string | null, gradCamUrl: string | null) => {
      if (!activeRecordId) return;
      const safeId = sanitizeRecordId(activeRecordId);

      setHistory((prev) =>
        prev.map((rec) =>
          rec.id === activeRecordId
            ? {
                ...rec,
                thumbnailDataUrl: thumbUrl || rec.thumbnailDataUrl,
                gradCamDataUrl: gradCamUrl || rec.gradCamDataUrl,
              }
            : rec
        )
      );

      const activeUser = userRef.current;
      if (activeUser && (thumbUrl || gradCamUrl)) {
        void (async () => {
          try {
            const pending = pendingCreatePromisesRef.current.get(safeId);
            if (pending) {
              await pending;
            }
            if (userRef.current?.id !== activeUser.id) return;
            await updateDiagnosisSnapshotsOnServer(safeId, thumbUrl, gradCamUrl);
          } catch (err) {
            if (!(err instanceof UnauthorizedError)) {
              console.error('Failed to update snapshots in SQLite:', err);
            }
          }
        })();
      }
    },
    [activeRecordId]
  );

  const handleInspectRecord = useCallback((record: DiagnosisRecord) => {
    setActiveRecordId(record.id);
    setActiveImageSrc(record.thumbnailDataUrl);
    setActiveSpecimenLabel(record.specimenLabel);
    setAnalysis(record.analysis);
    setError(null);
    setActiveTab('analyze');
  }, []);

  const handleIncludeInReport = useCallback((record: DiagnosisRecord) => {
    setActiveRecordId(record.id);
    setActiveImageSrc(record.thumbnailDataUrl);
    setActiveSpecimenLabel(record.specimenLabel);
    setAnalysis(record.analysis);
    setActiveTab('report');
  }, []);

  const handleDeleteRecord = useCallback(
    (id: string) => {
      setHistory((prev) => prev.filter((r) => r.id !== id));
      if (activeRecordId === id) {
        setActiveRecordId(null);
      }
      const activeUser = userRef.current;
      if (activeUser) {
        void deleteDiagnosisFromServer(id).catch((err) => {
          if (!(err instanceof UnauthorizedError)) {
            console.error('Failed to delete diagnosis from SQLite:', err);
          }
        });
      }
    },
    [activeRecordId]
  );

  const handleClearAll = useCallback(() => {
    setHistory([]);
    setActiveRecordId(null);
    const activeUser = userRef.current;
    if (activeUser) {
      void clearDiagnosesFromServer().catch((err) => {
        if (!(err instanceof UnauthorizedError)) {
          console.error('Failed to clear diagnoses from SQLite:', err);
        }
      });
    } else {
      clearGuestStorage();
    }
  }, []);

  const selectedReportRecord =
    history.find((r) => r.id === activeRecordId) ?? history[0] ?? null;

  const navItems: Array<{ id: ActiveTab; label: string }> = [
    { id: 'analyze', label: 'Analyze' },
    { id: 'history', label: 'Previous Diagnoses' },
    { id: 'report', label: 'Report' },
  ];

  return (
    <div className="min-h-screen flex flex-col bg-[#F8FAFC] text-slate-900">
      {/* Strict 3-Zone Top Navigation Bar */}
      <header className="no-print sticky top-0 z-30 bg-white border-b border-slate-200">
        <div className="max-w-[1440px] mx-auto px-6 h-16 flex items-center justify-between gap-6">
          <button
            type="button"
            onClick={() => setActiveTab('analyze')}
            className="text-lg font-bold tracking-tight text-slate-950 whitespace-nowrap shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal-600 rounded"
          >
            PhytoScan
          </button>

          <nav
            aria-label="Primary sections"
            className="flex items-center gap-6 overflow-x-auto"
          >
            {navItems.map((item) => {
              const isActive = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setActiveTab(item.id)}
                  className={`py-1 text-sm font-medium transition-colors whitespace-nowrap shrink-0 border-b-2 ${
                    isActive
                      ? 'text-teal-800 border-teal-700'
                      : 'text-slate-600 border-transparent hover:text-slate-950 hover:border-slate-300'
                  }`}
                >
                  {item.label}
                </button>
              );
            })}
          </nav>

          <div className="flex items-center gap-2.5 shrink-0">
            {user ? (
              <div className="flex items-center gap-2 pr-1">
                <span
                  title={user.email}
                  className="hidden md:inline text-xs text-slate-600 truncate max-w-[140px]"
                >
                  {user.displayName || user.email}
                </span>
                <button
                  type="button"
                  onClick={handleSignOut}
                  title="Sign out"
                  className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-md hover:bg-slate-50 transition-colors whitespace-nowrap"
                >
                  <LogOut className="w-3.5 h-3.5" />
                  <span>Sign out</span>
                </button>
              </div>
            ) : (
              <button
                type="button"
                onClick={handleOpenSignIn}
                disabled={!authReady}
                className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-md hover:bg-slate-50 disabled:opacity-50 transition-colors whitespace-nowrap"
              >
                <LogIn className="w-3.5 h-3.5" />
                <span>Sign in</span>
              </button>
            )}

            <button
              type="button"
              onClick={() => setActiveTab('report')}
              className="hidden sm:inline-flex px-4 py-2 text-xs font-medium text-white bg-teal-700 rounded-md hover:bg-teal-800 transition-colors whitespace-nowrap shrink-0"
            >
              Generate Report
            </button>
          </div>
        </div>
      </header>

      {authError && (
        <div className="no-print bg-rose-50 border-b border-rose-200 px-6 py-2 text-xs text-rose-800 flex items-center justify-center gap-3">
          <span className="text-center">{authError}</span>
          <button
            type="button"
            onClick={() => setAuthError(null)}
            className="shrink-0 font-medium underline hover:text-rose-950"
          >
            Dismiss
          </button>
        </div>
      )}

      <AuthModal
        isOpen={authModalOpen}
        onClose={() => setAuthModalOpen(false)}
        onAuthenticated={handleAuthenticated}
      />

      <main className="flex-1 pb-10">
        {activeTab === 'analyze' && (
          <AnalyzeView
            activeImageSrc={activeImageSrc}
            activeSpecimenLabel={activeSpecimenLabel}
            analysis={analysis}
            isAnalyzing={isAnalyzing}
            error={error}
            isGeneratingCare={isGeneratingCare}
            careError={careError}
            onSelectImage={handleSelectImage}
            onRunAnalysis={handleRunCurrentAnalysis}
            onGeneratePlantCare={() => {
              if (analysis) {
                void generateCareForAnalysis(
                  analysis,
                  activeRecordId,
                  userRef.current?.id ?? null
                );
              }
            }}
            onSnapshotsReady={handleSnapshotsReady}
            onOpenReport={() => setActiveTab('report')}
          />
        )}

        {activeTab === 'history' && (
          <HistoryView
            records={history}
            activeRecordId={activeRecordId}
            isCloudSynced={accountSynced}
            isAuthenticated={Boolean(user)}
            userEmail={user?.email ?? null}
            onSignIn={handleOpenSignIn}
            onInspectRecord={handleInspectRecord}
            onIncludeInReport={handleIncludeInReport}
            onDeleteRecord={handleDeleteRecord}
            onClearAll={handleClearAll}
            onGoToAnalyze={() => setActiveTab('analyze')}
          />
        )}

        {activeTab === 'report' && (
          <ReportView
            records={history}
            selectedRecord={selectedReportRecord}
            onSelectRecordId={(id) => setActiveRecordId(id)}
            onGoToAnalyze={() => setActiveTab('analyze')}
          />
        )}
      </main>
    </div>
  );
}
