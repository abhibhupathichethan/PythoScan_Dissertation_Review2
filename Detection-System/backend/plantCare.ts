import { getLocalPathologyCare } from '../shared/plantCareCatalog.ts';
import { PLANT_VILLAGE_CLASS_MAP } from '../shared/plantVillage.ts';
import type {
  LeafAnalysisResult,
  PlantCareGuidance,
} from '../shared/types/diagnostics.ts';

const STANDARD_DISCLAIMER =
  'Preliminary decision-support guidance generated locally from the ResNet50 classification and botanical pathology catalog. Grad-CAM activation percentage is a model-attention heuristic, not a clinically validated severity measurement.';

export function getPlantCareMode(): {
  mode: 'local-ollama' | 'local-pathology-kb';
  ollamaModel: string | null;
} {
  const ollamaModel = (process.env.OLLAMA_MODEL || '').trim() || null;
  return {
    mode: ollamaModel ? 'local-ollama' : 'local-pathology-kb',
    ollamaModel,
  };
}

function buildCandidateSummary(analysis: LeafAnalysisResult): string {
  const top3 = (analysis.topPredictions || []).slice(0, 3);
  return top3
    .map((p, idx) => {
      const info = PLANT_VILLAGE_CLASS_MAP[p.classId];
      const label = info ? `${info.crop} — ${info.condition}` : p.classId;
      return `${idx + 1}. ${label} (${(p.probability * 100).toFixed(2)}%)`;
    })
    .join('; ');
}

function buildAbstentionGuidance(analysis: LeafAnalysisResult): PlantCareGuidance {
  const marginPct = ((analysis.topMargin ?? 0) * 100).toFixed(2);
  const confPct = (analysis.confidence * 100).toFixed(2);
  const candidates = buildCandidateSummary(analysis);

  return {
    source: 'abstention-gate',
    generatedAt: new Date().toISOString(),
    confidenceStatus: 'uncertain',
    summary: `ResNet50 confidence is low (${confPct}% top-1 score, ${marginPct} pp margin over runner-up). To prevent unsafe or misleading treatment recommendations, disease-specific management steps are withheld.`,
    symptomsToConfirm: [
      `Top competing ResNet50 candidates: ${candidates || analysis.readablePrediction}.`,
      'Inspect both upper and lower leaf surfaces in daylight for distinct lesion margins, powdery coating, or rust pustules.',
      'Check neighboring leaves and stems to determine whether symptoms are localized or systemic.',
    ],
    nonChemicalManagement: [
      'Capture a sharper, close-up photograph of a single symptomatic leaf against a plain neutral background in even, diffuse daylight and re-run ResNet50 analysis.',
      'Avoid pruning or applying sprays solely from an uncertain preliminary score until symptoms are visually confirmed.',
    ],
    preventiveCare: [
      'Isolate visibly declining plants where practical and sanitize pruning shears between plants.',
      'Water at the soil line rather than overhead foliage while awaiting confirmation.',
    ],
    chemicalSafetyNote:
      'Do not apply fungicides, bactericides, or pesticides based on a low-confidence screening result. Verify pathogen identity and local registered product labels first.',
    expertReferral:
      'Share the original leaf photograph and field context (crop variety, weather, irrigation) with a local agricultural extension officer or plant pathologist for definitive diagnosis.',
    disclaimer: STANDARD_DISCLAIMER,
    warning:
      'Uncertainty abstention active: low confidence or narrow class margin triggered safe referral mode.',
  };
}

function buildLocalCatalogGuidance(
  analysis: LeafAnalysisResult,
  warning?: string
): PlantCareGuidance {
  const care = getLocalPathologyCare(analysis.predictedClass, analysis.confidence);
  return {
    source: 'local-pathology-kb',
    modelName: 'ResNet50 + Local Pathology KB',
    generatedAt: new Date().toISOString(),
    confidenceStatus: 'sufficient',
    summary: care.summaryFocus,
    symptomsToConfirm: care.symptomsToConfirm,
    nonChemicalManagement: care.nonChemicalManagement,
    preventiveCare: care.preventiveCare,
    chemicalSafetyNote: care.chemicalSafetyNote,
    expertReferral: care.expertReferral,
    disclaimer: STANDARD_DISCLAIMER,
    ...(warning ? { warning } : {}),
  };
}

async function tryLocalOllamaGuidance(
  analysis: LeafAnalysisResult,
  topMargin: number,
  ollamaModel: string
): Promise<PlantCareGuidance | null> {
  const baseUrl = (process.env.OLLAMA_URL || 'http://127.0.0.1:11434').replace(/\/+$/, '');
  const candidateList = buildCandidateSummary(analysis);
  const baseline = getLocalPathologyCare(analysis.predictedClass, analysis.confidence);

  const prompt = `You are a local agricultural pathology assistant. Return ONLY valid JSON with keys:
"summary" (string), "symptomsToConfirm" (array of 2-3 strings), "nonChemicalManagement" (array of 2-3 strings), "preventiveCare" (array of 2-3 strings), "chemicalSafetyNote" (string), "expertReferral" (string).

Diagnostic context from local ResNet50 ML model:
- Crop: ${analysis.crop}
- Predicted Condition: ${analysis.conditionName} (${analysis.predictedClass})
- Pathogen: ${analysis.pathogen}
- Confidence: ${(analysis.confidence * 100).toFixed(2)}% (margin ${(topMargin * 100).toFixed(2)} pp)
- Top Candidates: ${candidateList}
- Reference Notes: ${baseline.summaryFocus}

Rules:
- Do NOT interpret Grad-CAM coverage as clinical severity.
- Do NOT name commercial pesticide/fungicide brands or dosages; advise checking local crop-specific labels.
- Keep guidance concise, accurate, and grounded in the diagnosis above.`;

  const res = await fetch(`${baseUrl}/api/generate`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      model: ollamaModel,
      prompt,
      format: 'json',
      stream: false,
      options: { temperature: 0.2 },
    }),
    signal: AbortSignal.timeout(25_000),
  });

  if (!res.ok) {
    throw new Error(`Ollama responded with ${res.status}`);
  }

  const data = (await res.json()) as { response?: string };
  const parsed = JSON.parse(data.response || '{}') as Record<string, unknown>;
  const cleanArr = (val: unknown, fallback: string[]) => {
    if (!Array.isArray(val)) return fallback;
    const out = val
      .map((item) => (typeof item === 'string' ? item.trim() : ''))
      .filter(Boolean)
      .slice(0, 5);
    return out.length > 0 ? out : fallback;
  };

  return {
    source: 'local-ollama',
    modelName: ollamaModel,
    generatedAt: new Date().toISOString(),
    confidenceStatus: 'sufficient',
    summary:
      typeof parsed.summary === 'string' && parsed.summary.trim()
        ? parsed.summary.trim()
        : baseline.summaryFocus,
    symptomsToConfirm: cleanArr(parsed.symptomsToConfirm, baseline.symptomsToConfirm),
    nonChemicalManagement: cleanArr(
      parsed.nonChemicalManagement,
      baseline.nonChemicalManagement
    ),
    preventiveCare: cleanArr(parsed.preventiveCare, baseline.preventiveCare),
    chemicalSafetyNote:
      typeof parsed.chemicalSafetyNote === 'string' && parsed.chemicalSafetyNote.trim()
        ? parsed.chemicalSafetyNote.trim()
        : baseline.chemicalSafetyNote,
    expertReferral:
      typeof parsed.expertReferral === 'string' && parsed.expertReferral.trim()
        ? parsed.expertReferral.trim()
        : baseline.expertReferral,
    disclaimer: STANDARD_DISCLAIMER,
  };
}

export async function generatePlantCareGuidance(
  analysis: LeafAnalysisResult
): Promise<PlantCareGuidance> {
  const confidence = Number(analysis.confidence ?? 0);
  const sorted = [...(analysis.topPredictions || [])].sort(
    (a, b) => b.probability - a.probability
  );
  const topMargin =
    typeof analysis.topMargin === 'number'
      ? analysis.topMargin
      : sorted.length >= 2
      ? Math.max(0, sorted[0].probability - sorted[1].probability)
      : confidence;

  const isLowConfidence =
    Boolean(analysis.abstainRecommended) ||
    confidence < 0.35 ||
    topMargin < 0.1;

  if (isLowConfidence) {
    return buildAbstentionGuidance({
      ...analysis,
      topMargin,
    });
  }

  const { ollamaModel } = getPlantCareMode();
  if (ollamaModel) {
    try {
      const llmGuidance = await tryLocalOllamaGuidance(
        analysis,
        topMargin,
        ollamaModel
      );
      if (llmGuidance) return llmGuidance;
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : 'Local Ollama unavailable';
      console.warn('[plant-care] Local Ollama fallback:', msg);
      return buildLocalCatalogGuidance(
        analysis,
        `Local Ollama model (${ollamaModel}) unreachable; using built-in offline pathology knowledge base.`
      );
    }
  }

  return buildLocalCatalogGuidance(analysis);
}
