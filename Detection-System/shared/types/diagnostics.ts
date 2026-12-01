export interface TopPrediction {
  classId: string;
  probability: number;
}

export type ConfidenceTier = 'high' | 'moderate' | 'low';

export interface PlantCareGuidance {
  source: 'local-ollama' | 'abstention-gate' | 'local-pathology-kb';
  modelName?: string;
  generatedAt: string;
  confidenceStatus: 'sufficient' | 'uncertain';
  summary: string;
  symptomsToConfirm: string[];
  nonChemicalManagement: string[];
  preventiveCare: string[];
  chemicalSafetyNote: string;
  expertReferral: string;
  disclaimer: string;
  warning?: string;
}

export interface LeafAnalysisResult {
  predictedClass: string;
  readablePrediction: string;
  crop: string;
  conditionName: string;
  pathogen: string;
  isHealthy: boolean;
  confidence: number;
  topMargin?: number;
  viewAgreement?: number;
  normalizedEntropy?: number;
  confidenceTier?: ConfidenceTier;
  abstainRecommended?: boolean;
  trainedClassCount?: number;
  catalogClassCount?: number;
  topPredictions: TopPrediction[];
  gradCamGrid: number[];
  gradCamGridSize: number;
  visualObservations: string[];
  leafCoverageEstimate: number;
  inferenceMs?: number;
  analyzedAt: string;
  imageWidth: number;
  imageHeight: number;
  plantCare?: PlantCareGuidance | null;
}

export interface DiagnosisRecord {
  id: string;
  specimenLabel: string;
  thumbnailDataUrl: string;
  gradCamDataUrl: string | null;
  analysis: LeafAnalysisResult;
}

export interface SampleSpecimen {
  id: string;
  label: string;
  crop: string;
  expectedClass: string;
  imageUrl: string;
  specimenCode: string;
}
