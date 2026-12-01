import { PLANT_VILLAGE_CLASS_MAP } from './plantVillage.ts';

export interface CareTemplate {
  summaryFocus: string;
  symptomsToConfirm: string[];
  nonChemicalManagement: string[];
  preventiveCare: string[];
  chemicalSafetyNote: string;
  expertReferral: string;
}

const SPECIFIC_CLASS_CARE: Record<string, Partial<CareTemplate>> = {
  Apple___Apple_scab: {
    nonChemicalManagement: [
      'Rake and destroy fallen apple leaves in autumn to eliminate overwintering Venturia inaequalis inoculum.',
      'Prune crowded interior branches during dormancy to improve sunlight penetration and speed leaf drying.',
    ],
    preventiveCare: [
      'Select scab-resistant apple cultivars when planting new trees and avoid overhead sprinkler irrigation.',
      'Monitor early spring leaf unfurling during cool, wet weather when primary ascospore infection occurs.',
    ],
  },
  Apple___Black_rot: {
    nonChemicalManagement: [
      'Prune out dead wood, twig cankers, and mummified fruit from the canopy and burn or bury removed tissue away from the orchard.',
      'Remove frog-eye spotted leaves where practical on young trees to limit secondary spore buildup.',
    ],
    preventiveCare: [
      'Keep trees vigorous with balanced fertilization and avoid mechanical bark injuries that invite Botryosphaeria infection.',
    ],
  },
  Apple___Cedar_apple_rust: {
    nonChemicalManagement: [
      'Inspect nearby eastern red cedar or juniper trees within 300 m for brown galls and prune them before spring spore release.',
      'Remove heavily rusted apple leaves on small backyard trees if caught early before defoliation.',
    ],
    preventiveCare: [
      'Plant rust-resistant apple varieties and maintain buffer separation from ornamental junipers.',
    ],
  },
  'Cherry_(including_sour)___Powdery_mildew': {
    nonChemicalManagement: [
      'Prune out heavily infected terminal shoots and suckers to lower spore density and open the canopy.',
      'Avoid excessive nitrogen fertilization that promotes tender, mildew-susceptible flush growth.',
    ],
    preventiveCare: [
      'Irrigate at the root zone in morning hours and remove fallen leaf debris beneath trees.',
    ],
  },
  'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot': {
    nonChemicalManagement: [
      'Incorporate or remove heavily infected corn stover after harvest where conservation tillage permits.',
      'Rotate out of continuous corn for 1–2 seasons to break residue-borne Cercospora survival.',
    ],
    preventiveCare: [
      'Choose hybrids rated with strong Gray Leaf Spot resistance and avoid excessive plant density in humid valleys.',
    ],
  },
  'Corn_(maize)___Common_rust_': {
    nonChemicalManagement: [
      'Scout upper and lower leaves early in the season; note that Common Rust pustules rupture through both leaf surfaces.',
      'Avoid unnecessary field traffic through wet foliage to limit mechanical spread of urediniospores.',
    ],
    preventiveCare: [
      'Plant rust-resistant sweet corn or field corn hybrids and sow early to escape peak mid-season spore loads.',
    ],
  },
  'Corn_(maize)___Northern_Leaf_Blight': {
    nonChemicalManagement: [
      'Manage infected crop residue after harvest by shredding and burying debris or rotating with non-host crops (soybean, legumes).',
      'Control volunteer corn plants that harbor Exserohilum turcicum between seasons.',
    ],
    preventiveCare: [
      'Use hybrids carrying Ht resistance genes suited to your region and scout prior to tasseling.',
    ],
  },
  Grape___Black_rot: {
    nonChemicalManagement: [
      'Remove and destroy shriveled black mummy berries on vines and vineyard floors before bud break.',
      'Practice shoot positioning and leaf pulling around clusters to boost air circulation and sunlight.',
    ],
    preventiveCare: [
      'Maintain clean trellises free of wild Vitis vines nearby and keep weed height low under the canopy.',
    ],
  },
  'Grape___Esca_(Black_Measles)': {
    nonChemicalManagement: [
      'Mark symptomatic vines and prune out dead cordons cleanly during dry weather; never leave large pruning wounds exposed in rain.',
      'Sanitize pruning loppers between vines and remove severely declined trunks showing internal white wood rot.',
    ],
    preventiveCare: [
      'Avoid stress from drought or over-cropping and make smaller, cleaner pruning cuts late in dormancy.',
    ],
  },
  'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)': {
    nonChemicalManagement: [
      'Remove lower blighted leaves near the fruiting zone and clear fallen vineyard leaf litter after harvest.',
      'Open canopy density via summer shoot thinning to shorten leaf wetness duration.',
    ],
  },
  'Orange___Haunglongbing_(Citrus_greening)': {
    summaryFocus:
      'Huanglongbing (Citrus Greening) is a regulated bacterial vascular disease transmitted by the Asian citrus psyllid. Visual leaf mottling alone is not definitive—laboratory PCR confirmation is essential.',
    nonChemicalManagement: [
      'Do NOT move cuttings, budwood, or nursery stock from suspected trees; inspect new flush for Asian citrus psyllids.',
      'If PCR-confirmed by agricultural authorities, prompt removal of infected trees protects neighboring orchards.',
    ],
    preventiveCare: [
      'Source only certified disease-free nursery trees and monitor sticky traps for psyllid vectors regularly.',
    ],
    chemicalSafetyNote:
      'No curative chemical spray exists for HLB-infected trees. Follow regional quarantine guidelines and certified vector-management protocols.',
    expertReferral:
      'Report suspected Citrus Greening immediately to your state/regional agricultural department or extension plant diagnostic clinic for official PCR testing.',
  },
  Peach___Bacterial_spot: {
    nonChemicalManagement: [
      'Prune to maintain an open vase canopy for rapid drying and remove weak, cankered twigs during dry weather.',
      'Avoid working trees when foliage is wet and manage windbreaks on sandy sites to prevent wind-blown abrasion.',
    ],
    preventiveCare: [
      'Select bacterial-spot-tolerant peach cultivars and balance nitrogen so shoots do not grow overly succulent.',
    ],
  },
  'Pepper,_bell___Bacterial_spot': {
    nonChemicalManagement: [
      'Remove and bag severely spotted lower leaves and cull symptomatic transplants before field setting; do not compost.',
      'Switch from overhead watering to drip irrigation and sanitize stakes/tools with 70% alcohol or dilute bleach.',
    ],
    preventiveCare: [
      'Use certified pathogen-free or hot-water-treated seed and rotate away from pepper/tomato for 2–3 years.',
    ],
  },
  Potato___Early_blight: {
    nonChemicalManagement: [
      'Remove senescent, target-spotted lower leaves carefully and dispose of infected haulms away from potato piles after harvest.',
      'Maintain even soil moisture and adequate potassium/nitrogen fertility, as stressed plants succumb faster to Alternaria.',
    ],
    preventiveCare: [
      'Rotate out of solanaceous crops (potato, tomato, eggplant) for 3 years and use certified seed tubers.',
    ],
  },
  Potato___Late_blight: {
    summaryFocus:
      'Late Blight (Phytophthora infestans) spreads explosively in cool, wet weather and can destroy foliage and tubers within days if unmanaged.',
    nonChemicalManagement: [
      'Immediately pull and seal heavily blighted plants in plastic bags before transporting out of the field to stop spore dispersal.',
      'Destroy all cull piles and volunteer potatoes; hill soil well over tubers to prevent sporangia washing down.',
    ],
    preventiveCare: [
      'Plant certified blight-free seed tubers, allow wide row spacing, and avoid evening overhead irrigation.',
    ],
  },
  Squash___Powdery_mildew: {
    nonChemicalManagement: [
      'Prune out older shaded, heavily coated leaves near the crown to improve canopy ventilation.',
      'Ensure consistent soil moisture so cucurbit vines do not experience drought stress.',
    ],
    preventiveCare: [
      'Grow powdery-mildew-resistant squash cultivars and space hills generously for full sun exposure.',
    ],
  },
  Strawberry___Leaf_scorch: {
    nonChemicalManagement: [
      'Renovate beds after harvest by mowing old foliage (if appropriate for your climate) and removing dead scorched leaves.',
      'Replace overhead sprinklers with drip lines to prevent splash dispersal of Diplocarpon spores.',
    ],
    preventiveCare: [
      'Plant certified disease-free crowns on raised beds with clean straw mulch to reduce soil splash.',
    ],
  },
  Tomato___Bacterial_spot: {
    nonChemicalManagement: [
      'Remove affected lower leaflets during dry conditions, wash hands/tools afterward, and avoid staking or tying wet plants.',
      'Eliminate solanaceous weeds (e.g., nightshade) and shift strictly to base/drip watering.',
    ],
    preventiveCare: [
      'Start with certified clean seed/transplants and practice a 3-year non-solanaceous crop rotation.',
    ],
  },
  Tomato___Early_blight: {
    nonChemicalManagement: [
      'Prune off bottom 20–30 cm of spotted leaves and mulch soil with clean straw or plastic to block soil-splash spores.',
      'Stake or cage tomatoes to keep foliage off wet ground and boost airflow.',
    ],
    preventiveCare: [
      'Water strictly at the base in early morning and rotate tomatoes out of the bed for 2–3 years.',
    ],
  },
  Tomato___Late_blight: {
    summaryFocus:
      'Tomato Late Blight (Phytophthora infestans) is highly contagious under cool, humid conditions and requires rapid sanitation to protect nearby tomatoes and potatoes.',
    nonChemicalManagement: [
      'Remove and bag symptomatic leaflets/stems immediately on discovery; do not leave pulled plants in open compost.',
      'Maximize spacing and stake plants upright; discontinue overhead watering immediately.',
    ],
    preventiveCare: [
      'Use resistant varieties where available and destroy all volunteer tomato/potato plants nearby.',
    ],
  },
  Tomato___Leaf_Mold: {
    nonChemicalManagement: [
      'Increase greenhouse/high-tunnel ventilation aggressively to keep relative humidity below 85%.',
      'Remove lower leaves showing olive-green velvety mold underneath and place them directly into sealed disposal bags.',
    ],
    preventiveCare: [
      'Avoid crowding plants, water early in the day at soil level, and sanitize greenhouse structures between crops.',
    ],
  },
  Tomato___Septoria_leaf_spot: {
    nonChemicalManagement: [
      'Strip spotted lower leaves promptly during dry weather and apply clean organic mulch to block rain splash.',
      'Disinfect tomato cages and stakes before reuse, as Septoria overwinters on plant debris.',
    ],
    preventiveCare: [
      'Practice 3-year crop rotation and control horsenettle or black nightshade weeds.',
    ],
  },
  'Tomato___Spider_mites Two-spotted_spider_mite': {
    nonChemicalManagement: [
      'Inspect leaf undersides with a 10× hand lens for tiny moving mites and fine webbing.',
      'Use a strong, targeted stream of water on leaf undersides to dislodge mites, and remove heavily bronzed leaves.',
    ],
    preventiveCare: [
      'Avoid dusty, drought-stressed conditions and preserve natural predatory mites by avoiding broad-spectrum insecticides.',
    ],
    chemicalSafetyNote:
      'Broad-spectrum insecticides often flare spider mite outbreaks by killing beneficial predators. Consult extension guidance on selective miticides or insecticidal soaps.',
  },
  Tomato___Target_Spot: {
    nonChemicalManagement: [
      'Prune lower infected leaves to improve airflow and remove fallen debris from the root zone.',
      'Irrigate at soil level early in the morning so foliage dries rapidly.',
    ],
  },
  Tomato___Tomato_Yellow_Leaf_Curl_Virus: {
    summaryFocus:
      'Tomato Yellow Leaf Curl Virus (TYLCV) is a begomovirus transmitted by silverleaf whiteflies; infected plants cannot be cured.',
    nonChemicalManagement: [
      'Rogue (pull and bag) severely stunted, curled plants early so they do not serve as a reservoir for whiteflies.',
      'Inspect undersides of young leaves for whiteflies and deploy yellow sticky cards for monitoring.',
    ],
    preventiveCare: [
      'Use TYLCV-resistant tomato hybrids, fine insect-exclusion netting on seedling nurseries, and reflective mulches.',
    ],
    chemicalSafetyNote:
      'No chemical cures viral infections. Any vector control must follow local label rules and resistance-management rotations.',
  },
  Tomato___Tomato_mosaic_virus: {
    summaryFocus:
      'Tomato Mosaic Virus (ToMV) is an extremely stable tobamovirus spread mechanically by hands, tools, clothing, and contaminated seed.',
    nonChemicalManagement: [
      'Remove symptomatic plants gently without brushing healthy plants; wash hands thoroughly with soap/skim milk solution and disinfect tools (10% household bleach or trisodium phosphate).',
      'Do not use tobacco products before handling tomatoes, as related tobamoviruses can cross-contaminate.',
    ],
    preventiveCare: [
      'Use ToMV-resistant cultivars (Tm-2² resistance) and certified virus-tested seed.',
    ],
    chemicalSafetyNote:
      'Fungicides and bactericides have zero effect on viral diseases; strict sanitation is the primary control.',
  },
};

function inferPathogenCategory(pathogen: string, isHealthy: boolean): string {
  if (isHealthy) return 'healthy';
  const lower = pathogen.toLowerCase();
  if (lower.includes('bacterium')) return 'bacterium';
  if (lower.includes('oomycete')) return 'oomycete';
  if (lower.includes('virus') || lower.includes('begomovirus') || lower.includes('tobamovirus')) return 'virus';
  if (lower.includes('mite') || lower.includes('arachnid') || lower.includes('pest')) return 'pest';
  return 'fungus';
}

export function getLocalPathologyCare(
  classId: string,
  confidence: number
): CareTemplate {
  const info = PLANT_VILLAGE_CLASS_MAP[classId];
  const crop = info?.crop || 'Crop';
  const condition = info?.condition || classId;
  const pathogen = info?.pathogen || 'Unknown agent';
  const isHealthy = Boolean(info?.isHealthy);
  const signature = info?.visualSignature || 'Characteristic foliar symptoms.';
  const category = inferPathogenCategory(pathogen, isHealthy);
  const specific = SPECIFIC_CLASS_CARE[classId] || {};

  if (isHealthy) {
    return {
      summaryFocus: `${crop} foliage is classified as healthy (${(confidence * 100).toFixed(2)}% confidence). Maintain standard preventive hygiene and note that a healthy leaf label does not exclude early latent infection or abiotic nutrient stress.`,
      symptomsToConfirm: [
        `Expected healthy appearance: ${signature}.`,
        'Check undersides of leaves, petioles, and emerging shoots for subtle chlorosis or insect activity.',
      ],
      nonChemicalManagement: [
        'Maintain consistent morning root-zone irrigation and proper plant spacing for airflow.',
        'Remove senescent or mechanically torn lower leaves during dry weather.',
      ],
      preventiveCare: [
        'Scout plants weekly so early foliar lesions are detected promptly.',
        'Sanitize pruning tools between plants and keep beds free of weed hosts.',
      ],
      chemicalSafetyNote:
        'No chemical treatment is indicated for healthy foliage. Confirm nutrient deficiencies or pests before applying any product.',
      expertReferral:
        'If wilting, stunting, or discoloration persists despite a healthy leaf classification, consult a local agronomist to examine roots, soil moisture, and fertility.',
    };
  }

  const defaultByCategory: Record<string, CareTemplate> = {
    bacterium: {
      summaryFocus: `Local pathology guidance for ${crop} — ${condition} (bacterial agent: ${pathogen}). Bacterial pathogens spread rapidly via water splash and contaminated tools.`,
      symptomsToConfirm: [
        `Expected signature: ${signature}.`,
        'Check for water-soaked lesion margins or yellow halos on young and mid-canopy leaves.',
      ],
      nonChemicalManagement: [
        'Prune affected leaves only when foliage is completely dry and disinfect shears between cuts.',
        'Eliminate overhead irrigation and avoid handling wet plants to halt bacterial splash.',
      ],
      preventiveCare: [
        'Use certified clean seed/planting stock and rotate away from susceptible host crops.',
        'Remove volunteer hosts and crop residue after harvest.',
      ],
      chemicalSafetyNote:
        'Verify locally registered bactericide/copper labels for your exact crop and growth stage; overuse can cause phytotoxicity or copper resistance.',
      expertReferral:
        'Consult a regional agricultural extension lab to confirm bacterial identity if symptoms progress rapidly.',
    },
    oomycete: {
      summaryFocus: `Local pathology guidance for ${crop} — ${condition} (oomycete agent: ${pathogen}). Oomycetes thrive under cool, humid, or wet leaf conditions.`,
      symptomsToConfirm: [
        `Expected signature: ${signature}.`,
        'Inspect leaf undersides in early morning for pale downy/white sporulation rings around dark water-soaked margins.',
      ],
      nonChemicalManagement: [
        'Immediately remove and seal heavily infected tissue in bags to avoid dispersing sporangia.',
        'Increase spacing, stake/prune for airflow, and stop overhead irrigation.',
      ],
      preventiveCare: [
        'Plant certified disease-free stock and destroy cull piles and volunteer hosts.',
      ],
      chemicalSafetyNote:
        'Standard broad-spectrum fungicides may not control oomycetes; verify crop-specific, locally approved oomycete labels with an extension advisor.',
      expertReferral:
        'Contact your local plant diagnostic clinic immediately if rapid blight spread is observed across neighboring plots.',
    },
    virus: {
      summaryFocus: `Local pathology guidance for ${crop} — ${condition} (viral agent: ${pathogen}). Viral infections are systemic and cannot be cured once established.`,
      symptomsToConfirm: [
        `Expected signature: ${signature}.`,
        'Check new upper shoots for mottling, vein clearing, stunting, or upward curling and inspect for insect vectors.',
      ],
      nonChemicalManagement: [
        'Remove and bag confirmed symptomatic plants early to limit spread to healthy neighbors.',
        'Wash hands and disinfect tools thoroughly after touching suspect plants.',
      ],
      preventiveCare: [
        'Plant virus-resistant cultivars and use clean certified transplants/seed.',
        'Manage insect vectors (whiteflies/aphids/thrips) with physical netting and monitoring traps.',
      ],
      chemicalSafetyNote:
        'Fungicides and antibiotics do not cure plant viruses. Follow local label guidance if vector management is required.',
      expertReferral:
        'Send leaf samples to an extension virology clinic for ELISA or PCR confirmation before making field-wide decisions.',
    },
    pest: {
      summaryFocus: `Local pathology guidance for ${crop} — ${condition} (${pathogen}).`,
      symptomsToConfirm: [
        `Expected signature: ${signature}.`,
        'Inspect leaf undersides with a magnifier to confirm live pests, eggs, or fine webbing.',
      ],
      nonChemicalManagement: [
        'Dislodge pests from leaf undersides with a firm water spray and prune heavily damaged foliage.',
        'Reduce plant heat/drought stress and encourage natural predators.',
      ],
      preventiveCare: [
        'Monitor early in warm, dry spells and avoid dusty foliage conditions.',
      ],
      chemicalSafetyNote:
        'Check local crop labels and avoid broad-spectrum sprays that eliminate beneficial predatory insects.',
      expertReferral:
        'Consult local IPM extension guidance if pest density exceeds crop economic thresholds.',
    },
    fungus: {
      summaryFocus: `Local pathology guidance for ${crop} — ${condition} (fungal agent: ${pathogen}).`,
      symptomsToConfirm: [
        `Expected signature: ${signature}.`,
        'Check multiple leaves at similar canopy heights and inspect undersides for pustules, pycnidia, or mycelial growth.',
      ],
      nonChemicalManagement: [
        'Prune and discard heavily affected leaves away from healthy plants (avoid open composting).',
        'Improve air circulation and switch to morning root-zone irrigation to reduce leaf wetness.',
      ],
      preventiveCare: [
        'Clear fallen leaf litter at season end, sanitize tools, and rotate with non-host crops.',
        'Choose disease-tolerant cultivars suited to local humidity conditions.',
      ],
      chemicalSafetyNote:
        'Before applying any fungicide, verify pathogen identity, crop-specific registration, FRAC rotation group, and local pre-harvest intervals.',
      expertReferral:
        'Consult a certified agronomist or agricultural extension officer if symptoms expand despite cultural sanitation.',
    },
  };

  const base = defaultByCategory[category] || defaultByCategory.fungus;
  return {
    summaryFocus: specific.summaryFocus || base.summaryFocus,
    symptomsToConfirm: specific.symptomsToConfirm || base.symptomsToConfirm,
    nonChemicalManagement: specific.nonChemicalManagement || base.nonChemicalManagement,
    preventiveCare: specific.preventiveCare || base.preventiveCare,
    chemicalSafetyNote: specific.chemicalSafetyNote || base.chemicalSafetyNote,
    expertReferral: specific.expertReferral || base.expertReferral,
  };
}
