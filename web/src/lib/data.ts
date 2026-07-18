// Real project data. Every number is measured, not decorative — the UI renders
// these directly so the visuals can never drift from the actual results.

export type Tone = "cyan" | "blue" | "green" | "amber" | "rose" | "violet";

export interface ModelSpec {
  id: string;
  name: string;
  role: string;
  stage: string;
  backbone: string;
  params: string;
  status: "deployed" | "baseline" | "training" | "retired" | "ablation";
  metricLabel: string;
  metric: number;
  curve: number[];
  tone: Tone;
  summary: string;
  // detail-page fields
  config: { label: string; value: string }[];
  bullets: string[];
  test?: { label: string; value: string }[];
}

export const MODELS: ModelSpec[] = [
  {
    id: "gate",
    name: "OOD Gate",
    role: "skin vs non-skin",
    stage: "Stage 1",
    backbone: "MobileNetV3-Large",
    params: "5.5M",
    status: "deployed",
    metricLabel: "test balanced-acc",
    metric: 0.9899,
    curve: [0.979, 0.989, 0.991],
    tone: "cyan",
    summary:
      "Rejects cats, X-rays and objects before they reach the classifier. A softmax over skin conditions cannot say 'none of the above' — this stage can.",
    config: [
      { label: "Backbone", value: "MobileNetV3-Large (ImageNet)" },
      { label: "Input", value: "224 × 224" },
      { label: "Epochs", value: "3" },
      { label: "Batch size", value: "64" },
      { label: "Optimizer", value: "AdamW · cosine LR" },
      { label: "Sampler", value: "subgroup-balanced (v2)" },
      { label: "Train / val / test", value: "76.4k / 11.7k / 11.6k" },
    ],
    bullets: [
      "v1 scored 99.56% and was still broken — its positive class was pathology only, so it rejected 85% of genuine healthy skin.",
      "v2 adds curated healthy skin and balances on (label, is_healthy): healthy-skin acceptance rose from 14.6% to 99.3%.",
      "Deliberately small — this runs on every request; capacity belongs in Stage 2.",
    ],
    test: [
      { label: "balanced-acc", value: "0.9899" },
      { label: "macro-F1", value: "0.9883" },
      { label: "healthy accept", value: "99.3%" },
    ],
  },
  {
    id: "efficientnet",
    name: "Classifier · B0",
    role: "21-class diagnosis",
    stage: "Stage 2",
    backbone: "EfficientNet-B0",
    params: "5.3M",
    status: "baseline",
    metricLabel: "test balanced-acc",
    metric: 0.7237,
    curve: [0.505, 0.618, 0.641, 0.68, 0.679, 0.703, 0.713, 0.724, 0.725, 0.729, 0.73, 0.728],
    tone: "violet",
    summary:
      "The baseline arm. Grouped splits, augmented copies excluded from test, provenance shortcut removed — an honest floor, not an inflated headline.",
    config: [
      { label: "Backbone", value: "EfficientNet-B0 (ImageNet)" },
      { label: "Input", value: "224 × 224" },
      { label: "Epochs", value: "12" },
      { label: "Batch size", value: "32" },
      { label: "Optimizer", value: "AdamW · discriminative LR" },
      { label: "Loss", value: "CE · label smoothing 0.1" },
      { label: "Sampler", value: "class-balanced" },
    ],
    bullets: [
      "Colour jitter kept mild — hue carries diagnostic signal (erythema, pigmentation); ImageNet-strength jitter would destroy it.",
      "Temperature scaling cut ECE from 0.040 to 0.023 at zero accuracy cost (T = 0.87, so the model was under-confident from label smoothing).",
      "Top-3 accuracy 92.2% — the metric the UI actually promises.",
    ],
    test: [
      { label: "balanced-acc", value: "0.7237" },
      { label: "top-3", value: "0.9218" },
      { label: "macro-F1", value: "0.7266" },
      { label: "ECE", value: "0.023" },
    ],
  },
  {
    id: "convnext",
    name: "Classifier · Scaling arm",
    role: "21-class diagnosis",
    stage: "Stage 2",
    backbone: "ConvNeXt-Small (in22k)",
    params: "28M",
    status: "ablation",
    metricLabel: "test balanced-acc",
    metric: 0.721,
    curve: [0.493, 0.55, 0.599, 0.658, 0.626, 0.625, 0.647, 0.673, 0.631, 0.674, 0.687, 0.685, 0.674, 0.733, 0.708, 0.727, 0.725, 0.739, 0.734, 0.735],
    tone: "amber",
    summary:
      "The scaling test. 5× the parameters of B0, ImageNet-22k pretrained — and it ties on balanced accuracy while calibrating worse. Evidence the ceiling is label noise, not capacity.",
    config: [
      { label: "Backbone", value: "ConvNeXt-Small · fb_in22k_ft_in1k" },
      { label: "Input", value: "224 × 224" },
      { label: "Epochs", value: "20" },
      { label: "Batch size", value: "24" },
      { label: "Device", value: "Apple M3 Pro · MPS" },
      { label: "Throughput", value: "22.9 img/s (measured)" },
      { label: "Runtime", value: "8.8 h" },
    ],
    bullets: [
      "Backbone chosen by benchmarking 6 candidates on-device — FLOPs mispredict MPS throughput by up to 3×, so it's measured, not extrapolated.",
      "Result: 0.721 balanced-acc vs B0's 0.724 — statistically tied (CIs overlap). Higher top-1 (0.782) and top-3 (0.931), so it's better on common classes but not on the rare ones.",
      "Calibrates worse (ECE 0.105 vs B0's 0.023) and temperature scaling didn't help — so B0 stays the deployed classifier.",
      "A clean ablation: same code, seed and splits, only the backbone changes. 5× the parameters bought nothing on the metric that matters.",
    ],
    test: [
      { label: "balanced-acc", value: "0.7210" },
      { label: "top-3", value: "0.9308" },
      { label: "top-1", value: "0.7815" },
      { label: "ECE", value: "0.105" },
    ],
  },
  {
    id: "clip",
    name: "Curation · CLIP",
    role: "healthy-class filter",
    stage: "Tooling",
    backbone: "CLIP ViT-B/32",
    params: "151M",
    status: "deployed",
    metricLabel: "zero-shot",
    metric: 1,
    curve: [],
    tone: "green",
    summary:
      "Off-the-shelf, zero-shot, no stake in this corpus. Filtered a contaminated 'Normal' folder down to genuine healthy skin.",
    config: [
      { label: "Model", value: "openai/clip-vit-base-patch32" },
      { label: "Mode", value: "zero-shot, frozen" },
      { label: "Target prompt", value: '"a close-up photograph of human skin"' },
      { label: "Decoys", value: "animal · plant · food · object · landscape · text" },
      { label: "Threshold", value: "p(skin) ≥ 0.75" },
      { label: "Kept", value: "411 of 2,135 candidates" },
    ],
    bullets: [
      "The vendor 'Normal' folder was ~50% non-skin: a leopard, a banana, a barbecue grill, a shoe rack, flowers, a chameleon.",
      "CLIP also rejected portrait-framed healthy photos — correctly: every disease image is a tight close-up, so portraits would have become a framing shortcut.",
      "Survivors were re-inspected by eye. An automated filter nobody looks at is just a different kind of faith.",
    ],
  },
];

export interface Metric { label: string; value: number; display: string; sub: string; tone: Tone; }

export const HEADLINE_METRICS: Metric[] = [
  { label: "OOD Gate", value: 0.9899, display: "98.99%", sub: "balanced accuracy", tone: "cyan" },
  { label: "Top-3 Accuracy", value: 0.9218, display: "92.18%", sub: "21 conditions", tone: "green" },
  { label: "Top-1 Balanced", value: 0.7237, display: "72.37%", sub: "[0.706, 0.741]", tone: "violet" },
  { label: "Calibration ECE", value: 0.977, display: "0.023", sub: "from 0.040 · T=0.87", tone: "amber" },
];

export const COUNTERS = [
  { value: 104814, label: "Images canonicalised" },
  { value: 21, label: "Diagnosable classes" },
  { value: 4, label: "Models in pipeline" },
  { value: 78, label: "Tests passing" },
];

export interface PipelineStage { id: string; n: number; title: string; detail: string; long: string; tone: Tone; }
export const PIPELINE: PipelineStage[] = [
  { id: "in", n: 0, title: "Upload", detail: "photo + symptoms", tone: "cyan", long: "The image is the visual signal; the symptom text carries duration, itch, spread and history — information no photo contains." },
  { id: "gate", n: 1, title: "OOD Gate", detail: "is this skin?", tone: "cyan", long: "MobileNetV3 decides whether the upload is human skin at all. Below p(skin) 0.5 it is rejected before the classifier ever runs." },
  { id: "clf", n: 2, title: "Classifier", detail: "21-class + abstain", tone: "violet", long: "A temperature-scaled softmax over 20 conditions + Healthy. Below 30% top-1 confidence it abstains rather than guess." },
  { id: "rag", n: 3, title: "Retrieval", detail: "BM25 + dense · RRF", tone: "green", long: "Hybrid retrieval over MedlinePlus (public-domain, clinical) and Wikipedia (gap-fill), fused with Reciprocal Rank Fusion. 235 chunks, zero coverage gaps." },
  { id: "llm", n: 4, title: "Reasoning", detail: "multimodal · grounded", tone: "amber", long: "gpt-5 reads the photo, the symptoms, the classifier distribution and the retrieved passages — and may assert nothing a source doesn't support." },
];

export interface Finding { headline: string; value: string; floor: string; body: string; verdict: "killed" | "reduced" | "confound"; probe?: { label: string; value: string }[]; }
export const FINDINGS: Finding[] = [
  {
    headline: "Augmentation leakage",
    value: "7.3×",
    floor: "Candidiasis · 275 real photos inflated to 2,000",
    body: "Every class was padded with rotations of its own images. A random split scatters copies across train and test and reports ~97% on photos it memorised. Fixed by splitting on base photo identity, with augmented copies removed from val/test entirely.",
    verdict: "killed",
    probe: [
      { label: "real images", value: "28,848 of 54,000" },
      { label: "worst inflation", value: "7.3× (Candidiasis)" },
      { label: "fix", value: "grouped split, asserted" },
    ],
  },
  {
    headline: "Provenance shortcut · metadata",
    value: "99.0%",
    floor: "skin vs non-skin from file size alone — zero pixels",
    body: "Classes came from different datasets with different resolutions. A random forest on image dimensions scored 99% on the gate and 39.6% on 27 diseases without loading a pixel. Canonicalisation drove the gate probe to 62.5% — below its own majority floor.",
    verdict: "killed",
    probe: [
      { label: "gate · raw", value: "99.0% (+36.4pp)" },
      { label: "gate · canonical", value: "62.5% (−0.1pp)" },
      { label: "disease 27 · raw", value: "39.6% (+32.7pp)" },
    ],
  },
  {
    headline: "Source confound · pixels",
    value: "93.4%",
    floor: "source dataset recoverable from pixels · floor 62.4%",
    body: "The deeper cue the metadata probe was blind to: DermNet images carry a burned-in watermark, ISIC images are dermoscopic. A CNN recovers the source at 93.4% — so Melanoma and BCC recall (0.97) is partly 'recognised the cancer dataset'. Grad-CAM can't see it either — only the adversarial source probe catches it.",
    verdict: "confound",
    probe: [
      { label: "source probe", value: "93.4%" },
      { label: "majority floor", value: "62.4%" },
      { label: "status", value: "open · documented" },
    ],
  },
];

export const PER_CLASS: { name: string; recall: number; n: number; source: string }[] = [
  { name: "Healthy", recall: 0.984, n: 62, source: "curated" },
  { name: "Melanoma", recall: 0.969, n: 480, source: "dermoscopic" },
  { name: "Basal Cell Carcinoma", recall: 0.967, n: 300, source: "dermoscopic" },
  { name: "Vitiligo", recall: 0.916, n: 119, source: "clinical" },
  { name: "Psoriasis", recall: 0.882, n: 296, source: "clinical" },
  { name: "Melanocytic Nevus", recall: 0.853, n: 360, source: "mixed" },
  { name: "Acne", recall: 0.808, n: 99, source: "clinical" },
  { name: "Benign Keratosis", recall: 0.79, n: 600, source: "dermoscopic" },
  { name: "Rosacea", recall: 0.762, n: 42, source: "clinical" },
  { name: "Warts & Viral", recall: 0.753, n: 300, source: "clinical" },
  { name: "Vascular Tumor", recall: 0.744, n: 90, source: "clinical" },
  { name: "Lichen Planus", recall: 0.707, n: 92, source: "clinical" },
  { name: "Actinic Keratosis", recall: 0.664, n: 125, source: "clinical" },
  { name: "Vasculitis", recall: 0.662, n: 77, source: "clinical" },
  { name: "Eczema", recall: 0.656, n: 489, source: "clinical" },
  { name: "Bullous Disease", recall: 0.639, n: 83, source: "clinical" },
  { name: "Drug Eruption", recall: 0.615, n: 91, source: "clinical" },
  { name: "Sun Damage", recall: 0.519, n: 52, source: "clinical" },
  { name: "Infestations & Bites", recall: 0.466, n: 88, source: "clinical" },
  { name: "Lupus", recall: 0.442, n: 52, source: "clinical" },
  { name: "Fungal Infection", recall: 0.4, n: 195, source: "clinical" },
];

export const SKIN_TONE = [
  { tone: "very light", acc: 0.72, n: 1110 },
  { tone: "light", acc: 0.724, n: 551 },
  { tone: "intermediate", acc: 0.762, n: 545 },
  { tone: "tan", acc: 0.715, n: 623 },
  { tone: "brown", acc: 0.733, n: 706 },
  { tone: "dark", acc: 0.704, n: 485 },
];

export const TOPK = [
  { k: "Top-1", acc: 0.7747 },
  { k: "Top-3", acc: 0.9218 },
  { k: "Top-5", acc: 0.956 },
];

// Dataset: the 27→20 merge and the two dropped umbrella folders.
export const MERGES = [
  { to: "Melanocytic Nevus", from: ["Moles", "Melanocytic Nevi (NV)"], why: "'moles' is the lay term — identical pathology, two scrapes" },
  { to: "Melanoma", from: ["Melanoma", "malignant"], why: "ISIC's malignant export is overwhelmingly melanoma" },
  { to: "Benign Keratosis", from: ["Seborrh. Keratoses", "Benign Keratosis-like"], why: "HAM10000's BKL is defined to include seborrhoeic keratoses" },
  { to: "Eczema", from: ["Eczema", "Atopic Dermatitis"], why: "atopic dermatitis is the commonest eczema — a subset" },
  { to: "Fungal Infection", from: ["Tinea", "Candidiasis"], why: "both superficial fungal infections" },
];
export const DROPS = [
  { folder: "SkinCancer", why: "umbrella — overlaps Melanoma and Basal Cell Carcinoma" },
  { folder: "Benign_tumors", why: "umbrella — overlaps Benign Keratosis, Nevus, Vascular Tumor" },
];

export const PIPELINE_STEPS = [
  { n: "104,814", label: "images canonicalised", detail: "384px · uniform JPEG q90 · EXIF stripped" },
  { n: "28,848", label: "real photographs", detail: "of 54,000 — the rest were augmentation" },
  { n: "27 → 20", label: "classes merged", detail: "+ Healthy = 21 · 2 umbrella folders dropped" },
  { n: "411", label: "healthy images curated", detail: "CLIP-filtered from 2 independent sources" },
];

export const URGENCY_TIERS = [
  { tier: "urgent", tone: "rose" as Tone, classes: ["Melanoma", "Basal Cell Carcinoma"] },
  { tier: "monitor", tone: "amber" as Tone, classes: ["Actinic Keratosis", "Melanocytic Nevus", "Benign Keratosis", "Vascular Tumor", "Sun Damage"] },
  { tier: "see clinician", tone: "violet" as Tone, classes: ["Lupus", "Vasculitis", "Bullous Disease", "Drug Eruption"] },
  { tier: "routine", tone: "green" as Tone, classes: ["Psoriasis", "Eczema", "Acne", "Rosacea", "Vitiligo", "Lichen Planus", "Fungal Infection", "Warts & Viral", "Infestations & Bites", "Healthy"] },
];
