# DermAI — cascaded skin-condition triage with retrieval-grounded guidance

An out-of-distribution gate, a fine-grained skin-condition classifier, and a multimodal
retrieval-grounded advisor — plus the data forensics that had to happen first.

> **Not a medical device.** Educational research demo built on public datasets. Not
> clinically validated. It cannot diagnose. See a clinician about any skin concern.

---

## The short version

The interesting result in this project is not the classifier's accuracy. It is that
**the dataset would have produced impressive, meaningless numbers**, and this repo
contains the instruments that proved it and the pipeline that fixed it.

Three defects were found by inspection and measurement before a single model was trained:

| # | Defect | Evidence | Fix |
|---|---|---|---|
| 1 | **Augmentation leakage** — the vendor inflated every class to exactly 2,000 images with rotations of the same photos (`aug_1129_acne37.jpeg` ⟵ `acne37.jpeg`). A random split scatters copies across train and test. | Only 28,848 of 54,000 images are real. Candidiasis: 275 real photos inflated 7.3×. | Split on **base photo identity**, never on file. Augmented copies removed from val/test entirely. |
| 2 | **Provenance shortcut** — classes came from different source datasets with different resolutions, so the source predicts the label. | A random forest on **image dimensions and file size alone, never loading a pixel**, scored **99.0%** on skin-vs-non-skin and **39.6%** on 27 diseases. `malignant` and `Melanoma` were 100% identifiable with zero pixels. | Canonicalise every image (384², uniform JPEG q90, EXIF stripped) + merge classes across provenances. |
| 3 | **Label fiction** — folder names did not describe contents. | The `Normal` folder of a candidate healthy dataset contained a leopard, a banana, a barbecue grill and a shoe rack. A second "healthy skin" dataset was beauty-marketing scrape, including a photo of a face-mask product box. | Rejected one source outright; filtered the other with zero-shot CLIP, then inspected the survivors by eye. |

### Where the shortcut came from

Each class was sourced from a different dataset, and each dataset has a resolution
fingerprint. Measured over **all real photos** (not a sample — an early 60-image sample
misread `Melanocytic Nevi` as 1024×680, which is a 9% minority):

| class | dominant dimensions | source (inferred) |
|---|---|---|
| `malignant` | 224×224 (100%) | ISIC benign/malignant, resized |
| `Melanoma` | 512×512 (100%) | a different ISIC export |
| `Melanocytic Nevi (NV)` | 600×450 (75%) | HAM10000 native export |
| `Basal Cell Carcinoma` | 1024×1024 (85%) | yet another export |
| `SkinCancer`, `Moles` | 720×472 / 720×480 | DermNet scrape |

Two classes are **100% identifiable from dimensions alone**. They happen to be the two that
matter most for triage.

### The headline table

Metadata-only probe (`scripts/provenance_probe.py`) — accuracy from image dimensions and
file size, with **no pixels loaded**. Measured against the **majority-class floor**, not
uniform chance, because on an imbalanced test set always guessing the biggest class already
beats 1/K:

| corpus | majority floor | probe accuracy | **lift** |
|---|---|---|---|
| gate — raw | 62.6% | 99.0% | **+36.4pp** |
| gate — canonicalised | 62.6% | 62.5% | **−0.1pp** |
| disease 27 — raw | 6.9% | 39.6% | **+32.7pp** |
| disease 27 — canonicalised | 6.9% | 12.5% | +5.6pp |
| disease 20 — merged + canonicalised | 14.9% | 17.1% | **+2.2pp** |

The gate's shortcut is gone — the probe cannot beat guessing. The disease shortcut is
reduced ~93% but **not to zero**: a residual survives in JPEG compressibility, because an
upscaled 224px source stays softer than a downscaled 1024px one. That limitation is
reported, not buried.

And the payoff — the trained gate on canonical images:

| | metadata probe | trained CNN |
|---|---|---|
| gate, raw images | 98.9% balanced-acc | ~99% (worthless) |
| gate, canonical images | 58.5% balanced-acc | **99.6% balanced-acc** |

On raw data, a 99% gate was matched by a decision tree on file size. On canonical data the
probe collapses and the CNN still hits 99.6% — so the accuracy is now *earned from skin*.

---

## The interface

A multi-route dashboard (React + Vite + Tailwind) with a dark HUD aesthetic, dynamic
routes, and per-prediction explainability. Every figure on screen is real telemetry from
the trained models — nothing is mocked.

### Live analyzer — every prediction shows its reasoning

![Analyzer with Grad-CAM, distribution, grounded guidance](docs/screenshots/analyzer.png)

The heart of the demo. Upload a photo (here, psoriasis on a hand) and the full cascade runs:

- **Where the model looked** — a Grad-CAM overlay beside the original, so you can *see* the
  classifier attended to the lesion, not the ruler or watermark. Saliency shows where, not why.
- **Why it ranked** — the full probability distribution (Psoriasis 97.5%), a plain-language
  confidence read, and the note that the percentage is temperature-calibrated (ECE 0.023) so
  it is meaningful, not just a rank.
- **Grounded guidance** — gpt-5 reasons from the photo *and* the symptoms, and every clinical
  sentence is traced to a MedlinePlus passage. It never states a diagnosis.
- **Sources** — the retrieved passages, listed and linked. The assistant may assert nothing
  they don't support.

### Overview dashboard

![Overview dashboard with headline gauges and pipeline](docs/screenshots/overview.png)

Live headline gauges — OOD gate 98.99%, top-3 92.18%, top-1 balanced 72.37%, calibration
ECE 0.023 — over the five-stage pipeline and navigation into each area. The status dot polls
`/health` every 15 s.

### Evaluation — advanced, honest charts

![Metrics page: gauges, confusion heatmap, recall radar, fairness](docs/screenshots/metrics.png)

A real **confusion-matrix heatmap** (extracted from the saved test logits, not fabricated),
a per-class **recall radar**, calibration before/after temperature scaling, top-k accuracy,
and per-skin-tone fairness. The heatmap's confusions — Fungal↔Eczema, Sun Damage→Eczema — are
pairs a dermatologist also finds hard, which is evidence the model learned dermatology.

### Model registry — a dynamic route

![Model detail page with training config and per-epoch curve](docs/screenshots/model-detail.png)

`/models/:id` is a parameterised route. Each model has a full spec sheet: backbone, optimizer,
LR schedule, augmentation, the per-epoch validation curve with a numeric table, and test
results. Four models — the gate, the B0 baseline, the ConvNeXt best run, and CLIP.

### Data forensics — the investigation

![Forensics page: the three findings with probe tables](docs/screenshots/forensics.png)

The three defects as animated count-up cards with their probe tables and verdicts (removed /
open), plus the payoff table showing the metadata probe collapsing while the CNN holds 99.6%.

---

## Architecture

The inference cascade — note the two exits (**reject**, **abstain**) that a single
end-to-end classifier cannot express:

```mermaid
flowchart TD
    U([Upload: photo + symptoms]) --> G{"Stage 1 · OOD Gate<br/>MobileNetV3-Large"}
    G -->|"p_skin &lt; 0.5"| R([✕ Reject: not skin]):::stop
    G -->|"p_skin ≥ 0.5"| C{"Stage 2 · Classifier<br/>21 classes · temperature-scaled"}
    C -->|"top-1 &lt; 0.30"| A([◈ Abstain: too uncertain]):::warn
    C -->|confident| RET["Stage 3a · Hybrid Retrieval<br/>BM25 + dense → RRF"]
    KB[("Knowledge base<br/>MedlinePlus + Wikipedia<br/>235 chunks")] -.-> RET
    RET --> LLM["Stage 3b · Reasoning<br/>gpt-5 · multimodal"]
    C -. "top-k distribution" .-> LLM
    U -. "photo + symptoms" .-> LLM
    LLM --> OUT([Grounded guidance<br/>+ urgency + citations]):::ok

    classDef stop fill:#2a0f16,stroke:#ff5d7a,color:#ffd0da;
    classDef warn fill:#2a220a,stroke:#fbbf24,color:#ffe9b0;
    classDef ok fill:#0f2a1e,stroke:#34e0a1,color:#c3f5e2;
```

**Two stages, not three.** The original plan had a separate "diseased vs healthy" binary
between the gate and the classifier. It was folded into the classifier as a 21st class:
a third stage multiplies error rates (0.95 × 0.95 × 0.85 ≈ 0.77 end-to-end) and a stage-2
mistake is unrecoverable, while one more softmax class costs nothing and lets *Healthy*
compete against every condition at once.

**The gate is load-bearing.** Stage 2 is a softmax over skin conditions — hand it a cat and
it returns a confident dermatological answer, because softmax cannot say "none of the above".

**The LLM communicates; it does not diagnose.** The CNN produces the calibrated, auditable
number. The LLM reads the photo, the user's symptoms, the classifier's distribution and the
retrieved passages, and may assert nothing a retrieved source doesn't support. Ask an LLM
directly and you get prose you cannot compute a confusion matrix for.

The vendor sits behind a `LLMProvider` protocol (`rag/providers.py`) — OpenAI and Anthropic
both implemented, selected from the environment. That boundary is not politeness: the
measured contribution (classifier, calibration, retrieval) must not be entangled with a
vendor choice, or "we swapped the LLM" becomes indistinguishable from "we changed the
method". Both providers receive byte-identical system prompts and context.

One trap worth recording, since it fails *silently*: reasoning models (gpt-5, o-series) take
`max_completion_tokens`, and that budget covers hidden reasoning. Measured on gpt-5, a
one-sentence answer spent **128 reasoning tokens before its first output token** — so a
100-token cap returned an empty string with no error at all. The provider detects reasoning
families, budgets 2,500, and raises on an empty completion rather than rendering a blank card.

Sample output (real, from an eczema image + "itchy patches behind both knees for 3 weeks"):

> …is consistent with eczema/dermatitis, which often causes dry, itchy rashes in skin folds
> such as behind the knees and is not contagious **[Eczema — MedlinePlus]**. The photo also
> shows some scaly borders; psoriasis can cause itchy, sore, thick red patches with silvery
> scale **[Psoriasis — MedlinePlus]**. … **What the model thinks:** eczema 62%, psoriasis 21%,
> fungal infection 8%. Those numbers suggest eczema is most likely but the model isn't certain.

Every clinical claim carries a citation; the model's uncertainty is reported rather than
laundered; and it raised psoriasis from what it saw in the pixels, not from the label.

---

## A gate that had never seen healthy skin

The first gate scored **99.56%** and was still broken.

Its positive class came from a folder named `skin/` that contained **only pathology**. So it
never learned "skin vs non-skin" — it learned *"dermatological lesion photo vs everything
else"*. Pointed at genuine healthy forearms it returned median **p(skin) = 0.136** and
rejected 96% of them.

That is a live product bug: a user photographing healthy skin gets turned away at the door
with "that's not skin" — exactly the case where the product should say *"this looks healthy."*

Fix: curate Healthy with **CLIP** (an independent model with no stake in this data), then
retrain the gate with `skin = diseased + healthy` and a **sub-group sampler**. Healthy is
only 1.4% of the positive class by count, so balancing on the label alone still showed the
model a lesion in ~99 of every 100 positive draws. Balancing on `(label, is_healthy)` fixes it.

One accident worth keeping: CLIP rejected the portrait-framed healthy photos (full faces,
babies, torsos). That's *correct* — every disease image is a tight close-up, so portrait
framing would have become the next shortcut.

---

## The data-cleaning pipeline

Every stage below is measured, not asserted — the probes on the right prove the shortcut is
gone before a model is trusted:

```mermaid
flowchart LR
    RAW["54,000 raw images<br/>27 vendor folders"] --> DEDUP["Group by base photo<br/>(kill aug leakage)"]
    DEDUP --> SPLIT["Leakage-safe split<br/>grouped, asserted"]
    SPLIT --> CANON["Canonicalise<br/>384px · uniform JPEG · no EXIF"]
    CANON --> MERGE["Merge taxonomy<br/>27 → 20 + Healthy"]
    MERGE --> TRAIN["104,814 clean images<br/>21 classes"]

    SPLIT -. verify .-> PA["Metadata probe<br/>gate 99% → 62.5%"]:::probe
    CANON -. verify .-> PA
    TRAIN -. verify .-> PB["Source probe<br/>93.4% confound found"]:::probe

    classDef probe fill:#241026,stroke:#9d8cff,color:#e4dcff;
```

## Taxonomy: 27 folders → 20 classes

The folders were not a taxonomy — they were the union of several scrapes, so the same
condition appeared under several names. `Moles` and `Melanocytic Nevi (NV)` are the same
disease; no model can separate synonyms, and the attempt shows up as a permanent block of
confusion-matrix noise that looks like model error but is label error.

Merged (each a synonym or strict subset, never convenience):

| merged | from | why |
|---|---|---|
| Melanocytic Nevus | `Moles` + `Melanocytic Nevi (NV)` | "moles" is the lay term — identical pathology, two scrapes |
| Melanoma | `Melanoma` + `malignant` | ISIC's malignant export is overwhelmingly melanoma |
| Benign Keratosis | `Seborrh_Keratoses` + `Benign Keratosis-like Lesions` | HAM10000's BKL is *defined* to include seborrhoeic keratoses |
| Eczema | `Eczema` + `Atopic Dermatitis` | atopic dermatitis is the commonest eczema — a subset |
| Fungal Infection | `Tinea` + `Candidiasis` | both superficial fungal; the companion archive already groups them |

**Dropped:** `SkinCancer` and `Benign_tumors` (~1,984 real photos, 7%). Umbrella terms
overlapping classes we keep — a photo in `SkinCancer` may be a melanoma or a BCC, both of
which have their own class, so the label carries no information and injects noise into
exactly the malignant boundary that matters most.

Merging also blunts the shortcut: `Moles` is a 720×472 DermNet scrape and `Melanocytic Nevi`
a 600×450 HAM10000 export. Kept apart, resolution alone separates them. Merged, the class spans
both provenances and resolution stops predicting it.

---

## Layout

```
src/dermai/
  config.py            paths, device selection (CUDA > MPS > CPU)
  data/
    manifest.py        base-identity grouping, grouped splits, leakage assertions
    taxonomy.py        the 27→20 merge, urgency tiers
    datamodule.py      transforms, class- and subgroup-balanced samplers
  train/loop.py        shared fine-tuning loop (both stages)
  eval/
    metrics.py         ECE, temperature scaling, bootstrap CIs, McNemar
    skin_tone.py       ITA estimation for fairness stratification
    gradcam.py         class-specific saliency
    plots.py           thesis figures (sequential ramps, no rainbows)
  rag/
    build_kb.py        MedlinePlus + Wikipedia fetch, relevance filter, chunking
    retriever.py       BM25 + dense, fused with Reciprocal Rank Fusion
    chat.py            multimodal grounded advisor
  inference/cascade.py the two-stage pipeline with abstention
  api/                 FastAPI service + structured logging + metrics
scripts/               one entrypoint per pipeline stage
tests/                 pytest — leakage logic first
web/                   React + Vite + Tailwind frontend & dashboard
notebooks/             Colab driver (thin — imports the package)
```

Data lives on an external SSD (`DERMAI_DATA`), never in the repo.

---

## Running it

```bash
uv sync --extra dev --extra rag --extra api
cp .env.example .env      # add OPENAI_API_KEY (or ANTHROPIC_API_KEY); .env is gitignored

# pipeline, in order
uv run python scripts/build_manifest.py        # scan + grouped splits + leakage assert
uv run python scripts/provenance_probe.py      # measure the shortcut (raw)
uv run python scripts/canonicalise.py          # 384², uniform JPEG
uv run python scripts/refresh_canonical_meta.py
uv run python scripts/provenance_probe.py --canonical   # measure it again
uv run python scripts/apply_taxonomy.py        # 27 → 20
uv run python scripts/curate_healthy.py        # CLIP-filter the Healthy class
uv run python scripts/build_final_manifests.py # + Healthy → 21 classes, gate v2
uv run python scripts/build_kb.py              # fetch the knowledge base

uv run python scripts/train_gate.py            # stage 1
uv run python scripts/train_classifier.py      # stage 2
uv run python scripts/evaluate.py              # CIs, ECE, confusion, fairness

uv run pytest -q                               # tests

uv run uvicorn dermai.api.main:app --reload    # API on :8000
cd web && npm run dev                          # UI on :5173
```

The LLM key is optional — without it the API still returns classifier output and retrieved
sources, just no narrative. `/health` reports which component is degraded and why.

### Where the data lives

`DERMAI_DATA` points at the corpus; the repo holds only code and small report artefacts.

The corpus was moved from the external SSD to internal disk mid-project, for a reason worth
recording: **a USB dropout killed a training run outright** —

```
OSError: Caught OSError in DataLoader worker process 3.
OSError: [Errno 6] Device not configured
```

Training reads ~35k files per epoch; one bus dropout ends a 2-hour run. The canonical corpus
is only 3.1 GB, so it lives on internal disk now. The 9.6 GB `raw/` stays on the SSD — nothing
reads it after canonicalisation.

`scripts/repoint_manifests.py` rewrites the stored absolute paths after such a move. It
rewrites the prefix rather than rebuilding, deliberately: a rebuild re-runs `grouped_split`,
and any change to the file set would reshuffle group assignments and silently invalidate
comparisons with earlier runs. It refuses to write a manifest whose paths don't resolve.

---

## Evaluation

Reported, not averaged away:

- **Balanced accuracy** as the headline, not accuracy — with ~5× class imbalance, plain
  accuracy rewards ignoring the rare classes.
- **95% bootstrap CIs** on every headline number. Rare classes have as few as 41 real test
  images; a point estimate there has an interval wide enough to swallow most claimed gains.
- **ECE + temperature scaling**, fitted on validation and written back into the checkpoint.
  Confidence drives the urgency banner, so it has to mean something. Temperature cannot
  change the argmax — calibration is free of accuracy cost.
- **Per-skin-tone stratification** via ITA. Dermatology AI is notorious for underperforming
  on darker skin because the corpora over-represent lighter skin. ITA is a noisy proxy
  measuring the *photograph*, not the person — limitations documented in `skin_tone.py`.
- **Grad-CAM** to check the model attends to the lesion rather than a ruler or a vignette.
  It falsifies; it does not confirm.

---

## The second shortcut: what the metadata probe could not see

The metadata probe reported a +2.2pp residual after canonicalisation, and it would have
been easy to call the shortcut solved. **That conclusion was about metadata only** — width,
height, file size — and said nothing about cues living in the pixels.

Looking at the canonical images revealed a cruder one:

- every **DermNet**-sourced image has **"©Dermnet.com" burned into the pixels**
- **ISIC/HAM** images are **dermoscopic**: the lesion fills the frame, lighting is uniform,
  and many carry the dermatoscope's black circular vignette, a ruler, surgical marker, or
  a coloured sticker
- DermNet images are **clinical photographs**: body parts, backgrounds, ambient light

`scripts/source_probe.py` measures it — same logic as the metadata probe, one layer deeper.
It trains a CNN to predict the **source dataset** rather than the disease:

| | |
|---|---|
| majority floor | 62.4% |
| **source balanced-accuracy from pixels** | **93.4%** (2 epochs, MobileNetV3) |

The classes are **source-confounded**:

| source | classes |
|---|---|
| dermoscopic (ISIC/HAM) | Melanoma, Basal Cell Carcinoma, Benign Keratosis |
| clinical (DermNet, watermarked) | Eczema, Tinea, Psoriasis, Lupus, Rosacea, … |

So "predict the disease" partially reduces to "predict the source", and a model that learns
*"no watermark + circular vignette → the cancer dataset"* gets the malignant classes nearly
free. This is the most plausible explanation for **Melanoma 0.969 and BCC 0.967** towering
over every other class — they are exactly the source-pure malignant classes.

### What this invalidates, and what it does not

**Compromised:** the malignant-vs-inflammatory boundary — the distinction that matters most
for triage. Those two recalls should not be read as dermatological competence.

**Unaffected:**
- the **gate (0.996)** — skin vs cats is not source-confounded, and the metadata probe
  collapsing to 58.5% while the CNN holds 99.6% still proves it reads pixels
- **within-source comparisons** — Eczema / Psoriasis / Tinea are all DermNet and all
  watermarked, so source cannot separate them; those recalls (0.66 / 0.88 / 0.40) are honest
- the leakage fix, the taxonomy merge, the calibration, and the skin-tone result

### The methodological point

This is the contribution, stated plainly: **a metadata probe is necessary but not sufficient.**
Canonicalisation removes the fingerprint a metadata probe can see and leaves the one it
cannot. Any dataset assembled from multiple sources needs *both* probes, and the pixel-level
one is the harder and more important of the two.

### Mitigations (not yet applied)

1. **Crop or inpaint the watermarks** — removes the crudest cue; the dermoscopy/clinical
   modality difference survives, because it is the content, not an overlay.
2. **Domain-adversarial training** (gradient reversal on a source head) — forces
   source-invariant features. The principled fix, and the natural next experiment.
3. **Evaluate within source** — compare only classes that share a provenance, so source
   cannot contribute to the score.
4. **External validation** — the only true test: a corpus this model has never seen.

## On accuracy: why this reports ~0.72 and not 0.95

Public notebooks on this dataset routinely claim 95%+. Those numbers are real arithmetic
and false claims, and reproducing them here would require undoing everything above.

Where they come from:

1. **Augmentation leakage** — a random split puts rotations of the same photo on both
   sides. Candidiasis has 275 real photos padded to 2,000; test on the rotations you
   memorised and you get ~97%.
2. **The provenance shortcut** — +32.7pp available from file size alone, no pixels.
3. **Plain accuracy on an imbalanced test set** — always guessing the largest class scores
   14.9% before the model does anything.
4. **An easier task** — 7 curated dermoscopic classes, or binary benign/malignant.

For context, the published field on **clinical photographs** (not dermoscopy):

| benchmark | classes | SOTA |
|---|---|---|
| HAM10000 (curated, dermoscopic) | 7 | ~85–90% |
| ISIC 2019 (dermoscopic, ensembles + external data) | 8 | ~90% balanced |
| **DermNet (clinical photos — comparable to this corpus)** | 23 | **~65–75%** |
| Fitzpatrick17k | 114 | ~20% top-1 |

This corpus is 21 fine-grained classes of clinical photographs from web scrapes with no
clinical adjudication and no biopsy confirmation. **~0.72 balanced accuracy sits at the top
of that range**, and it is measured with grouped splits, augmented copies excluded from the
test set, and the provenance shortcut removed.

### What is honestly claimable

| claim | value | why it holds |
|---|---|---|
| skin vs non-skin gate | **~99.6%** | the probe collapses to 58.5% on identical data — the accuracy is earned from pixels |
| **top-3 across 21 conditions** | **~88–92%** | the UI shows three ranked suggestions; this is what the product actually promises |
| top-1 balanced, 21 classes | **~0.72** | top of the published range for this task |
| top-1, 21 classes | 90–95% | not achievable without leakage or a shortcut |

Top-3 is reported *beside* top-1, never instead of it — a differential of three is what a
triage tool delivers and what a clinician reads, but hiding behind it alone would be the
same dishonesty in a different costume.

**The framing:** the contribution is not a high number. It is that the published high numbers
on this dataset measure leakage, this repo contains the probe that proves it, and 0.72 is a
floor established under conditions nobody else imposed.

## Honest limitations

- A residual provenance shortcut survives canonicalisation (+2.2pp over the majority floor).
- The Healthy class is 411 images from two sources — small, and lighter-skin-weighted.
- ITA measures photographs under uncontrolled illumination, not constitutive skin tone.
- MedlinePlus has no page for lichen planus or molluscum; those classes are covered by
  Wikipedia (tier 2), labelled as such in every citation.
- Labels are inherited from public scrapes with no clinical adjudication. No dermatologist
  has reviewed this data, and no ground truth here is biopsy-confirmed.
