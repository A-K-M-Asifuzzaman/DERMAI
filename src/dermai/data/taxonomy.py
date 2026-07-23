"""Merge the vendor's 27 folders into a clinically coherent label set.

Why this file exists
--------------------
The raw folders are not a taxonomy -- they are the union of several scraped
datasets, so the same condition appears under several names and some folders are
umbrella terms that swallow other folders. No model can separate a synonym pair:
the images are drawn from the same distribution and only the folder name differs.
Left alone, those pairs produce a permanent block of confusion-matrix noise that
looks like model error but is really label error.

Merging also blunts the provenance shortcut measured by scripts/provenance_probe.py.
`Moles` is a 720x472 DermNet scrape and `Melanocytic Nevi (NV)` is a 600x450
HAM10000 export -- the same disease at two resolutions. Kept apart, resolution
alone separates them (the probe scored 75% on NV). Merged, the class spans both
provenances, so resolution stops predicting the label.

Every merge below is a synonym or a strict subset relationship, not a convenience.
"""

from __future__ import annotations

# raw folder name -> merged clinical label
MERGE_MAP: dict[str, str] = {
    # --- synonyms: the same condition scraped from two sources -----------------
    # "Moles" is the lay term for melanocytic nevi. Identical pathology.
    "Moles": "Melanocytic Nevus",
    "Melanocytic Nevi (NV)": "Melanocytic Nevus",
    # ISIC's benign/malignant export: the malignant half is overwhelmingly melanoma.
    "malignant": "Melanoma",
    "Melanoma": "Melanoma",
    # HAM10000's "benign keratosis-like lesions" is defined to include seborrhoeic
    # keratoses, so the two folders are a superset/subset pair, not two classes.
    "Seborrh_Keratoses": "Benign Keratosis",
    "Benign Keratosis-like Lesions": "Benign Keratosis",
    # Atopic dermatitis is the commonest form of eczema -- a subset, not a sibling.
    "Atopic Dermatitis": "Eczema",
    "Eczema": "Eczema",
    # Tinea and candidiasis are both superficial fungal infections; the companion
    # archive (IMG_CLASSES) already groups them as one class.
    "Tinea": "Fungal Infection",
    "Candidiasis": "Fungal Infection",
    # --- kept as-is -----------------------------------------------------------
    "Acne": "Acne",
    "Actinic_Keratosis": "Actinic Keratosis",
    "Sun_Sunlight_Damage": "Sun Damage",
    "Psoriasis": "Psoriasis",
    "Lichen": "Lichen Planus",
    "Rosacea": "Rosacea",
    "Vitiligo": "Vitiligo",
    "Warts": "Warts and Viral Infection",
    "Infestations_Bites": "Infestations and Bites",
    "Bullous": "Bullous Disease",
    "DrugEruption": "Drug Eruption",
    "Lupus": "Lupus",
    "Vasculitis": "Vasculitis",
    "Vascular_Tumors": "Vascular Tumor",
    "Basal Cell Carcinoma": "Basal Cell Carcinoma",
}

# Folders excluded from the fine-grained classifier.
#
# These are umbrella terms whose contents overlap classes we keep, so their labels
# are not separable even in principle. A photo in "SkinCancer" may be a melanoma or
# a BCC -- both of which have their own class -- so the label carries no information
# the other classes don't already claim. Training on them injects label noise into
# exactly the malignant classes that matter most for triage.
#
# Cost: ~1,984 real photos (7% of the corpus). Worth it -- these folders would
# otherwise poison the melanoma/BCC decision boundary, and correctly flagging
# malignancy is the whole point of the product.
DROPPED: dict[str, str] = {
    "SkinCancer": "umbrella: overlaps Melanoma and Basal Cell Carcinoma",
    "Benign_tumors": "umbrella: overlaps Benign Keratosis, Melanocytic Nevus, Vascular Tumor",
}

# Coarse triage grouping, used for the second head and for the UI's urgency banner.
# Getting the fine class wrong inside a group is a much cheaper mistake than
# getting the group wrong, so this is what the product actually acts on.
URGENCY: dict[str, str] = {
    "Melanoma": "urgent",
    "Basal Cell Carcinoma": "urgent",
    "Actinic Keratosis": "monitor",
    "Melanocytic Nevus": "monitor",
    "Benign Keratosis": "monitor",
    "Vascular Tumor": "monitor",
    "Sun Damage": "monitor",
    "Lupus": "see-clinician",
    "Vasculitis": "see-clinician",
    "Bullous Disease": "see-clinician",
    "Drug Eruption": "see-clinician",
    "Psoriasis": "routine",
    "Eczema": "routine",
    "Acne": "routine",
    "Rosacea": "routine",
    "Vitiligo": "routine",
    "Lichen Planus": "routine",
    "Fungal Infection": "routine",
    "Warts and Viral Infection": "routine",
    "Infestations and Bites": "routine",
    "Healthy": "routine",
}


def merged_labels() -> list[str]:
    return sorted(set(MERGE_MAP.values()))


def apply_merge(frame, label_col: str = "label"):
    """Drop the umbrella folders and rewrite labels to the merged taxonomy."""
    out = frame[~frame[label_col].isin(DROPPED)].copy()
    out[label_col] = out[label_col].map(MERGE_MAP)
    unmapped = out[label_col].isna().sum()
    if unmapped:
        raise ValueError(f"{unmapped} rows have labels missing from MERGE_MAP")
    return out.reset_index(drop=True)
