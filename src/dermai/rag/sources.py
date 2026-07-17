"""Map each predicted class to authoritative source queries.

The knowledge base is fetched from MedlinePlus (US National Library of Medicine),
which is public domain and citable. Nothing in this project's guidance is authored
by us or improvised by the language model: every claim the assistant makes must be
traceable to a retrieved passage with a real URL, or it does not get made.

Some classes need several queries because the merged label spans more than one
MedlinePlus topic (our Fungal Infection = tinea + candidiasis), and some need a
broader query because MedlinePlus has no page at our granularity (Benign Keratosis).
"""

from __future__ import annotations

# merged class label -> MedlinePlus healthTopics search terms
CLASS_QUERIES: dict[str, list[str]] = {
    "Acne": ["acne"],
    "Actinic Keratosis": ["actinic keratosis", "skin cancer"],
    "Basal Cell Carcinoma": ["basal cell carcinoma", "skin cancer"],
    "Benign Keratosis": ["seborrheic keratosis", "skin conditions"],
    # MedlinePlus has no lichen planus page (verified: "lichen planus" returns only
    # Skin Conditions and Mouth Disorders), so this class is covered by WIKI_GAPS.
    "Bullous Disease": ["pemphigus", "bullous pemphigoid"],
    "Drug Eruption": ["drug reactions", "drug allergy"],
    "Eczema": ["eczema", "atopic dermatitis"],
    "Fungal Infection": ["tinea infections", "candidiasis", "ringworm"],
    "Healthy": ["skin aging", "sun exposure", "skin conditions"],
    "Infestations and Bites": ["insect bites and stings", "scabies", "lice"],
    "Lichen Planus": ["lichen planus"],
    "Lupus": ["lupus"],
    "Melanocytic Nevus": ["moles", "nevus"],
    "Melanoma": ["melanoma", "skin cancer"],
    "Psoriasis": ["psoriasis"],
    "Rosacea": ["rosacea"],
    "Sun Damage": ["sun exposure", "sunburn"],
    "Vascular Tumor": ["hemangioma", "vascular diseases"],
    "Vasculitis": ["vasculitis"],
    "Vitiligo": ["vitiligo"],
    "Warts and Viral Infection": ["warts", "molluscum contagiosum"],
}

# Classes MedlinePlus does not cover at our granularity, filled from Wikipedia.
#
# This is a deliberate two-tier design, not a shortcut. MedlinePlus is public domain
# and clinically reviewed, so it is the primary tier. But it simply has no page for
# lichen planus or molluscum contagiosum -- verified directly against the API, which
# returns only the "Skin Conditions" umbrella for both. Rather than let those classes
# retrieve nothing (the assistant would then have no grounded basis to say anything)
# or silently serve a generic page as if it were specific, we fetch Wikipedia and
# label the tier explicitly, so the UI and the citation can show which tier answered.
#
# Wikipedia is CC BY-SA: attribution is required and is carried in every chunk's URL.
WIKI_GAPS: dict[str, list[str]] = {
    "Lichen Planus": ["Lichen planus"],
    "Warts and Viral Infection": ["Molluscum contagiosum"],
    "Benign Keratosis": ["Seborrheic keratosis"],
    "Actinic Keratosis": ["Actinic keratosis"],
    "Basal Cell Carcinoma": ["Basal-cell carcinoma"],
    "Vascular Tumor": ["Hemangioma"],
    "Bullous Disease": ["Bullous pemphigoid"],
    "Melanocytic Nevus": ["Melanocytic nevus"],
}

# Red-flag guidance surfaced regardless of retrieval, driven by the urgency tier.
# This is deliberately not left to the model: it is the safety floor, so it is
# static text under version control rather than generated prose that could drift.
URGENCY_GUIDANCE: dict[str, str] = {
    "urgent": (
        "This pattern can be associated with skin cancer. Please arrange to see a "
        "doctor or dermatologist promptly for an in-person assessment. Do not rely "
        "on this tool to rule cancer in or out."
    ),
    "see-clinician": (
        "Conditions of this kind can involve more than the skin and often need "
        "medical assessment, sometimes including blood tests. Please see a doctor."
    ),
    "monitor": (
        "Lesions of this kind are usually benign, but changes in size, shape, colour, "
        "bleeding or itching are worth getting checked. If in doubt, see a doctor."
    ),
    "routine": (
        "This is commonly managed in primary care. If it is painful, spreading, not "
        "improving, or affecting your daily life, see a doctor."
    ),
}

DISCLAIMER = (
    "This tool is an educational demonstration built on a research dataset. It is "
    "not a medical device, it has not been clinically validated, and it cannot "
    "diagnose. Always consult a qualified clinician about a skin concern."
)
