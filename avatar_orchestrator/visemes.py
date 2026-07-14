"""Viseme conversion for driving blend shapes or Gaussian deformation controls."""

from __future__ import annotations

import re

from .models import VisemeCue

# Rhubarb mouth cues are intentionally mapped to renderer-neutral names.
RHUBARB_TO_AVATAR = {
    "A": ("closed", 0.95),
    "B": ("closed", 0.85),
    "C": ("wide", 0.75),
    "D": ("wide", 0.8),
    "E": ("round", 0.85),
    "F": ("round", 0.65),
    "G": ("teeth", 0.75),
    "H": ("open", 1.0),
    "X": ("neutral", 0.0),
}


def rhubarb_cues_to_visemes(cues: list[dict]) -> list[VisemeCue]:
    """Convert Rhubarb JSON cues (seconds) to normalized internal cues."""
    result = []
    for cue in cues:
        source = str(cue["value"]).upper()
        name, weight = RHUBARB_TO_AVATAR.get(source, RHUBARB_TO_AVATAR["X"])
        result.append(
            VisemeCue(time_ms=round(float(cue["start"]) * 1000), viseme=name, weight=weight)
        )
    return result


def approximate_italian_visemes(text: str, syllable_ms: int = 115) -> list[VisemeCue]:
    """A deterministic offline fallback when a phoneme aligner is unavailable.

    It does not claim Wav2Lip quality; it only keeps a 3D avatar responsive while
    the production phoneme service is offline.
    """
    phonemes = re.findall(r"[a-zàèéìòóù]+", text.lower())
    cues: list[VisemeCue] = []
    position = 0
    for word in phonemes:
        for char in word:
            if char in "oòuù":
                viseme, weight = "round", 0.8
            elif char in "aeàèéì":
                viseme, weight = "wide", 0.75
            elif char in "bmp":
                viseme, weight = "closed", 0.95
            elif char in "fv":
                viseme, weight = "teeth", 0.75
            else:
                viseme, weight = "open", 0.55
            cues.append(VisemeCue(time_ms=position, viseme=viseme, weight=weight))
            position += syllable_ms
        position += 45
    return cues or [VisemeCue(time_ms=0, viseme="neutral", weight=0)]
