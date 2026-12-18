"""Script markers: exact inserted silence and phrase-level model guidance."""

import re

from .speech_models import split_vox_text


TONES = {
    "natural": "relaxed conversational delivery with gentle natural rises and falls",
    "curious": "gentle curiosity, conversational question intonation",
    "warm": "warm reassuring conversational delivery",
    "serious": "restrained serious delivery with clear articulation",
    "excited": "light enthusiasm and lively expression",
}
PITCHES = {
    "natural": "comfortable natural pitch",
    "low": "slightly lower comfortable pitch, smooth phrase endings",
    "high": "slightly higher pitch with gentle expression",
}


def parse_script(text):
    """Return speech dictionaries and pause seconds; markers never reach TTS."""
    result = []
    tone = pitch = ""
    pause_total = 0.0
    for index, part in enumerate(re.split(r"(\[[^\[\]]*\])", text)):
        if index % 2 == 0:
            if "[" in part or "]" in part:
                raise ValueError("Close every script control with matching square brackets.")
            for chunk in split_vox_text(part):
                result.append({"text": chunk, "direction": ", ".join(filter(None, (tone, pitch)))})
            continue
        marker = part[1:-1].strip().lower()
        if marker == "reset":
            tone = pitch = ""
            continue
        key, separator, value = marker.partition("=")
        if not separator:
            raise ValueError(f"Unknown script control {part}. Use [pause=1], [tone=curious], [pitch=low], or [reset].")
        if key == "pause":
            if not re.fullmatch(r"\d+(?:\.\d+)?", value):
                raise ValueError("Pause must be a number from 0 to 5 seconds.")
            seconds = float(value)
            pause_total += seconds
            if seconds > 5 or pause_total > 30:
                raise ValueError("Use at most 5 seconds per pause and 30 seconds of pauses per script.")
            result.append(seconds)
        elif key == "tone" and value in TONES:
            tone = TONES[value]
        elif key == "pitch" and value in PITCHES:
            pitch = PITCHES[value]
        else:
            raise ValueError(f"Unsupported script control {part}. See Script controls for allowed values.")
    if not any(isinstance(item, dict) for item in result):
        raise ValueError("Please include spoken text, not only script controls.")
    if len(result) > 100:
        raise ValueError("Use fewer script controls (at most 100 sections and pauses).")
    return result
