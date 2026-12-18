"""Script markers: exact inserted silence and phrase-level model guidance."""

import re

from .speech_models import split_sentences, split_vox_text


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


AUTO_PARAGRAPH_PAUSE = 0.5


# Khmer questions often end in ។ rather than ?, so match the question words.
# Bare អ្វី/ណា/ទេ/នរណា are left out: they also appear in negative statements.
KHMER_QUESTION_ANYWHERE = (
    "ហេតុអ្វី", "ហេតុដូចម្តេច", "ហេតុដូចម្ដេច", "ម៉េច", "ម្តេច", "ម្ដេច",
    "ប៉ុន្មាន", "ពេលណា", "ឯណា", "កន្លែងណា", "អ្នកណា", "យ៉ាងណាដែរ", "យ៉ាងម៉េច",
)
KHMER_QUESTION_ENDINGS = ("ឬទេ", "ឬអត់", "ឬនៅ", "ដែរឬទេ", "ដែរទេ")


def sentence_tone(sentence):
    plain = sentence.rstrip("។៕!?. ")
    if (
        sentence.endswith("?") or sentence.startswith("តើ")
        or any(word in sentence for word in KHMER_QUESTION_ANYWHERE)
        or plain.endswith(KHMER_QUESTION_ENDINGS)
    ):
        return "curious"
    if sentence.endswith("!"):
        return "excited"
    return ""


def auto_tone(text):
    """Add tone and pause markers from punctuation; return (script, changes).

    Plain sentences get no marker, so saved voices with a transcript keep their
    recording's delivery unless the script has questions or exclamations.
    Scripts that already contain markers are returned unchanged.
    """
    text = (text or "").strip()
    if not text or "[" in text or "]" in text:
        return text, 0
    current, changes, pause_total, paragraphs = "", 0, 0.0, []
    for paragraph in re.split(r"\n\s*\n", text):
        lines = []
        for line in paragraph.strip().splitlines():
            pieces = []
            for sentence in split_sentences(line):
                sentence = sentence.strip()
                if not sentence:
                    continue
                tone = sentence_tone(sentence)
                if tone != current:
                    pieces.append(f"[tone={tone}]" if tone else "[reset]")
                    current = tone
                    changes += 1
                pieces.append(sentence)
            lines.append(" ".join(pieces))
        paragraphs.append("\n".join(lines))
    result = paragraphs[0]
    for paragraph in paragraphs[1:]:
        if pause_total + AUTO_PARAGRAPH_PAUSE <= 30:
            result += f" [pause={AUTO_PARAGRAPH_PAUSE}]"
            pause_total += AUTO_PARAGRAPH_PAUSE
            changes += 1
        result += "\n\n" + paragraph
    try:
        parse_script(result)
    except ValueError:
        return text, 0  # Too many sections for one script; keep it as written.
    return result, changes
