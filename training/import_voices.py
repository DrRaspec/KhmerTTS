"""Turn prepared dataset speakers into saved studio voices with transcripts.

Run from the project root after training.prepare_data. For each speaker folder,
picks the cleanest clip (or joins a few short ones) as a 7-20 second reference,
saves it under voices/, and records transcript, license, and attribution in
voices.json. Existing voices with the same name are kept unless --replace.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf


SAMPLE_RATE = 16_000
MIN_SECONDS, TARGET_SECONDS, MAX_SECONDS = 7.0, 10.0, 20.0
JOIN_SILENCE = 0.3
TARGET_RMS, MAX_PEAK = 0.05, 0.95
MALE_MAX_F0 = 165.0  # Hz; only used when the dataset does not document gender.
SOURCE_NAMES = {"openslr42": "SLR", "hifitts": "HiFi", "ddd": "DDD"}


def noise_ratio(audio):
    """Quiet-frame level relative to speech level; lower is cleaner."""
    frame = 1024
    usable = len(audio) // frame * frame
    if not usable:
        return 1.0
    rms = np.sqrt(np.mean(audio[:usable].reshape(-1, frame) ** 2, axis=1))
    return float(np.percentile(rms, 10) / (np.percentile(rms, 90) + 1e-9))


def build_reference(clips):
    """clips: dicts with audio (array), text, noise. Returns (audio, transcript)."""
    clean = [clip for clip in clips if np.max(np.abs(clip["audio"])) < 0.99] or clips
    clean.sort(key=lambda clip: clip["noise"])
    singles = [c for c in clean[:5] if MIN_SECONDS <= len(c["audio"]) / SAMPLE_RATE <= MAX_SECONDS]
    if singles:
        best = min(singles, key=lambda c: abs(len(c["audio"]) / SAMPLE_RATE - TARGET_SECONDS))
        parts = [best]
    else:
        parts, seconds = [], 0.0
        for clip in clean:
            length = len(clip["audio"]) / SAMPLE_RATE
            if parts and seconds + JOIN_SILENCE + length > MAX_SECONDS:
                continue
            parts.append(clip)
            seconds += length + (JOIN_SILENCE if len(parts) > 1 else 0)
            if seconds >= TARGET_SECONDS - 2:
                break
    gap = np.zeros(round(SAMPLE_RATE * JOIN_SILENCE), dtype=np.float32)
    pieces = []
    for index, clip in enumerate(parts):
        if index:
            pieces.append(gap)
        pieces.append(clip["audio"].astype(np.float32))
    audio = np.concatenate(pieces)
    audio *= TARGET_RMS / max(float(np.sqrt(np.mean(audio ** 2))), 1e-6)
    peak = float(np.max(np.abs(audio)))
    if peak > MAX_PEAK:
        audio *= MAX_PEAK / peak
    return audio, " ".join(clip["text"].strip() for clip in parts)


def median_pitch(audio):
    import librosa
    f0, voiced, _ = librosa.pyin(audio, fmin=60, fmax=400, sr=SAMPLE_RATE)
    return float(np.nanmedian(f0[voiced])) if voiced.any() else float("nan")


def voice_name(label, language, gender, speaker):
    source = SOURCE_NAMES.get(label.split("_")[0], label)
    return f"{language} {gender} · {source} {speaker}"


def speaker_voice(folder):
    rows = [json.loads(line) for line in (folder / "provenance.jsonl").read_text().splitlines() if line]
    summary = json.loads((folder / "summary.json").read_text())
    if not rows or summary.get("partitions", {}).get("evaluation") or not summary.get("speaker_id"):
        return None  # Evaluation-only or unidentified speakers are not one person.
    clips = []
    for row in rows:
        audio, rate = sf.read(row["audio"], dtype="float32")
        if rate != SAMPLE_RATE or audio.ndim != 1:
            continue
        clips.append({"audio": audio, "text": row["text"], "noise": noise_ratio(audio)})
    if not clips:
        return None
    audio, transcript = build_reference(clips)
    pitch = median_pitch(audio)
    gender = summary.get("gender")
    gender_source = "dataset"
    if not gender:
        gender = "Male" if pitch < MALE_MAX_F0 else "Female"
        gender_source = "estimated from pitch"
    language = summary.get("language") or "Khmer"
    first = rows[0]
    return {
        "name": voice_name(folder.name, language, gender, summary["speaker_id"]),
        "audio": audio,
        "entry": {
            "description": f"Real {language} speaker from {first['dataset']} ({first['license']})",
            "permanent": True,
            "language": language,
            "gender": gender,
            "gender_source": gender_source,
            "median_pitch_hz": round(pitch, 1),
            "transcript": transcript,
            "source": f"{first['dataset']} speaker {summary['speaker_id']}",
            "license": first["license"],
            "attribution": first["attribution"],
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/khmer_pilot"))
    parser.add_argument("--replace", action="store_true", help="Overwrite voices with the same name.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    from studio.config import VOICE_DIR
    from studio.voices import load_saved_voices, safe_filename, save_voice_database

    saved = load_saved_voices()
    added = 0
    for folder in sorted(path for path in args.data.iterdir() if (path / "provenance.jsonl").exists()):
        voice = speaker_voice(folder)
        if voice is None:
            continue
        name, entry = voice["name"], voice["entry"]
        status = "exists, kept" if name in saved and not args.replace else "added"
        print(
            f"{name:34s} {len(voice['audio']) / SAMPLE_RATE:5.1f}s "
            f"pitch {entry['median_pitch_hz']:5.0f} Hz ({entry['gender_source']}) - {status}"
        )
        if status != "added" or args.dry_run:
            continue
        path = VOICE_DIR / f"{safe_filename(name)}.wav"
        sf.write(path, voice["audio"], SAMPLE_RATE, subtype="PCM_16")
        saved[name] = {"reference": str(path), **entry}
        added += 1
    if added:
        save_voice_database(saved)
    print(f"{added} voice(s) written to voices.json" + (" (dry run)" if args.dry_run else ""))


if __name__ == "__main__":
    main()
