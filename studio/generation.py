"""Speech generation, model switching, cancellation, and timing estimates."""

import hashlib
import json
import re
import tempfile
import time
from concurrent.futures import TimeoutError as FutureTimeout
from contextvars import copy_context
from pathlib import Path
from uuid import uuid4

import gradio as gr
import numpy as np
import soundfile as sf
import torch

from .config import HARDWARE, RUNTIME_DEVICE, STEP_RECOMMENDATION, ESTIMATES, OUTPUT_DIR
from .generation_estimates import estimate_value
from .thermal import DEFAULT_HEAT_LIMIT, heat_label, heat_level, too_hot
from .script_controls import auto_tone, parse_script
from .speech_models import (
    FULL_MODEL, VOX_MODELS, VOX_CHUNK_CHARS, GenerationCancelled,
    SpeechModelManager, generation_executor, model_language, split_vox_text,
)
from .voices import (
    VOICES, SCRIPT_SAMPLES, build_voice_prompt, get_voice_reference, get_voice_transcript,
    safe_filename, styles_for_model, voices_for_model,
)


MODEL_MANAGER = SpeechModelManager(RUNTIME_DEVICE)


def prepare_waveform(wav):
    if hasattr(wav, "detach"):
        wav = wav.detach().cpu().numpy()

    wav = np.asarray(wav)
    wav = np.squeeze(wav)

    return wav


def match_section(audio, target_rms, sample_rate):
    """Even out loudness between separately generated sections and avoid edge clicks."""
    audio = audio.astype(np.float32, copy=True)
    rms = float(np.sqrt(np.mean(audio ** 2)))
    if target_rms and rms > 1e-5:
        audio *= float(np.clip(target_rms / rms, 0.5, 2.0))
    peak = float(np.max(np.abs(audio)))
    if peak > 0.99:
        audio *= 0.99 / peak
    fade = min(len(audio) // 2, round(sample_rate * 0.01))
    if fade:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        audio[:fade] *= ramp
        audio[-fade:] *= ramp[::-1]
    return audio


def generation_worker(task, text, options, lock_voice=False):
    engine = MODEL_MANAGER.load(task)
    task.check()
    task.phase = "Creating your audio"
    task.inference_started = time.perf_counter()
    print(f"Model ready | {task.model_key} | Device: {engine.device}")
    if isinstance(text, list):
        print(f"Creating {len(text)} short sections")
        sections = []
        previous_speech = False
        locked_reference = None
        target_rms = None
        try:
            for index, section in enumerate(text):
                task.check()
                task.phase = f"Creating section {index + 1} of {len(text)}"
                print(f"Section {index + 1}/{len(text)}")
                if isinstance(section, (float, int)):
                    sections.append(np.zeros(round(engine.sample_rate * section), dtype=np.float32))
                    previous_speech = False
                    continue
                audio = prepare_waveform(engine.generate(section, options, task))
                task.check()
                if audio.size == 0:
                    raise ValueError(f"Section {index + 1} produced no audio.")
                if lock_voice and locked_reference is None:
                    # A designed voice is resampled on every call; clone the first
                    # section so later sections keep the same speaker.
                    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as handle:
                        locked_reference = handle.name
                    sf.write(locked_reference, audio, engine.sample_rate)
                    options = {**options, "reference_wav_path": locked_reference}
                if target_rms is None:
                    target_rms = float(np.sqrt(np.mean(audio.astype(np.float32) ** 2)))
                if previous_speech:
                    sections.append(np.zeros(round(engine.sample_rate * 0.25), dtype=np.float32))
                sections.append(match_section(audio, target_rms, engine.sample_rate))
                previous_speech = True
        finally:
            if locked_reference:
                Path(locked_reference).unlink(missing_ok=True)
        wav = np.concatenate(sections)
    else:
        wav = engine.generate(text, options, task)
    task.check()
    return wav, engine.sample_rate, time.perf_counter() - task.inference_started


def cancel_generation(request: gr.Request):
    owner = request.session_hash if request else "local"
    if MODEL_MANAGER.cancel(owner):
        return "**Stopping…** Waiting for the current computation to finish. No audio will be saved."
    return "**No active generation to cancel in this session.**"


def model_description(key):
    language = model_language(key)
    if key not in VOX_MODELS:
        return (
            f"One {language} voice · Low memory · **Noncommercial only**"
        )
    return (
        f"{language} voice design & cloning · High memory"
    )


def switch_model(key, script=None):
    try:
        MODEL_MANAGER.switch(key)
    except (ValueError, RuntimeError) as error:
        raise gr.Error(str(error)) from error
    full = key in VOX_MODELS
    voices = voices_for_model(key)
    language = model_language(key)
    script_update = gr.update(
        placeholder="Write your English script here…" if language == "English" else "សរសេរអត្ថបទខ្មែររបស់អ្នកនៅទីនេះ…",
    )
    if not script or script in SCRIPT_SAMPLES.values():
        script_update["value"] = SCRIPT_SAMPLES[language]
    return (
        key, model_description(key),
        gr.update(
            choices=voices, value=voices[0], interactive=full,
            info=None,
        ),
        gr.update(choices=styles_for_model(key), value="Calm" if language == "English" else "Natural", interactive=full),
        gr.update(interactive=full), gr.update(interactive=full),
        gr.update(interactive=full), gr.update(interactive=full),
        gr.update(interactive=full), gr.update(interactive=full),
        "**Ready.** Model selected.",
        script_update,
    )


def estimate_signature(model_key, steps, voice, style, custom_style, reference, continuation=False):
    full = model_key in VOX_MODELS
    signature = {
        "hardware": HARDWARE, "torch": str(torch.__version__), "model": model_key,
        "steps": int(steps) if full else None,
        "voice": voice if full else None, "style": style if full else None,
        "custom_style": custom_style if full else None,
        "reference": str(reference) if full and reference else None,
        "chunk_chars": VOX_CHUNK_CHARS if full else None,
        "script_controls": 1 if full else None,
    }
    if full and continuation:
        # Added only when used so existing timing history stays valid.
        signature["continuation"] = True
    return hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()


def preview_estimate(text, voice, style, custom_style, reference, steps, model_key):
    continuation = bool(get_voice_transcript(voice, reference))
    reference = reference or VOICES.get(voice, {}).get("reference")
    key = estimate_signature(model_key, steps, voice, style, custom_style, reference, continuation)
    count = len(re.sub(r"\s", "", text or ""))
    return f"Estimate: **{estimate_value(ESTIMATES.estimate(key, count))}**"


HOT_MESSAGE = (
    "**Stopped: your computer is too hot ({level}).** No audio was saved. "
    "Let it cool down for a few minutes, then try again. You can change this in **Settings → Heat protection**."
)


def generate_audio(
    text, selected_voice, selected_style, custom_style, temporary_reference,
    cfg_value, inference_steps, model_key=FULL_MODEL, heat_limit=DEFAULT_HEAT_LIMIT,
    request: gr.Request = None, progress=gr.Progress(),
):
    if not text or not text.strip():
        raise gr.Error("Please enter a script.")
    text = text.strip()
    if len(text) > 4000:
        raise gr.Error("Please keep the script below 4000 characters.")
    level = heat_level()
    if too_hot(heat_limit, level):
        yield None, None, HOT_MESSAGE.format(level=heat_label(level))
        return
    owner = request.session_hash if request else "local"
    heat_stop = {}

    def stopped_message(default="**Generation cancelled.** No audio was saved."):
        return HOT_MESSAGE.format(level=heat_stop["level"]) if heat_stop else default

    try:
        task = MODEL_MANAGER.begin(owner, model_key)
    except (RuntimeError, ValueError) as error:
        raise gr.Error(str(error)) from error

    try:
        yield None, None, "### Preparing voice"
        progress(None, desc="Preparing text and voice")
        full = model_key in VOX_MODELS
        reference_path = None
        generation_text = text
        options = {}
        lock_voice = False
        continuation = False
        if model_key in VOX_MODELS:
            # Plain scripts get tone and pauses from punctuation automatically.
            text, _ = auto_tone(text)
        controlled = "[" in text or "]" in text
        plan = None
        if controlled:
            try:
                if not full:
                    raise ValueError("Script controls require VoxCPM2. Select the Khmer or English VoxCPM2 model.")
                plan = parse_script(text)
            except ValueError as error:
                yield None, None, f"**Check your script controls:** {error}"
                return
        if full:
            if not selected_voice:
                raise gr.Error("Please choose a speaker.")
            reference_path = get_voice_reference(selected_voice, temporary_reference)
            chunks = [item["text"] for item in plan if isinstance(item, dict)] if plan else split_vox_text(text)
            lock_voice = len(chunks) > 1 and not reference_path
            voice_prompt = build_voice_prompt(
                selected_voice, selected_style, custom_style, has_reference=bool(reference_path),
            )
            # After the first section is cloned, only delivery is described.
            locked_prompt = build_voice_prompt(
                selected_voice, selected_style, custom_style, has_reference=True,
            ) if lock_voice else voice_prompt
            items = plan or [{"text": chunk, "direction": ""} for chunk in chunks]
            transcript = get_voice_transcript(selected_voice, temporary_reference)
            # VoxCPM prepends prompt_text to the target text, so a "(style)"
            # prefix would land mid-sentence; tone/pitch markers need style mode.
            continuation = bool(transcript) and not any(
                isinstance(item, dict) and item["direction"] for item in items
            )
            generation_text = []
            prompt = voice_prompt
            for item in items:
                if not isinstance(item, dict):
                    generation_text.append(item)
                elif continuation:
                    generation_text.append(item["text"])
                else:
                    direction = f", {item['direction']}" if item["direction"] else ""
                    generation_text.append(f"({prompt}{direction}) {item['text']}")
                    prompt = locked_prompt
            if len(generation_text) == 1:
                generation_text = generation_text[0]
            options = {
                "cfg_value": float(cfg_value), "inference_timesteps": int(inference_steps),
                "normalize": False, "retry_badcase": False,
            }
            if reference_path:
                options["reference_wav_path"] = reference_path
            if continuation:
                options["prompt_wav_path"] = reference_path
                options["prompt_text"] = transcript + " "
            if int(inference_steps) > STEP_RECOMMENDATION["range_max"]:
                gr.Info("This step setting exceeds the suggested range and may take longer.")

        started = time.perf_counter()
        estimate_key = estimate_signature(
            model_key, inference_steps, selected_voice, selected_style, custom_style, reference_path,
            continuation,
        )
        character_count = len(re.sub(r"\s", "", text))
        estimate = ESTIMATES.estimate(estimate_key, character_count)
        print(f"\nStarting speech generation | {model_key}")
        if full:
            print(
                f"Voice: {selected_voice} | Style: {selected_style} | "
                f"CFG: {float(cfg_value):g} | Steps: {int(inference_steps)} | "
                f"Reference: {'yes' if reference_path else 'none'} | "
                f"Mode: {'continuation (transcript)' if continuation else 'style prompt'}"
            )
        try:
            progress(None, desc="Loading model / creating audio")
            with generation_executor(task) as executor:
                context = copy_context()
                future = executor.submit(
                    context.run, generation_worker, task, generation_text, options, lock_voice,
                )
                while True:
                    elapsed = time.perf_counter() - started
                    minutes, seconds = divmod(int(elapsed), 60)
                    level = heat_level()
                    if not task.cancelled.is_set() and too_hot(heat_limit, level):
                        # Stops at the next computation checkpoint, like the Stop button.
                        heat_stop["level"] = heat_label(level)
                        task.cancelled.set()
                        print(f"Heat protection: stopping generation ({heat_stop['level']})")
                    stopping = task.cancelled.is_set()
                    phase = "Stopping" if stopping else task.phase.replace("your audio", "audio")
                    inference_elapsed = (
                        time.perf_counter() - task.inference_started
                        if task.inference_started is not None else 0
                    )
                    timing = (
                        "—" if stopping or task.phase == "Loading model"
                        else estimate_value(estimate, inference_elapsed)
                    )
                    yield None, None, (
                        f"**{phase}**\n\n"
                        f"Elapsed **{minutes:02d}:{seconds:02d}** · Remaining **{timing}**"
                        f" · Heat **{heat_label(level)}**"
                    )
                    try:
                        wav, sample_rate, inference_seconds = future.result(timeout=1)
                        break
                    except FutureTimeout:
                        if future.done():
                            wav, sample_rate, inference_seconds = future.result()
                            break
            task.check()
        except GenerationCancelled:
            progress(None, desc="Cancelled")
            yield None, None, stopped_message(
                "**Generation cancelled.** No audio was saved. You can switch models or try again."
            )
            return
        except Exception as error:
            print(f"Generation error: {error}")
            if task.cancelled.is_set():
                yield None, None, stopped_message()
                return
            yield None, None, (
                "**We couldn’t finish this audio.** Check the terminal for details. "
                "Try a shorter script or switch models."
            )
            return

        wav = prepare_waveform(wav)
        generation_seconds = time.perf_counter() - started
        audio_seconds = len(wav) / sample_rate
        progress(None, desc="Saving your audio")
        yield None, None, "**Saving your audio…** Preparing the player and WAV download."
        # Cancellation after inference still discards the result before saving.
        if task.cancelled.is_set():
            yield None, None, stopped_message()
            return
        filename = safe_filename(selected_voice if full else f"mms_{model_language(model_key).lower()}")
        output_path = OUTPUT_DIR / f"{filename}_{uuid4().hex[:8]}.wav"
        try:
            sf.write(output_path, wav, sample_rate)
        except Exception as error:
            print(f"Audio save error: {error}")
            yield None, None, "**Audio could not be saved.** Check disk space and the terminal error."
            return
        try:
            MODEL_MANAGER.commit(task)
        except GenerationCancelled:
            output_path.unlink(missing_ok=True)
            yield None, None, stopped_message()
            return
        print(
            f"Audio ready | Duration: {audio_seconds:.1f}s | "
            f"Total time: {generation_seconds:.1f}s "
            f"(inference: {inference_seconds:.1f}s)\n"
            f"Saved to: {output_path}"
        )
        ESTIMATES.record(estimate_key, character_count, inference_seconds)
        progress(1, desc="Audio ready")
        yield str(output_path), str(output_path), (
            f"### Your audio is ready\n\n"
            f"**Audio:** {audio_seconds:.1f}s · **Generation:** {generation_seconds:.1f}s"
            + (
                "\n\nMatched the saved recording's delivery. Style and Extra direction "
                "are not applied in this mode; add `[tone=…]` to use them."
                if continuation else ""
            )
        )
    finally:
        # The executor has joined before this point. Switching cannot race a worker.
        MODEL_MANAGER.finish(task)


def generate_named_take(
    text, selected_voice, selected_style, custom_style, temporary_reference,
    cfg_value, inference_steps, model_key=FULL_MODEL, heat_limit=DEFAULT_HEAT_LIMIT,
    request: gr.Request = None, progress=gr.Progress(),
):
    for audio, download, status in generate_audio(
        text, selected_voice, selected_style, custom_style, temporary_reference,
        cfg_value, inference_steps, model_key, heat_limit, request, progress,
    ):
        take = {"path": audio, "language": model_language(model_key)} if audio else None
        # One plain section is spoken verbatim, so its text can be saved as the
        # reference transcript.
        if take and model_key in VOX_MODELS and "[" not in text and len(split_vox_text(text)) == 1:
            take["transcript"] = text.strip()
        yield audio, download, status, take
