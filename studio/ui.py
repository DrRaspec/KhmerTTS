"""Gradio layout and event wiring for the voice studio."""

import html

import gradio as gr

from .config import HARDWARE, STEP_RECOMMENDATION
from .speech_models import ENGLISH_MODEL, FULL_MODEL, MODEL_CHOICES

DEFAULT_MODEL = ENGLISH_MODEL
from .generation import (
    cancel_generation, generate_named_take, model_description, preview_estimate, switch_model,
)
from .thermal import DEFAULT_HEAT_LIMIT, HEAT_LIMITS, heat_label
from .script_controls import AUTO_PARAGRAPH_PAUSE, PITCHES, TONES, auto_tone
from .history import COLUMNS, clear_takes, delete_take, history_rows, history_summary, take_path
from .voices import (
    SCRIPT_SAMPLES, VOICES, add_permanent_voice, save_generated_voice, styles_for_model, voices_for_model,
)


def lock_for_generation():
    return (
        gr.update(value="Generating…", interactive=False),
        gr.update(interactive=False),
        "**Preparing audio…**",
        gr.update(interactive=True),
    )


def unlock_after_generation():
    return (
        gr.update(value="Generate audio", interactive=True),
        gr.update(interactive=True),
        gr.update(interactive=False),
    )


def lock_for_voice_save():
    """
    Disable important actions while saving a voice.
    """

    return (
        gr.Button(
            value="Generate audio",
            interactive=False,
        ),

        gr.Button(
            value="Saving…",
            interactive=False,
        ),

        "⏳ **Saving permanent voice...**",
    )


def unlock_after_voice_save():
    return (
        gr.Button(
            value="Generate audio",
            interactive=True,
        ),

        gr.Button(
            value="Save voice",
            interactive=True,
        ),
    )


STUDIO_THEME = gr.themes.Soft(
    primary_hue="blue", neutral_hue="slate", radius_size="lg",
    font=["Inter", "ui-sans-serif", "system-ui", "-apple-system", "Segoe UI", "sans-serif"],
).set(
    body_background_fill="#F4F6FA", body_background_fill_dark="#1C1D26",
    block_background_fill="#FFFFFF", block_background_fill_dark="#262833",
    block_border_width="0px", block_radius="16px",
    block_shadow="0 1px 2px rgba(16, 24, 40, 0.04)", block_shadow_dark="none",
    background_fill_secondary="#F4F6FA", background_fill_secondary_dark="#1F2029",
    input_background_fill="#F7F8FB", input_background_fill_dark="#1F2029",
    border_color_primary="#E7EAF0", border_color_primary_dark="#33354A",
    button_primary_background_fill="#4F7BFF", button_primary_background_fill_hover="#3F6AF0",
    button_primary_text_color="#FFFFFF",
    button_secondary_background_fill="#EEF2FF", button_secondary_background_fill_dark="#2E3140",
    block_label_background_fill="transparent", block_label_background_fill_dark="transparent",
    block_title_background_fill="transparent", block_title_background_fill_dark="transparent",
    block_title_text_color="#344054", block_title_text_color_dark="#E4E7EC",
    block_label_text_color="#344054", block_label_text_color_dark="#E4E7EC",
)

STUDIO_CSS = """
.gradio-container { max-width: 100% !important; padding: 0 !important; }
footer { display: none !important; }
#studio-shell { gap: 0; min-height: 100vh; flex-wrap: nowrap; }

/* Sidebar */
#sidebar { background: var(--block-background-fill); padding: 28px 16px !important;
    border-right: 1px solid var(--border-color-primary); gap: 6px; flex: 0 0 236px !important;
    position: sticky; top: 0; align-self: flex-start; min-height: 100vh; }
.brand { display: flex; align-items: center; gap: 10px; padding: 0 10px 26px; }
.brand-mark { width: 34px; height: 34px; border-radius: 10px; display: flex; align-items: center;
    justify-content: center; color: #fff; font-weight: 700;
    background: linear-gradient(135deg, #4F7BFF, #B455FF); }
.brand-name { font-size: 19px; font-weight: 600; letter-spacing: -0.3px; }
.nav-btn { justify-content: flex-start !important; background: transparent !important; box-shadow: none !important;
    border: none !important; color: var(--body-text-color) !important; font-weight: 500 !important;
    padding: 10px 14px !important; border-radius: 12px !important; min-height: 42px; }
.nav-btn:hover { background: var(--background-fill-secondary) !important; }
.nav-btn.active { background: #EAF0FF !important; color: #3F6AF0 !important; }
.dark .nav-btn.active { background: #FFFFFF !important; color: #1C1D26 !important; }
.nav-divider { border-top: 1px solid var(--border-color-primary); margin: 14px -16px; }
.help-card { margin-top: 28px; padding: 18px; border-radius: 16px; background: #EEF2FF; font-size: 13px; line-height: 1.5; }
.dark .help-card { background: #2E3140; }
.help-card strong { display: block; margin-bottom: 4px; font-size: 14px; }

/* Main area */
#main { padding: 28px 36px !important; gap: 22px; min-width: 0; }
#topbar { align-items: center; }
.page-title h1 { margin: 0 !important; font-size: 26px !important; font-weight: 600 !important; letter-spacing: -0.6px; }
.page-title p { margin: 2px 0 0; color: var(--body-text-color-subdued); font-size: 13px; }
#theme-toggle { max-width: 130px; border-radius: 999px !important; }
.overview { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 16px; }
.stat { background: var(--block-background-fill); border-radius: 16px; padding: 18px 20px; }
.stat-label { font-size: 13px; color: var(--body-text-color-subdued); }
.stat-value { font-size: 28px; font-weight: 600; letter-spacing: -0.6px; margin-top: 6px; }
.stat-value.small { font-size: 17px; line-height: 1.3; margin-top: 10px; }
.stat-note { font-size: 12px; color: var(--body-text-color-subdued); margin-top: 4px; }
.stat-note.good { color: #22A06B; }

/* Content */
#studio-tabs .tab-wrapper { display: none !important; }
#studio-tabs > .tabitem { padding: 0; border: none; background: transparent; }
.studio-card { border-radius: 16px !important; padding: 22px !important; background: var(--block-background-fill) !important; }
.studio-card h2 { font-size: 16px !important; font-weight: 600 !important; margin: 0 0 2px !important; }
.studio-card .section-intro p { color: var(--body-text-color-subdued); font-size: 13px; margin: 0 0 8px; }
#script-box textarea { font-size: 18px; line-height: 1.9; min-height: 240px; }
#generate-action { min-height: 48px; border-radius: 12px; font-size: 15px; }
#progress-card { padding: 12px 14px; border-radius: 12px; background: var(--background-fill-secondary); }
#progress-card p { margin: 0; font-size: 13px; }
#progress-card h3 { margin: 0 0 6px; font-size: 15px; }
#timing-preview { color: var(--body-text-color-subdued); font-size: 12px; }
#timing-preview p { margin: 0; }
#runtime-card { color: var(--body-text-color-subdued); font-size: 13px; }
#preview-card { gap: 14px; }
#audio-preview { min-height: 130px; border-radius: 14px; }
.card-divider { border-top: 1px solid var(--border-color-primary); margin: 10px 0 6px; }
#history-table { border-radius: 12px; overflow: hidden; }
#history-table td, #history-table th { font-size: 13px; }
#history-table, #history-table * { font-family: var(--font) !important; }
#history-table tbody tr { cursor: pointer; }
#script-tools { align-items: center; gap: 12px; }
.guide-card table { font-size: 13px; width: 100%; }
.guide-card td, .guide-card th { padding: 8px 10px !important; vertical-align: top; }
.guide-card h2 { margin-top: 4px !important; }
.guide-card pre, .guide-card pre code { white-space: pre-wrap !important; word-break: break-word; }
.guide-card p { font-size: 13px; color: var(--body-text-color-subdued); }
#script-tools .section-intro p { margin: 0; }

@media (max-width: 900px) {
    #studio-shell { flex-wrap: wrap; }
    #sidebar { flex: 1 1 100% !important; min-height: 0; position: static; flex-direction: row;
        flex-wrap: wrap; align-items: center; padding: 14px !important; border-right: none;
        border-bottom: 1px solid var(--border-color-primary); }
    .brand { padding: 0 8px 0 0; }
    .nav-divider, .help-card { display: none; }
    #main { padding: 18px 14px !important; }
    .overview { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
"""

PAGES = {
    "create": ("Create", "Write a script, pick a voice, and generate audio."),
    "voices": ("Voices", "Save a speaker once and reuse it in every script."),
    "guide": ("Guide", "How tones, pitch, pauses, and Auto tone shape your audio."),
    "history": ("History", "Listen to, download, or delete your generated takes."),
    "settings": ("Settings", "Speech model and generation quality."),
}
THEME_TOGGLE_JS = "() => { document.body.classList.toggle('dark'); }"


def page_title(page):
    title, subtitle = PAGES[page]
    return f'<div class="page-title"><h1>{title}</h1><p>{subtitle}</p></div>'


def overview_cards(model_key=DEFAULT_MODEL):
    def saved(language_model):
        return sum(1 for name in voices_for_model(language_model) if VOICES[name].get("reference"))
    model = model_key.split(" · ")[0]
    takes, size = history_summary()
    cards = [
        ("Khmer voices", str(saved(FULL_MODEL)), "Saved speakers", False),
        ("English voices", str(saved(ENGLISH_MODEL)), "Saved speakers", False),
        ("Model", html.escape(model), "Loads on first take", True),
        ("History", str(takes), f"Takes · {size:.0f} MB on disk", False),
    ]
    return '<div class="overview">' + "".join(
        f'<div class="stat"><div class="stat-label">{label}</div>'
        f'<div class="stat-value{" small" if small else ""}">{value}</div>'
        f'<div class="stat-note{" good" if small else ""}">{note}</div></div>'
        for label, value, note, small in cards
    ) + "</div>"


def show_page(page):
    return (
        gr.Tabs(selected=page), page_title(page),
        *(gr.update(elem_classes=["nav-btn", "active"] if key == page else ["nav-btn"]) for key in PAGES),
    )


def take_label(name):
    return f"**{html.escape(name)}**" if name else "Nothing selected yet."


def refresh_history(model_key=DEFAULT_MODEL):
    return gr.update(value=history_rows()), overview_cards(model_key)


def select_history_take(evt: gr.SelectData):
    name = (evt.row_value or [None])[0]
    path = take_path(name)
    if path is None:
        return None, take_label(None), None, gr.update(value=None, interactive=False), gr.update(interactive=False)
    return name, take_label(name), str(path), gr.update(value=str(path), interactive=True), gr.update(interactive=True)


def delete_history_take(name, model_key):
    message = f"Deleted **{html.escape(name)}**." if delete_take(name) else "That take was already removed."
    return (
        None, take_label(None), None, gr.update(value=None, interactive=False),
        gr.update(interactive=False), message, *refresh_history(model_key),
    )


def confirm_clear_history(model_key):
    count = clear_takes()
    return (
        None, take_label(None), None, gr.update(value=None, interactive=False),
        gr.update(interactive=False), f"Deleted {count} take(s).", gr.update(visible=False),
        gr.update(visible=True), *refresh_history(model_key),
    )


TONE_USES = {
    "natural": "Everyday narration, explanations",
    "curious": "Questions, wondering, \"did you know…\"",
    "warm": "Kind words, comfort, thanks, love",
    "serious": "Warnings, important facts, news",
    "excited": "Good news, surprises, jokes",
}
PITCH_USES = {
    "natural": "Default speaking pitch",
    "low": "Calm, confident, dramatic moments",
    "high": "Light, cheerful, playful lines",
}


def guide_tones():
    rows = "\n".join(
        f"| `[tone={key}]` | {TONE_USES[key]} | {description} |" for key, description in TONES.items()
    )
    pitch_rows = "\n".join(
        f"| `[pitch={key}]` | {PITCH_USES[key]} | {description} |" for key, description in PITCHES.items()
    )
    return (
        "## Tones\n"
        "Put a tone marker before the words it should affect. It lasts until another tone or `[reset]`.\n\n"
        "| Marker | Use it for | What the model is asked to do |\n| --- | --- | --- |\n" + rows +
        "\n\n## Pitch\n"
        "Pitch combines with tone, e.g. `[tone=warm][pitch=low]`.\n\n"
        "| Marker | Use it for | What the model is asked to do |\n| --- | --- | --- |\n" + pitch_rows
    )


GUIDE_CONTROLS = """## Pauses and reset
| Marker | Effect |
| --- | --- |
| `[pause=0.7]` | Inserts exactly 0.7 s of silence. 0–5 s each, 30 s per script. |
| `[reset]` | Removes tone and pitch; back to the Style you selected. |

Markers are never spoken. They need a **VoxCPM2** model (not MMS).

## Example
```text
[tone=curious]តើអ្នកដឹងទេ? [pause=0.7]
[tone=warm][pitch=low]មនុស្សម្នាក់ៗ មានរបៀបគិតខុសៗគ្នា។ [reset]
[tone=excited]Guess what? We did it!
```
"""

GUIDE_AUTO = f"""## ✨ Auto tone
Click **Auto tone** under the script to add markers from punctuation:

| In your script | Auto tone adds |
| --- | --- |
| Ends with `?`, starts with `តើ`, has a Khmer question word (`ហេតុអ្វី`, `ម៉េច`, `ប៉ុន្មាន`, `ពេលណា`, `ឯណា`, `កន្លែងណា`, `អ្នកណា`), or ends with `ឬទេ` / `ឬអត់` | `[tone=curious]` |
| Ends with `!` | `[tone=excited]` |
| Normal sentence after those | `[reset]` |
| Blank line between paragraphs | `[pause={AUTO_PARAGRAPH_PAUSE}]` |

Scripts that already contain markers are left as written. You can edit every marker afterwards.
"""

GUIDE_TIPS = """## Tips for good results
- **Keep one voice:** choose a saved speaker. Voices with a transcript copy their recording's delivery.
- **Tone markers switch transcript voices to style mode** for that script, so tones and Style apply.
- **Punctuation matters:** `។` `.` end sentences, `?` sounds like a question, `!` adds energy.
- **English words in Khmer:** write them as Khmer sounds, e.g. វ៉ាយហ្វាយ for Wi‑Fi.
- **Test first:** generate one or two lines before a long script.
- Tone and pitch are guidance for the model, so results vary between takes.
"""


def heat_status_text():
    label = heat_label()
    if label == "Not available":
        return "This computer does not report its heat level, so generation is never stopped for heat."
    return (
        f"Current heat: **{label}**. Generation stops safely when the computer reaches the "
        "level above, and won't start until it cools down. No audio is saved from a stopped take."
    )


def apply_auto_tone(text):
    script, changes = auto_tone(text)
    if "[" in (text or ""):
        gr.Info("This script already has markers, so Auto tone left it as written.")
    elif changes:
        gr.Info(f"Added {changes} marker(s). Listen to a short test before the full script.")
    else:
        gr.Info("No questions, exclamations, or paragraph breaks found, so nothing changed.")
    return script


def build_app():
    """Build the interface without launching a server or loading a speech model."""
    with gr.Blocks(title="Voice Studio", fill_width=True) as app:
        active_model = gr.State(DEFAULT_MODEL)
        generated_take = gr.State(None)

        with gr.Row(elem_id="studio-shell", equal_height=False):
            with gr.Column(scale=0, min_width=220, elem_id="sidebar"):
                gr.HTML(
                    '<div class="brand"><div class="brand-mark" aria-hidden="true">ក</div>'
                    '<div class="brand-name">Voice Studio</div></div>'
                )
                nav_buttons = [
                    gr.Button(PAGES[key][0], elem_classes=["nav-btn", "active"] if key == "create" else ["nav-btn"])
                    for key in PAGES
                ]
                gr.HTML(
                    '<div class="nav-divider"></div>'
                    '<div class="help-card"><strong>Keep one voice</strong>'
                    "Pick a saved speaker. Voices with a transcript match their recording most closely.</div>"
                )
            with gr.Column(scale=1, elem_id="main"):
                with gr.Row(elem_id="topbar"):
                    title = gr.HTML(page_title("create"))
                    theme_button = gr.Button("☀︎ / ☾  Theme", size="sm", elem_id="theme-toggle", scale=0)
                overview = gr.HTML(overview_cards())
                with gr.Tabs(elem_id="studio-tabs") as studio_tabs:
                    with gr.Tab("Create", id="create"):
                        with gr.Row(equal_height=False):
                            with gr.Column(scale=3, min_width=320, elem_classes="studio-card"):
                                gr.Markdown("## Your script")
                                with gr.Row():
                                    selected_voice = gr.Dropdown(
                                        choices=voices_for_model(DEFAULT_MODEL), value=voices_for_model(DEFAULT_MODEL)[0],
                                        label="Voice", filterable=False, scale=2,
                                    )
                                    selected_style = gr.Dropdown(
                                        choices=styles_for_model(DEFAULT_MODEL), value="Calm", label="Style", scale=1, filterable=False,
                                    )
                                text_input = gr.Textbox(
                                    label="Script", show_label=False,
                                    placeholder="Write your English script here…",
                                    lines=8,
                                    value=SCRIPT_SAMPLES["English"],
                                    elem_id="script-box",
                                )
                                with gr.Row(elem_id="script-tools"):
                                    auto_tone_button = gr.Button("✨ Auto tone", size="sm", scale=0, min_width=120)
                                    gr.Markdown(
                                        "Applied automatically when you generate: curious tone for questions, excited "
                                        "tone for `!`, and pauses between paragraphs. Use this button to preview "
                                        "and edit the markers; any marker you write turns automatic off.",
                                        elem_classes="section-intro",
                                    )
                                with gr.Accordion("Voice options", open=False):
                                    custom_style = gr.Textbox(
                                        label="Extra direction", placeholder="Warm and conversational…",
                                        lines=2,
                                    )
                                    temporary_reference = gr.Audio(
                                        label="Reference voice", sources=["upload", "microphone"],
                                        type="filepath", format="wav",
                                    )
                                    gr.Markdown("A clean 10–20s clip overrides the selected voice.", elem_classes="section-intro")
                                with gr.Accordion("Script controls", open=False):
                                    gr.Markdown(
                                        "`[tone=curious]` `[tone=warm]` `[tone=serious]` `[tone=excited]` "
                                        "`[pitch=low]` `[pitch=high]` `[pause=0.7]` `[reset]`\n\n"
                                        "Open **Guide** in the sidebar to see what each tone expresses, with examples."
                                    )
                            with gr.Column(scale=2, min_width=300, elem_id="preview-card", elem_classes="studio-card"):
                                gr.Markdown("## Audio preview")
                                gr.Markdown("Create a take, then listen or download.", elem_classes="section-intro")
                                audio_output = gr.Audio(
                                    label="Audio preview", show_label=False, type="filepath", format="wav",
                                    interactive=False, elem_id="audio-preview",
                                )
                                generation_status = gr.Markdown(
                                    "Ready when you are.", elem_id="progress-card", sanitize_html=True,
                                )
                                timing_preview = gr.Markdown(
                                    "Estimate: **Run a sample first**", elem_id="timing-preview",
                                )
                                with gr.Row():
                                    generate_button = gr.Button(
                                        "Generate audio", variant="primary", size="lg", scale=3,
                                        elem_id="generate-action",
                                    )
                                    cancel_button = gr.Button("Stop", interactive=False, scale=1, min_width=70)
                                download_button = gr.DownloadButton(label="Download WAV", variant="secondary")
                                with gr.Accordion("Keep this speaker", open=False):
                                    gr.Markdown("Like this voice? Name it to reuse it in every script.", elem_classes="section-intro")
                                    generated_voice_name = gr.Textbox(label="Speaker name", placeholder="Elias, Sokha, Noah…")
                                    save_generated_button = gr.Button("Save this speaker")
                                    generated_voice_status = gr.Markdown()

                    with gr.Tab("Voices", id="voices"):
                        with gr.Row(equal_height=False):
                            with gr.Column(scale=1, min_width=300, elem_classes="studio-card"):
                                gr.Markdown("## Save a voice")
                                gr.Markdown("Record once. Reuse in any script.", elem_classes="section-intro")
                                new_voice_audio = gr.Audio(
                                    label="Reference recording", sources=["upload", "microphone"],
                                    type="filepath", format="wav",
                                )
                                gr.Markdown("Use a clean 10–20s clip of one speaker.", elem_classes="section-intro")
                            with gr.Column(scale=1, min_width=300, elem_classes="studio-card"):
                                gr.Markdown("## Voice details")
                                new_voice_language = gr.Dropdown(
                                    choices=list(SCRIPT_SAMPLES), value="English", label="Language", filterable=False,
                                )
                                new_voice_name = gr.Textbox(label="Name", placeholder="Sophea, Vannak…")
                                new_voice_description = gr.Textbox(
                                    label="Description", placeholder="Warm, clear speaking voice", lines=3,
                                )
                                new_voice_transcript = gr.Textbox(
                                    label="Transcript (optional)", lines=3,
                                    placeholder="The exact words spoken in the recording",
                                    info="Matches the recording's voice and delivery closely. Style is then not applied.",
                                )
                                save_voice_button = gr.Button("Save voice", variant="primary")
                                permanent_voice_status = gr.Markdown("Saved voices appear in the Create tab.", elem_classes="section-intro")

                    with gr.Tab("Guide", id="guide"):
                        with gr.Row(equal_height=False):
                            with gr.Column(scale=3, min_width=320, elem_classes=["studio-card", "guide-card"]):
                                gr.Markdown(guide_tones())
                            with gr.Column(scale=2, min_width=300, elem_classes=["studio-card", "guide-card"]):
                                gr.Markdown(GUIDE_CONTROLS)
                        with gr.Row(equal_height=False):
                            with gr.Column(scale=1, min_width=300, elem_classes=["studio-card", "guide-card"]):
                                gr.Markdown(GUIDE_AUTO)
                            with gr.Column(scale=1, min_width=300, elem_classes=["studio-card", "guide-card"]):
                                gr.Markdown(GUIDE_TIPS)

                    with gr.Tab("History", id="history"):
                        with gr.Row(equal_height=False):
                            with gr.Column(scale=3, min_width=320, elem_classes="studio-card"):
                                gr.Markdown("## Your takes")
                                gr.Markdown("Newest first. Select a row to play it.", elem_classes="section-intro")
                                history_table = gr.Dataframe(
                                    headers=COLUMNS, value=history_rows(), interactive=False,
                                    show_label=False, wrap=False, elem_id="history-table",
                                    column_widths=["52%", "12%", "22%", "14%"],
                                )
                            with gr.Column(scale=2, min_width=300, elem_classes="studio-card"):
                                gr.Markdown("## Selected take")
                                selected_take = gr.State(None)
                                selected_take_label = gr.Markdown("Nothing selected yet.", elem_classes="section-intro")
                                history_audio = gr.Audio(
                                    show_label=False, type="filepath", interactive=False, elem_id="history-audio",
                                )
                                with gr.Row():
                                    history_download = gr.DownloadButton("Download", interactive=False, scale=1)
                                    delete_take_button = gr.Button(
                                        "Delete this take", variant="stop", interactive=False, scale=1,
                                    )
                                gr.HTML('<div class="card-divider"></div>')
                                gr.Markdown("## Clear history")
                                gr.Markdown(
                                    "Deletes every generated take. Saved voices are not affected.",
                                    elem_classes="section-intro",
                                )
                                clear_button = gr.Button("Clear all takes", variant="secondary")
                                with gr.Row(visible=False) as confirm_row:
                                    confirm_clear_button = gr.Button("Yes, delete all", variant="stop")
                                    cancel_clear_button = gr.Button("Cancel")
                                history_status = gr.Markdown(elem_classes="section-intro")

                    with gr.Tab("Settings", id="settings"):
                        with gr.Row(equal_height=False):
                            with gr.Column(scale=1, min_width=300, elem_classes="studio-card"):
                                gr.Markdown("## Speech model")
                                model_choice = gr.Dropdown(
                                    choices=MODEL_CHOICES, value=DEFAULT_MODEL, label="Model", show_label=False, filterable=False,
                                )
                                model_info = gr.Markdown(model_description(DEFAULT_MODEL), elem_classes="section-intro")
                                switch_model_button = gr.Button("Apply model", variant="secondary")
                                gr.Markdown(f"Device: **{HARDWARE['accelerator']}**", elem_id="runtime-card")
                                gr.HTML('<div class="card-divider"></div>')
                                gr.Markdown("## Heat protection")
                                heat_limit = gr.Dropdown(
                                    choices=list(HEAT_LIMITS), value=DEFAULT_HEAT_LIMIT, show_label=False,
                                    filterable=False,
                                )
                                heat_status = gr.Markdown(heat_status_text(), elem_classes="section-intro")
                            with gr.Column(scale=1, min_width=300, elem_classes="studio-card"):
                                gr.Markdown("## Generation")
                                inference_steps = gr.Slider(
                                    minimum=4, maximum=30, value=STEP_RECOMMENDATION["default"], step=1,
                                    label="Detail steps",
                                    info=f"Lower is faster · Recommended: {STEP_RECOMMENDATION['range_min']}–{STEP_RECOMMENDATION['range_max']}",
                                )
                                with gr.Row():
                                    quick_test_button = gr.Button("Fast · 4 steps", size="sm")
                                    recommended_button = gr.Button("Recommended", size="sm")
                                with gr.Accordion("Advanced", open=False):
                                    cfg_value = gr.Slider(
                                        minimum=1.0, maximum=3.0, value=2.0, step=0.1,
                                        label="Voice guidance", info="Default: 2.0",
                                    )
                        with gr.Accordion("About timing & models", open=False):
                            gr.Markdown(
                                "Estimates learn from completed takes and exclude model loading. "
                                "Stop cancels at the next computation checkpoint.\n\n"
                                "MMS Khmer and English each have one voice, without cloning or style controls. "
                                "[CC-BY-NC 4.0](https://huggingface.co/facebook/mms-tts-khm) · Noncommercial only."
                            )

        theme_button.click(fn=None, js=THEME_TOGGLE_JS)
        for key, button in zip(PAGES, nav_buttons):
            button.click(
                fn=lambda page=key: show_page(page),
                outputs=[studio_tabs, title, *nav_buttons], queue=False,
            )

        nav_buttons[list(PAGES).index("settings")].click(fn=heat_status_text, outputs=heat_status, queue=False)
        history_outputs = [history_table, overview]
        app.load(fn=refresh_history, inputs=active_model, outputs=history_outputs, queue=False)
        nav_buttons[list(PAGES).index("history")].click(
            fn=refresh_history, inputs=active_model, outputs=history_outputs, queue=False,
        )
        selection_outputs = [selected_take, selected_take_label, history_audio, history_download, delete_take_button]
        history_table.select(fn=select_history_take, outputs=selection_outputs, queue=False)
        delete_take_button.click(
            fn=delete_history_take, inputs=[selected_take, active_model],
            outputs=[*selection_outputs, history_status, *history_outputs], queue=False,
        )
        clear_button.click(
            fn=lambda: (gr.update(visible=True), gr.update(visible=False), "Delete every take? This cannot be undone."),
            outputs=[confirm_row, clear_button, history_status], queue=False,
        )
        cancel_clear_button.click(
            fn=lambda: (gr.update(visible=False), gr.update(visible=True), ""),
            outputs=[confirm_row, clear_button, history_status], queue=False,
        )
        confirm_clear_button.click(
            fn=confirm_clear_history, inputs=active_model,
            outputs=[*selection_outputs, history_status, confirm_row, clear_button, *history_outputs], queue=False,
        )

        auto_tone_button.click(fn=apply_auto_tone, inputs=text_input, outputs=text_input, queue=False)

        quick_test_button.click(fn=lambda: 4, outputs=inference_steps, queue=False)
        recommended_button.click(
            fn=lambda: STEP_RECOMMENDATION["default"], outputs=inference_steps, queue=False,
        )

        switch_model_button.click(
            fn=switch_model, inputs=[model_choice, text_input],
            outputs=[
                active_model, model_info, selected_voice, selected_style, custom_style,
                temporary_reference, inference_steps, cfg_value, quick_test_button,
                recommended_button, generation_status, text_input,
            ],
            queue=False,
        ).then(fn=overview_cards, inputs=active_model, outputs=overview, queue=False)
        cancel_button.click(fn=cancel_generation, outputs=generation_status, queue=False)
        save_generated_button.click(
            fn=save_generated_voice,
            inputs=[generated_voice_name, generated_take, active_model],
            outputs=[selected_voice, generated_voice_name, generated_voice_status, temporary_reference],
        ).then(fn=overview_cards, inputs=active_model, outputs=overview, queue=False)
        estimate_inputs = [
            text_input, selected_voice, selected_style, custom_style,
            temporary_reference, inference_steps, active_model,
        ]
        for control in estimate_inputs:
            control.change(fn=preview_estimate, inputs=estimate_inputs, outputs=timing_preview, queue=False)

        save_voice_button.click(
            fn=lock_for_voice_save,
            inputs=[],
            outputs=[
                generate_button,
                save_voice_button,
                permanent_voice_status,
            ],
            queue=False,
        ).then(
            fn=add_permanent_voice,
            inputs=[
                new_voice_name,
                new_voice_description,
                new_voice_audio,
                new_voice_language,
                active_model,
                new_voice_transcript,
            ],
            outputs=[
                selected_voice,
                new_voice_name,
                new_voice_description,
                new_voice_audio,
                permanent_voice_status,
                new_voice_transcript,
            ],
            show_progress="full",
        ).then(
            fn=unlock_after_voice_save,
            inputs=[],
            outputs=[
                generate_button,
                save_voice_button,
            ],
            queue=False,
        ).then(fn=overview_cards, inputs=active_model, outputs=overview, queue=False)

        # ========================================================
        # GENERATE AUDIO
        #
        # 1. Lock buttons
        # 2. Generate
        # 3. Unlock buttons
        # ========================================================

        generate_button.click(
            fn=lock_for_generation,
            inputs=[],
            outputs=[
                generate_button,
                save_voice_button,
                generation_status,
                cancel_button,
            ],
            queue=False,
        ).then(
            fn=generate_named_take,
            inputs=[
                text_input,
                selected_voice,
                selected_style,
                custom_style,
                temporary_reference,
                cfg_value,
                inference_steps,
                active_model,
                heat_limit,
            ],
            outputs=[
                audio_output,
                download_button,
                generation_status,
                generated_take,
            ],
            show_progress="full",
        ).then(
            fn=unlock_after_generation,
            inputs=[],
            outputs=[
                generate_button,
                save_voice_button,
                cancel_button,
            ],
            queue=False,
        ).then(
            fn=preview_estimate, inputs=estimate_inputs, outputs=timing_preview, queue=False,
        ).then(fn=refresh_history, inputs=active_model, outputs=history_outputs, queue=False)
    return app
