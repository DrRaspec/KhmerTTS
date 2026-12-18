# Voice tone and script controls

Use this guide for natural delivery, tone, pitch, and pauses in Khmer and English.
For setup and running the app, see [README.md](README.md). For the default English
narrator and auditions, see [ENGLISH_VOICE.md](ENGLISH_VOICE.md).

## Choose the speaker and delivery

Select a saved speaker such as **Khmer Female · SLR 0308** for Khmer, or **Elias** for
English. A saved recording supplies speaker identity; Style and Extra direction
request how that speaker delivers the script. Keep temporary reference audio
empty unless you intend to override the selected speaker.

For Khmer educational explanations, start with **Natural**. It requests a
comfortable opening pitch, gentle sentence-level rises and falls, subtle
emphasis, smooth endings, and an unhurried pace. For relaxed English narration,
start with **Calm**. Test a short passage before a full script.

In **Voice options → Extra direction**, try:

> Explain warmly to one listener. Show gentle curiosity in questions, lightly
> emphasize key words, and use natural rises and falls with a relaxed pace.

## Punctuation and pronunciation

Use `។` or `.` for sentence endings, commas for smaller breaks, and `?` for
questions. `!` can request stronger expression and `...` can suggest hesitation;
use both sparingly. These cues do not guarantee pitch or pause duration.
Blank lines create generation sections, not precisely timed pauses.

For mixed Khmer and English scripts, write letters as spoken Khmer when useful:
**ឌី, អាយ, អេស, ស៊ី**. Replace English words with Khmer explanations if their
pronunciation is unreliable. Listen to unfamiliar names and abbreviations.

## Script controls

VoxCPM2 Khmer and English accept these markers directly in the script:

| Marker | Effect |
| --- | --- |
| `[pause=0.7]` | Inserts 0.7 seconds of silence, in addition to any silence produced by the model |
| `[tone=curious]` | Requests gently curious delivery for following phrases |
| `[tone=warm]` | Requests warm, reassuring delivery |
| `[pitch=low]` | Requests a slightly lower comfortable pitch |
| `[reset]` | Clears marker directions and returns to the selected Style and Extra direction |

Allowed tones: `natural`, `curious`, `warm`, `serious`, `excited`.
Allowed pitch values: `natural`, `low`, `high`. Tone and pitch are model guidance,
not exact pitch measurements or guaranteed intonation. Pause markers insert
silence at the output sample rate; the model can also produce its own pauses.
Markers are removed from spoken text. Unknown or malformed markers show a
validation message before model loading. MMS does not support these controls.

```text
[tone=curious]តើអ្នកដឹងទេ? [pause=0.7]
[tone=warm][pitch=low]មនុស្សម្នាក់ៗ មានរបៀបគិតខុសៗគ្នា។ [reset]
```

Directions persist until changed or reset. With a saved voice such as
Elias, each section reuses that reference. With a design preset, the first
section is cloned and reused for the remaining sections. Changes can increase generation time and may introduce audible
transitions; begin with a short audition. Pauses allow 0–5 seconds each, up to
30 seconds in a script. At most 100 sections and pauses are allowed.

