# A consistent English narrator for YouTube

For tone, pitch, and pause markers, see [VOICE_TONE.md](VOICE_TONE.md).

Goal: an original narrator with delivery inspired by the reference video,
reused across scripts. This is speaker reference conditioning, not model training.
The reference video's audio has not been auditioned here; the direction below
is a starting brief for a history narrator, not a verified description of it.

## Create and keep the speaker

The included **Elias** recording is a generated English speaker reference. After
selecting **VoxCPM2 English**, the studio selects saved English voices before
design presets and starts with **Calm** delivery. Use Elias directly for a full
script; you do not need to create a new speaker on first use. Listen to the
reference and an output sample to decide whether its delivery suits your channel.
The steps below are for creating another speaker or replacing your choice.

1. Start the studio with `.venv/bin/python app.py`.
2. In Settings, choose **VoxCPM2 English · Voice design & cloning** and click
   **Apply model**.
3. In Create, start with **English Male - Warm** and **Calm**.
   This is an initial audition choice; change the voice after listening if needed.
4. Under Voice options, enter this delivery direction:

   > Smooth, warm, relaxed history narration. Speak at a gently slower,
   > unhurried pace with flowing phrases, soft expression, and clear articulation.
   > Use gentle pauses between ideas and slightly longer pauses at sentence
   > boundaries. Keep volume and pitch steady, with subtle curiosity and
   > restrained emphasis. Keep the delivery comfortable for long listening.

5. Generate this short original audition at 10 steps and guidance 2.0:

   > Imagine a village before electric light. As the evening fades, a small
   > fire gathers people together. The darkness changes the rhythm of daily life.

6. Listen for accent, tone, pace, intelligibility, and whether you would enjoy
   hearing this speaker for a full video. Adjust the brief and audition again
   if needed. A generated design is not yet a fixed speaker.
7. On the sample you choose, open **Keep this speaker**, name it **Elias**, and
   click **Save this speaker**. The studio stores up to 20 seconds of the sample
   as a reusable English reference and selects the saved speaker.
8. Use **Elias** for every subsequent English script. Leave temporary reference
   audio empty so it does not override the saved recording. Start with the same
   **Calm** style and the smooth, unhurried delivery direction above. The reference improves consistency; it does
   not guarantee identical delivery or error-free pronunciation.

Long English scripts require a saved or uploaded reference before generation.
This prevents each section from designing a new speaker. To keep a second voice,
audition another short sample and save it as **Noah**. Select Elias or Noah for
the entire script. Back up both `voices/` and `voices.json`; these hold the reusable
recordings and their names and remain available after restarting the app.

For an original human narrator instead, record a consenting performer following
the same brief. Save a clean, short single-speaker WAV in **Voices**, choose
**English**, and give the speaker a reusable name. Avoid background music,
overlapping speakers, clipping, and long silence.

## Compare before making a full video

Generate three different short passages using the saved speaker: a quiet scene,
a passage containing names and dates written as spoken words, and an explanatory
paragraph. Listen for speaker drift, pronunciation errors, unnatural pauses,
and excessive drama. Revise the direction based on those samples before a long run.
The studio splits long scripts and supplies the reference to every section.

## When actual training is useful

English support is already in VoxCPM2. First evaluate reference conditioning.
Fine-tuning is a separate option if you need better consistency for a chosen
speaker and can supply recordings with accurate matching transcripts.

The [official model card](https://huggingface.co/openbmb/VoxCPM2) describes
LoRA fine-tuning from as little as 5–10 minutes of audio. That is a starting
quantity, not a quality guarantee. Use recordings from one authorized speaker,
keep separate held-out recordings, and compare results against the reference-only
baseline. Mixing unrelated English speakers will not define one narrator.

Follow the [official fine-tuning guide](https://voxcpm.readthedocs.io/en/latest/finetuning/finetune.html)
in a separate matching training environment. See [TRAINING.md](TRAINING.md)
for this project's current trainer setup and hardware limitations. The existing
`training.prepare_data` command imports Khmer pilot data; it is not an English
speaker importer. No English training dataset or trained adapter has been created.

To refine this brief against the video, provide a short audio excerpt for listening
analysis. Use its delivery as a reference for the original narrator, rather than
using that recording as Elias's speaker identity.
