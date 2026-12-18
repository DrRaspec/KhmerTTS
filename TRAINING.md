# Khmer voice training starter

The app runs VoxCPM2. `training/prepare_data.py` downloads a bounded pilot,
not a full corpus, and does not start training or change the studio's voices.

## Prepare clips

Run from this project directory:

```bash
.venv/bin/python -m pip install -r requirements-data.txt
.venv/bin/python -m training.prepare_data --count 24
```

The downloader accepts 2–20 second Khmer clips, checks for empty/nonfinite audio,
converts to mono PCM16 WAV at 16 kHz, and preserves the original transcript.
It uses a small Hugging Face preview page rather than downloading full parquet
shards. Re-running reuses existing WAVs and rebuilds absolute manifest paths.
Run it again after moving this project to a training machine.

| Source | Use in this pilot | License / attribution |
| --- | --- | --- |
| [OpenSLR42 mirror](https://huggingface.co/datasets/deepdml/openslr42-khmer-tts) | One speaker, `0308`; separate train/validation | CC-BY-SA-4.0; Google LLC; mirror by deepdml |
| [Digital Divide Data](https://huggingface.co/datasets/Digital-Divide-Data/khmer-speech-dataset) | One speaker, `f-adt1-0001`; separate train/validation | CC-BY-SA-4.0; Digital Divide Data |
| [FLEURS](https://huggingface.co/datasets/google/fleurs) | Khmer `km_kh`, validation split; evaluation only | CC-BY-4.0; Google, Conneau et al. (2022) |
| [Common Voice / Mozilla Data Collective](https://mozilladatacollective.com/api-reference) | Pending authenticated download and acceptance of dataset terms | Preserve the exact downloaded release's license and terms |

OpenSLR and DDD remain separate so each pilot adapts one identified speaker.
FLEURS' preview has no speaker identity field; gender and sentence IDs are not
speaker IDs, so those clips are not used to define a named person. Common Voice
needs account access and dataset terms accepted through Mozilla; do not bypass
that access step or substitute an unofficial mirror.

Each source under `data/khmer_pilot/` has `audio/`, `provenance.jsonl`, and
`summary.json`. Provenance includes dataset revision, source row, speaker ID,
license, attribution, transcript, audio hash, and listening-review status.
Single-speaker sources also have `train.jsonl`, `validation.jsonl`, and
`pilot_lora.yaml`. Identical normalized transcripts stay in the same partition.
FLEURS has only `evaluation.jsonl`. Downloaded data is excluded from Git.

Listen to every pilot clip and check its transcript before a quality run. These
automated checks cannot establish pronunciation, recording cleanliness, or text
accuracy. The small, sequential sample is for testing the pipeline, not a
representative language training corpus. Preserve the listed attribution and
license terms when using or redistributing dataset material.

## Actual training

Use the [official VoxCPM trainer](https://github.com/OpenBMB/VoxCPM/blob/main/scripts/train_voxcpm_finetune.py)
and [fine-tuning guide](https://voxcpm.readthedocs.io/en/latest/finetuning/finetune.html).
The current studio environment has VoxCPM 2.0.3; set up training in a separate
environment with the trainer's matching dependencies.

The guide estimates about 20 GB VRAM for VoxCPM2 LoRA under its reference
configuration; that is not a guarantee for this pilot. CUDA training is the
documented route. This Mac's training compatibility and memory capacity have
not been validated, and no training process has been launched.

For a chosen training machine:

1. Prepare the data there, or re-run the importer to refresh local paths.
2. Obtain the official trainer and install its training dependencies in an
   isolated environment. Download the `openbmb/VoxCPM2` base model there.
3. Set `pretrained_path` in the chosen source's `pilot_lora.yaml` to that model
   directory. The generated `models/VoxCPM2` path is a placeholder.
4. Validate both manifests using `voxcpm validate --manifest PATH --sample-rate 16000`.
5. From the official trainer checkout, run:

```bash
python scripts/train_voxcpm_finetune.py --config_path /absolute/path/to/data/khmer_pilot/openslr42/pilot_lora.yaml
```

The generated configuration is a 100-step pipeline test. Batch size 1 and
gradient accumulation 8 are starting settings, not measured memory guarantees.
Do not treat a completed test as a quality improvement: compare held-out speech,
speaker similarity, pronunciation, stopping behavior, and FLEURS evaluation.
Then expand the selected speaker's recordings and tune training duration based
on those comparisons. Training separate speaker adapters requires separate runs.

No adapter is integrated into the studio until one has actually been trained
and evaluated. A saved reference voice can be used without model training.

## Build the voice library from dataset speakers

Each prepared speaker can become a saved studio voice with a transcript, so the
app uses continuation mode and the speaker stays the same in every generation:

```bash
.venv/bin/python -m training.prepare_data --sources hifitts_92 hifitts_9017 --count 24
.venv/bin/python -m training.import_voices --dry-run   # review, then run without it
```

`prepare_data` offers every Hi-Fi TTS reader (`hifitts_<reader>`, 6 female and
4 male, gender from the paper's Table 2) and every OpenSLR 42 speaker
(`openslr42`, `openslr42_<speaker>`). The importer picks the cleanest 7–20 s
clip, or joins short clips with their transcripts, normalizes loudness, and
saves `voices/<name>.wav` plus transcript, license, and attribution in
`voices.json`. Existing names are kept unless `--replace` is given.

Gender for OpenSLR 42 and DDD is estimated from median pitch because the data
does not label it. Although the original archive is named `km_kh_male`, all 16
OpenSLR 42 speakers measure 200–345 Hz, a typical female range; listen before
relying on a label. No openly downloadable, speaker-labelled Khmer male
recording was found: DDD's male speakers require a Hugging Face login and
accepting its terms, and `seanghay/km-speech-corpus` has no speaker IDs.

Credit each dataset when distributing audio made with these voices: OpenSLR 42
(Google LLC, CC BY-SA 4.0), Hi-Fi TTS (NVIDIA, Bakhturina et al. 2021, CC BY 4.0;
LibriVox public-domain recordings), and DDD Khmer ASR Cultural Dataset
(Digital Divide Data, CC BY-SA 4.0; do not attempt to identify its speakers).
