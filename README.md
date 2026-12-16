---
title: Voice Journal
emoji: 🎙️
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 7860
---

# Voice Journal — Local Speech Recognition and Emotion Reflection

## Personal voice journal

Speak in English, review and correct the live transcript, choose how you actually
felt, and optionally save a journal entry. A live waveform and animated character
respond to microphone audio and estimated vocal emotion.

**Whisper Base** handles transcription; the saved **Whisper Large V3 encoder and
trained emotion head** run in a separate local worker. Model estimates remain
separate from self-reported feelings. This is a reflection aid, not a mental-health
assessment. Emotion corpus accuracy below does not establish live-journal accuracy.

Audio is not saved. Entries are saved **only on request, unencrypted in browser
localStorage**, and can be reopened, downloaded or deleted. There are no accounts
or cloud sync. Clearing browser data, private mode, or changing the ngrok origin
can make entries unavailable; download anything you want to retain.

## Project workflow (OSEMN)

The diagram follows the project from the four Kaggle audio datasets through
cleaning, exploration, Whisper Large V3 feature extraction, supervised emotion
classification, evaluation, and deployment in the live voice journal.
Read down each column, then move to the next column on the right.

![OSEMN workflow: data preparation, Whisper Large V3 and supervised emotion classification, evaluation, and live voice journal](docs/osemn-workflow.png)

## Architecture

```mermaid
flowchart TD
    MIC[Browser microphone] --> AW[AudioWorklet: continuous mono PCM]
    AW --> WAVE[Live waveform in browser]
    AW --> WS[WebSocket: WS locally or WSS through ngrok]
    WS --> API[FastAPI server on host PC]
    API --> RESAMPLE[Stateful resampling to 16 kHz]
    RESAMPLE --> ASRBUF[Rolling ASR buffer]
    ASRBUF --> ASR[Whisper Base / faster-whisper]
    ASR --> TEXT[Partial and confirmed transcript]
    RESAMPLE --> SERBUF[Recent emotion window: up to 8 seconds]
    SERBUF --> PIPE[Local process pipe]
    PIPE --> SER[Separate PyTorch worker: Whisper Large V3 encoder]
    SER --> HEAD[Saved normalization + emotion head + temperature scaling]
    HEAD --> TONE[Emotion estimate and scores]
    TEXT --> UI[Voice journal interface]
    TONE --> UI
    TONE --> CHARACTER[Animated character]
    UI --> REVIEW[User edits words and chooses own feeling]
    REVIEW --> SAVE{Explicit save choice}
    SAVE --> LOCAL[Browser localStorage]
    SAVE --> FILE[Downloaded JSON entry]
```

Both models run on the host PC, in separate Python processes and environments to
separate CUDA dependencies. They still share GPU resources. ASR produces text
before Finish; emotion updates less frequently from a bounded recent window.
Original ASR text is retained separately from corrections in saved entries.

No external speech-recognition API is used. Phone access through ngrok transports
audio to the PC; it is not on-phone inference. Only one recording runs at a time.

## Run locally on Windows

### 1. Prerequisites and clone

Install **Python 3.12**, **Git**, and **Git LFS**. The tested PC has an RTX 4060
Laptop GPU with 8 GB VRAM and 32 GB RAM. CPU inference is supported but slower.
Internet is required for initial dependency and model downloads.

```powershell
git lfs install
git clone https://github.com/geraldadli/speech-emotion-recognition.git
cd speech-emotion-recognition
git lfs pull
```

Git LFS must download actual weights, not pointer files. The emotion encoder at
`whisper_ser_deployment/encoder/model.safetensors` is about 1.27 GB. It is an
encoder-only emotion bundle; the ASR setup downloads a separate complete model.

### 2. Set up the models

Run these scripts from the repository folder in order:

```powershell
& '.\Setup transcription.cmd'
& '.\Setup emotion.cmd'
```

The first creates `.venv-transcription` and downloads the pinned Base ASR model
into `local_transcription/models/base`. The second creates `.venv-emotion` and
installs the emotion runtime. It can reuse existing Python 3.12 packages via
`--system-site-packages`; it does not modify the ASR environment. The scripts pause
when finished; press a key to continue.

For NVIDIA-accelerated transcription, install the ASR runtime libraries:

```powershell
& '.\.venv-transcription\Scripts\python.exe' -m pip install -r local_transcription/requirements-gpu.txt
```

This supplies ASR CUDA 12/cuDNN 9 libraries. Emotion setup uses PyTorch 2.4.1 from
the CUDA 11.8 wheel index in its own environment. A compatible NVIDIA driver is
required. ASR tries CUDA then CPU; emotion uses CUDA when PyTorch reports support.

### 3. Start and use the journal

```powershell
& '.\Start transcription.cmd'
```

Keep the terminal open and visit **http://127.0.0.1:8765** in Chrome or Edge.
Wait for the models to load; ASR may become ready before the emotion worker.

1. Click **Start speaking**, allow microphone access, and speak in English.
2. Watch the live waveform and partial transcript; the character follows estimated tone.
3. Click **Finish**, correct transcription mistakes, and choose your own feeling.
4. Optionally add a note, then **Save on this device** or **Download entry**.
5. Reopen saved entries under **Your entries**. Save before starting another recording.

Press **Ctrl+C** in the terminal to stop. Kaggle and a Hugging Face token are not
needed at runtime once the models have been downloaded.

### Static preview on Vercel

The Vercel configuration serves the journal page and its audio worklet as a
static preview. It does **not** run the FastAPI/WebSocket server or either speech
model, so live recording, transcription, and emotion estimates are unavailable
on that deployment. Keep the Vercel project root at the repository root, use the
**Other** framework preset, and leave the build command and output directory
empty when importing the GitHub repository.

### Vercel web with local inference

Vercel serves the static journal page; transcription and emotion inference stay
on your PC. Set the Vercel project root to the repository root, choose the
**Other** framework preset, and leave the build command and output directory
empty. Import the repository from the Vercel dashboard and deploy; `vercel.json`
routes the site to the journal page. The Vercel upload allowlist contains only
that page, its audio worklet, and the route configuration, so the model files
and datasets stay local. The PC must remain on with both models ready.

For remote access, start the local server with an exact Vercel origin and a
random access token in the same PowerShell session:

```powershell
$bytes = New-Object byte[] 32
$rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
$rng.GetBytes($bytes)
$env:APP_ACCESS_TOKEN = [Convert]::ToBase64String($bytes)
$rng.Dispose()
Write-Output $env:APP_ACCESS_TOKEN
$env:APP_ALLOWED_ORIGINS = 'https://speech-emotion-recognition-murex.vercel.app/'
& '.\Start transcription.cmd'
```

In another terminal, run `ngrok http 8765`. On the Vercel page, open
**Connect to your PC model server**, enter the tunnel's HTTPS URL and the token
shown by `$env:APP_ACCESS_TOKEN`, then connect. Do not put the token in source
code, a Vercel environment variable, or a URL. Allow each exact Vercel origin
you use; do not use `*`. The backend checks both the browser origin and token.
The browser sends microphone audio directly to the PC through the tunnel; Vercel
does not receive model input or run inference. Close the tunnel when finished.

### Full deployment on Hugging Face Spaces

This repository includes a Docker setup for running the page, FastAPI server,
and both models in one Hugging Face Space. Create a **Docker Space**, push this
repository, then select GPU hardware suitable for Whisper Large V3. The image
downloads the pinned faster-whisper Base model during its build and uses separate
Python environments for ASR and emotion inference.

Before building, make sure Git LFS contains the actual
`whisper_ser_deployment/encoder/model.safetensors` file. It is required by the
emotion classifier; the Docker build stops with an explicit error if it is
missing. The Space serves the app on port 7860. Model loading can take time, and
the `/health` endpoint should report both ASR and emotion as ready before use.

### Optional phone testing

For local phone testing, run `ngrok http 8765` in another terminal and open its
**HTTPS** URL. Keep default Host forwarding; the UI uses WSS automatically.
For the Vercel page, follow the authenticated setup above. Stop any PC recording
before starting on another device. Close ngrok when testing ends.

### Troubleshooting

- **Missing emotion weights:** run `git lfs pull`; check for actual files, not pointers.
- **Missing ASR model:** rerun `Setup transcription.cmd`.
- **CUDA/DLL errors:** install the GPU requirements above. For CPU testing, set
  `$env:ASR_DEVICE='cpu'` and `$env:EMOTION_DEVICE='cpu'` before launching.
- **Emotion unavailable:** inspect the terminal, rerun `Setup emotion.cmd`, then
  restart. Large model startup may take time.
- **Microphone unavailable:** allow browser access; phone access requires HTTPS.
- **Connection busy:** only one recording is supported across all devices.
- **Entries missing:** use the same browser profile and origin; there is no sync.

## Verification and ASR evaluation

Run Python checks from the repository folder:

```powershell
& '.\.venv-transcription\Scripts\python.exe' -m unittest discover -s local_transcription -p 'test_*.py'
```

With Node.js installed, check the browser-side logic:

```powershell
node local_transcription/test_journal.cjs
node local_transcription/test_waveform.cjs
node local_transcription/test_mascot.cjs
```

### Windows demo

`Start transcription.cmd` launched the local server with Whisper Base and the
updated emotion model on an RTX 4060 Laptop GPU. In Chrome, the microphone path
displayed a waveform, provisional words, and a tone estimate before **Finish**.
The demo also verified transcript correction, self-reported feeling, local save,
reopening after reload, and JSON export. Chrome used the project's synthetic WAV
as microphone input. [Live demo screenshot](docs/voice-journal-demo.png)

### Streaming ASR results

The Kaggle run replayed 24 held-out English clips from 14 speakers through the app's
Whisper Base transcription engine in CPU INT8 mode. Each clip was replayed in both
conditions at recording speed.

| Condition | Pooled WER | Median first text | Median final delay | Text before replay ended |
|---|---:|---:|---:|---:|
| Clean | **7.14%** (10 edits / 140 words) | 2.95 s | 1.23 s | 11 / 24 |
| 10 dB white noise | **23.57%** (33 edits / 140 words) | 2.94 s | 1.29 s | 12 / 24 |

Noise increased WER by **16.43 percentage points**. First-text timing starts with
the replay and includes the clip's leading silence. Final delay starts at the last
frame. These timings cover buffering and inference on Kaggle and exclude the
browser, microphone, network, and concurrent emotion inference. The
[ASR report](local_transcription/evaluation/REPORT.md) includes p95 timings, word
errors, and the earlier localhost replay with both models active. The
[per-clip records](asr_evaluation/utterances.json) contain the references, hypotheses,
alignments, and timings.

The [remaining project criteria](local_transcription/PROJECT_CRITERIA.md) include
target-user testing and the final report.

## Emotion training and saved model

An eight-class speech emotion recognition project built with a frozen **Whisper Large V3 audio encoder** and a supervised neural classifier. It combines RAVDESS, CREMA-D, TESS, and SAVEE in an **OSEMN** workflow, with speaker-separated evaluation and an offline model export.

The saved Kaggle run achieved **73.16% test accuracy** on **2,902 held-out recordings**, exceeding the project's 70% target on this split. The recordings contain acted expressions from the four included corpora.

## Emotion results

Results below come from [`evaluation.json`](evaluation.json), exported by the [Kaggle notebook](speech-emotion-recognition.ipynb).

| Metric | Saved run |
|---|---:|
| Test accuracy | **73.16%** (2,123 / 2,902 correct) |
| Balanced accuracy / mean class recall | 74.40% |
| Macro F1 | 73.48% |
| Weighted F1 | 72.34% |
| Equal-source mean accuracy | 74.39% |
| Selected head | MLP, checkpoint from epoch 12 |
| Selected-head validation accuracy | 77.59% |
| Offline export check | Passed in a fresh process |

### Performance by dataset

| Dataset | Test recordings | Accuracy | Macro F1 on present classes |
|---|---:|---:|---:|
| RAVDESS | 240 | 77.50% | 76.54% |
| CREMA-D | 1,142 | 75.31% | 75.49% |
| TESS | 1,400 | 70.57% | 64.65% |
| SAVEE | 120 | 74.17% | 74.40% |

![Held-out test confusion matrices: counts and class recall](confusion_matrix.png)

The model predicted surprise for 168 of 442 happy recordings and fear for 112 of 442 angry recordings. Happy had the lowest recall at **38.01%**. Surprise had 91.09% recall and 56.53% precision.

## Emotion labels and data

```text
angry · calm · disgust · fear · happy · neutral · sad · surprise
```

- **RAVDESS:** eight expressions, including calm.
- **CREMA-D:** six filename expression labels; these describe the intended emotion rather than necessarily the listener-rated emotion.
- **TESS:** seven expressions; pleasant surprise (`ps`) is mapped to `surprise`.
- **SAVEE:** seven expressions.

Calm remains separate from neutral and occurs only in RAVDESS. The model therefore needs to be assessed for possible dataset-specific shortcuts. Source names, speaker IDs, and filenames are used for auditing and splitting, never as classifier inputs.

### Data audit and split

The saved audit accepted **12,154 recordings**, removed **1,441 duplicate audio entries**, quarantined **6 entries with conflicting labels**, and rejected **1 audio entry**. Duplicate counts reflect the attached dataset layout, which can include repeated copies.

| Dataset | Training | Validation | Test |
|---|---:|---:|---:|
| RAVDESS | 960 | 239 | 240 |
| CREMA-D | 5,148 | 1,145 | 1,142 |
| TESS | 1,400 | 0 | 1,400 |
| SAVEE | 240 | 120 | 120 |
| **Total** | **7,748** | **1,504** | **2,902** |

All recordings of a source-qualified speaker stay in one partition. The split contains 82 training, 19 validation, and 20 test speaker IDs. Exact decoded-audio hashes are checked for overlap.

**TESS exception:** it has only two speakers, so one is assigned to training and one to test. There is no TESS validation speaker. This avoids speaker overlap but leaves model selection and calibration without direct TESS validation coverage.

The parser explicitly handles the archive irregularities `1040_ITH_SAD_X.wav` in CREMA-D and `OAF_neutral/OA_bite_neutral.wav` in TESS. The latter belongs to speaker OAF, not an additional speaker named OA.

## Method: OSEMN

| Stage | Implementation |
|---|---|
| **Obtain** | Load the four Kaggle sources and parse their labels and speaker identities. |
| **Scrub** | Validate audio, resample consistently, preserve useful speech, audit duplicates, and separate speakers. |
| **Explore** | Inspect development class counts, source imbalance, durations, clipping, and waveforms. |
| **Model** | Extract frozen Whisper representations and compare linear and MLP emotion heads. |
| **iNterpret** | Evaluate fixed model settings on test speakers, report per-source errors, and verify export. |

### Audio preprocessing

1. Decode audio and convert to mono, with a check for stereo phase cancellation.
2. Resample to **16 kHz** with a high-quality resampler and remove DC offset.
3. Reject nonfinite, silent, unreadable, or unsupported-length recordings. Clipping is flagged rather than automatically discarded.
4. Trim boundary silence with a **150 ms margin**, retaining internal pauses.
5. Process the complete recording in windows of at most **30 seconds**; do not discard a fixed opening offset or truncate every recording to 2.5 seconds.
6. Apply Whisper's own **128-bin log-mel frontend**, with waveform normalization disabled.

Right-padding positions are excluded from feature pooling after accounting for the encoder's convolution stride. This does **not** mask padding inside Whisper's attention mechanism. No pitch shifting, time stretching, aggressive denoising, or synthetic oversampling is used in this run.

### Encoder and classification head

```text
Audio → shared preprocessing → frozen Whisper Large V3 encoder
      → mean + standard deviation + four ordered quarter contrasts
      → 7,680 features → training-fitted normalization → emotion head
      → temperature scaling → eight emotion probabilities
```

- **Backbone:** [`openai/whisper-large-v3`](https://huggingface.co/openai/whisper-large-v3), 32 encoder layers and hidden width 1,280.
- **Pinned revision:** `06f233fe06e710322aca913c1bc4249a0d71fce1`.
- **Selected MLP:** 7,680 → 256 → 128 → 8, with LayerNorm, GELU, and dropout.
- **Training:** AdamW, learning rate `3e-4`, weight decay `0.01`, class weighting, label smoothing `0.05`, and gradient clipping.
- **Selection:** validation accuracy, then macro F1; maximum 60 epochs and early stopping after 10 epochs without improvement.
- **Normalization:** fitted on training features only, with a fixed ±8-standard-deviation cap.
- **Calibration** uses a validation-fitted temperature of approximately `1.0828`, preserving the highest-scoring class.

The MLP was selected at 77.59% validation accuracy. The linear head reached 77.39%. See the [training history](docs/kaggle_results/training_history.csv) and [training curves](docs/kaggle_results/training_curves.png).

Whisper was pretrained for transcription, not these emotion labels. This project trains a separate emotion head on frozen audio features. It does not fine-tune the complete backbone or classify generated transcripts.

## Run on Kaggle

1. Upload [`speech-emotion-recognition.ipynb`](speech-emotion-recognition.ipynb) to Kaggle.
2. Attach the four datasets below.
3. Enable **Internet** and a **GPU**, start a fresh session, and run all cells.
4. Download `speech_emotion_recognition_results.zip` from the Output tab after the export check passes.

The notebook uses one GPU for the emotion pipeline, starts with an encoder batch size of four, and reduces it on GPU memory exhaustion. The initial checkpoint download is several GB and full-dataset extraction may take hours. Features are cached under `/kaggle/temp` to support resuming within the same session.

Configured paths:

```python
PATHS = {
    "RAVDESS": "/kaggle/input/ravdess-emotional-speech-audio/",
    "CREMA-D": "/kaggle/input/cremad/AudioWAV/",
    "TESS": "/kaggle/input/toronto-emotional-speech-set-tess/TESS Toronto emotional speech set data/",
    "SAVEE": "/kaggle/input/surrey-audiovisual-expressed-emotion-savee/ALL/",
}
```

The installation cell pins compatible library versions, including Transformers `4.49.0`, Accelerate `1.4.0`, librosa `0.11.0`, and scikit-learn `1.6.1`. It retains Kaggle's installed CUDA/PyTorch build. The exported manifest records the actual runtime package versions and random seed (`42`).

## Files

```text
Speech Emotion Recognition/
├── README.md
├── speech-emotion-recognition.ipynb
├── evaluation.json
├── confusion_matrix.png
├── asr_evaluation/             # Per-clip records from Kaggle
├── docs/kaggle_results/        # Training history and development plots
└── whisper_ser_deployment/    # Encoder, classifier, preprocessing, and inference code
```

The notebook publishes one ZIP containing these results and model files:

| Output | Purpose |
|---|---|
| `whisper_ser_deployment/` | Evaluated emotion model weights, frontend, normalization, inference module, metadata, requirements, and data audit. |
| `evaluation.json` | Emotion metrics and class report, plus streaming ASR WER, responsiveness, and example errors for clean and noisy speech. |
| `confusion_matrix.png` | Test counts and class recall. |
| `asr_evaluation/` | Per-clip references, hypotheses, and timings in JSON and CSV, with word-level alignments in JSON. |
| `training_history.csv` and development/training plots | Emotion training history and development-set diagnostics. |

The model at `whisper_ser_deployment/` uses the saved run's weights, normalization, and calibration. Git LFS stores the weights. The project predictor supports both file input and in-memory microphone audio for the voice journal.

## Use the exported model

Install [Git LFS](https://git-lfs.com/) before cloning so the model files are downloaded rather than left as small pointer files:

```bash
git lfs install
git clone https://github.com/geraldadli/speech-emotion-recognition.git
cd speech-emotion-recognition
git lfs pull
```

The encoder weights are approximately 1.27 GB. To use a fresh Kaggle export, extract `whisper_ser_deployment/` from the results ZIP next to your application. Install the bundle's requirements in a dedicated environment, using the PyTorch build appropriate to your CPU or GPU:

```bash
python -m pip install -r whisper_ser_deployment/requirements.txt
```

```python
import sys

sys.path.insert(0, "whisper_ser_deployment")
from predict import EmotionPredictor

predictor = EmotionPredictor("whisper_ser_deployment", device="cpu")  # or "cuda:0"
result = predictor.predict("recording.wav")

print(result["emotion"])
print(result["confidence"])
print(result["probabilities"])
```

Command-line inference:

```bash
python whisper_ser_deployment/predict.py --bundle whisper_ser_deployment --audio recording.wav --device cpu
```

Reuse a predictor instance for multiple recordings. After the bundle and dependencies are installed, inference loads local encoder weights and requires no Hugging Face download. GPU extraction uses FP16 and CPU inference uses FP32, so small numerical differences are possible.

The bundle stores encoder and classifier weights as **Safetensors** and normalization as **NPZ**. It excludes the transcription decoder, optimizer state, alternative checkpoints, raw recordings, and large feature caches. The exported head is the exact evaluated training-speaker model; it is not retrained on test data afterward.

## Limitations and next steps

- The evaluation uses acted expressions and known corpora. New speakers, microphones, languages, spontaneous speech, and unseen domains require separate evaluation.
- Scripted sentences can recur across partitions. The split measures speaker separation, not unseen-text generalization.
- TESS has no validation speaker; calm appears only in RAVDESS. Dataset differences can become shortcuts.
- Speaker aliases across corpora and overlap with Whisper pretraining data were not independently verified. Exact hashes do not detect every altered duplicate.
- Temperature calibration reuses validation data used for model selection. Its confidence values are approximate and do not detect unknown emotions or non-speech.
- Happy/surprise and angry/fear confusion remain priorities. Future improvements should be compared on the fixed split, with a new external set reserved for deployment claims.

## References and source terms

- [Whisper Large V3 model card](https://huggingface.co/openai/whisper-large-v3)
- [Transformers Whisper implementation used by the notebook](https://github.com/huggingface/transformers/blob/v4.49.0/src/transformers/models/whisper/modeling_whisper.py)
- [RAVDESS](https://zenodo.org/records/1188976)
- [CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D)
- [TESS](https://doi.org/10.5683/SP2/E8H2MF)
- [SAVEE](https://kahlan.eps.surrey.ac.uk/savee/)

## License

The original project code, notebook code, and documentation are licensed under the [MIT License](LICENSE). Copyright (c) 2026 Gerald Adli.

This license does not relicense the source datasets, pretrained Whisper checkpoint, third-party dependencies, or trained model artifacts. Their applicable terms remain separate; see the source references above. The code license alone does not establish unrestricted commercial rights to the trained model.
