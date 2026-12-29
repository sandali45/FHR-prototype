# Forensic Handwritten Text Recognition (FHR) Prototype

A review-support web application that transcribes handwritten lines and shows the examiner where the model focused.

Final-year research project, BSc (Hons) Computer Science, NSBM Green University, Sri Lanka (October 2026)

**Author:** Imalsha Sandali Nayanathara Madawala Gedara
**Supervisor:** Ms. Hirushi Dilpriya

## FHR prototype

A Flask web application for human-reviewed transcription:

- Examiner login and Case ID entry
- Handwriting image upload
- Spatial-attention heatmap
- Recognized text, confidence indicator and Top-3 predictions
- Examiner observations
- PDF / PNG report export
- Audit log

## Workflow

Login → Input → Analysis → Report → Audit Log

## Built with

Python, PyTorch, Flask, OpenCV, PIL, ReportLab, HTML/CSS/JavaScript, with CSV/JSON storage for audit history and user settings.

## V3 recognition model

- Four convolutional blocks (32 → 64 → 128 → 256 channels), with spatial attention in the first two
- Two-layer BiLSTM (256 hidden units per direction), packed sequence processing
- CTC loss normalized by target length, prefix beam search decoding
- 80 output classes including the CTC blank
- Input height 64, maximum width 1600
- 40 epochs (best: 38), batch size 8, learning rate 0.0003, seed 42

The model applies the Adaptive Data Prioritization Framework (spatial attention, per-sample loss weighting and phase-aware adaptation) to line-level recognition.

## Recognition results (IAM-line)

| Version | Validation CER | Validation WER |
|---|---|---|
| V1 | 95.95% | 98.12% |
| V2 | 95.95% | 98.22% |
| **V3** | **6.58%** | **23.75%** |

**V3 independent test:** 10.11% CER, 31.46% WER

## Dataset

IAM-line (`Teklia/IAM-line` on Hugging Face): 6,482 training, 976 validation and 2,915 test lines. The dataset is not included; please follow the provider's terms of use.

## Getting started

> Update the file names below to match this repository.

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>

python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

pip install -r requirements.txt
python app.py
```

Place your trained V3 checkpoint where the application expects it. It can run locally without a GPU for prototype use.

## Limitations

- Reported error rates are for single lines; full-page segmentation was not independently evaluated.
- IAM-line is not real forensic case data.
- Confidence scores are uncalibrated, and attention maps are not causal explanations.
- No formal security assessment or examiner usability study.

## Responsible use

This is an academic research prototype for **decision support only**. It does not perform writer identification, signature verification or authorship attribution, and it must not replace a qualified forensic examiner.

