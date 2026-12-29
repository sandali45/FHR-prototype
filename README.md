# FHR_I — Flask / HTML / CSS / JavaScript version

This version does **not use Streamlit**.

The frontend is normal HTML + CSS + JavaScript, so the layout can closely reproduce the supplied reference rather than being constrained by Streamlit widgets.

## Pages

- Login
- Input
- Analysis Dashboard
- Report
- Audit Log

## Default login

Examiner:

```text
Dr. Mathew
```

Password:

```text
FHR@2026
```

Also configured:

```text
Dr. A. Perera
```

with the same demonstration password.

## Add the trained model

Copy:

```text
best_forensic_htr_adaptive_model_v3.pth
```

to:

```text
model/checkpoints/
```

The application automatically prefers the best checkpoint.

## Recommended Windows setup

Use Python 3.11.

From the project folder:

```powershell
py -3.11 --version
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
python verify_model.py
python app.py
```

Then open:

```text
http://127.0.0.1:5000
```

## Every later run

```powershell
.\.venv\Scripts\Activate.ps1
python app.py
```

## Design

The UI uses the exact blue/white direction from the supplied reference and the supplied PNG icons.

Because it is standard HTML/CSS, you can edit exact sizing, padding, typography, colors, buttons and layout in:

```text
static/css/style.css
```

rather than fighting Streamlit styling.

## Project structure

```text
FHR_I_WEB/
├── app.py
├── requirements.txt
├── verify_model.py
├── setup_windows.bat
├── run_app.bat
├── README.md
├── config/
│   └── users.json
├── data/
│   ├── audit_log.csv
│   ├── uploads/
│   └── results/
├── model/
│   ├── model.py
│   ├── inference.py
│   └── checkpoints/
├── utils/
│   ├── auth.py
│   ├── audit.py
│   ├── preprocessing.py
│   └── reporting.py
├── templates/
│   ├── base.html
│   ├── login.html
│   ├── input.html
│   ├── dashboard.html
│   ├── report.html
│   └── audit.html
└── static/
    ├── css/style.css
    ├── js/app.js
    └── assets/
```
