from __future__ import annotations

import io
import secrets
from datetime import datetime
from pathlib import Path

from flask import (
    Flask,
    flash,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)
from PIL import Image

from model.inference import ForensicHTRRecognizer
from utils.audit import load_audit_log, log_event
from utils.auth import examiner_names, verify_login
from utils.reporting import build_pdf_report, build_png_report


ROOT = Path(__file__).resolve().parent
CHECKPOINT_DIR = ROOT / "model" / "checkpoints"
BEST_MODEL = CHECKPOINT_DIR / "best_forensic_htr_adaptive_model_v3.pth"
LATEST_MODEL = CHECKPOINT_DIR / "latest_forensic_htr_adaptive_model_v3.pth"

UPLOAD_DIR = ROOT / "data" / "uploads"
RESULT_DIR = ROOT / "data" / "results"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
app.secret_key = secrets.token_hex(32)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024

_recognizer = None


def checkpoint_path():
    if BEST_MODEL.exists():
        return BEST_MODEL

    if LATEST_MODEL.exists():
        return LATEST_MODEL

    raise FileNotFoundError(
        "No V3 checkpoint found. Copy "
        "best_forensic_htr_adaptive_model_v3.pth into model/checkpoints/."
    )


def recognizer():
    global _recognizer

    if _recognizer is None:
        _recognizer = ForensicHTRRecognizer(
            checkpoint_path()
        )

    return _recognizer


def require_login():
    return bool(session.get("examiner"))


def current_case():
    return session.get("case")


def image_url(path_string):
    return url_for(
        "result_file",
        filename=Path(path_string).name,
    )


@app.context_processor
def inject_globals():
    return {
        "examiner_name": session.get("examiner"),
        "current_case": current_case(),
    }


@app.route("/", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        examiner = request.form.get("examiner", "").strip()
        password = request.form.get("password", "")

        if verify_login(examiner, password):
            session.clear()
            session["examiner"] = examiner

            log_event(
                "-",
                examiner,
                "Login",
                "Completed",
            )

            return redirect(
                url_for("input_page")
            )

        log_event(
            "-",
            examiner or "-",
            "Login",
            "Failed",
        )

        flash(
            "Invalid examiner name or passphrase.",
            "error",
        )

    return render_template(
        "login.html",
        examiners=examiner_names(),
    )


@app.route("/logout")
def logout():
    examiner = session.get("examiner", "-")

    if examiner:
        log_event(
            "-",
            examiner,
            "Logout",
            "Completed",
        )

    session.clear()

    return redirect(
        url_for("login")
    )


@app.route("/input")
def input_page():
    if not require_login():
        return redirect(
            url_for("login")
        )

    return render_template(
        "input.html",
        active_page="input",
    )


@app.route("/recognize", methods=["POST"])
def recognize():
    if not require_login():
        return redirect(
            url_for("login")
        )

    case_id = request.form.get("case_id", "").strip()
    uploaded = request.files.get("image")

    if not case_id:
        flash("Case ID is required.", "error")
        return redirect(url_for("input_page"))

    if uploaded is None or uploaded.filename == "":
        flash("Please upload a handwriting image.", "error")
        return redirect(url_for("input_page"))

    suffix = Path(uploaded.filename).suffix.lower()

    if suffix not in {
        ".png",
        ".jpg",
        ".jpeg",
        ".tif",
        ".tiff",
        ".bmp",
    }:
        flash("Unsupported image format.", "error")
        return redirect(url_for("input_page"))

    safe_case = "".join(
        char
        for char in case_id
        if char.isalnum() or char in {"-", "_"}
    )

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    original_path = (
        UPLOAD_DIR
        / f"{safe_case}_{stamp}_original{suffix}"
    )

    uploaded.save(original_path)

    try:
        image = Image.open(original_path).convert("RGB")
        result = recognizer().recognize(image)

        preprocessed_path = (
            RESULT_DIR
            / f"{safe_case}_{stamp}_preprocessed.png"
        )

        attention_path = (
            RESULT_DIR
            / f"{safe_case}_{stamp}_attention.png"
        )

        result.preprocessed_image.save(preprocessed_path)
        result.attention_overlay.save(attention_path)

        case = {
            "case_id": case_id,
            "examiner": session["examiner"],
            "datetime": datetime.now().strftime(
                "%b %d, %Y  %I:%M %p"
            ),
            "file_name": uploaded.filename,
            "original_path": str(original_path),
            "preprocessed_path": str(preprocessed_path),
            "attention_path": str(attention_path),
            "recognized_text": result.recognized_text,
            "confidence": float(result.confidence),
            "review_status": result.review_status,
            "model_name": result.model_name,
            "checkpoint_name": result.checkpoint_name,
            "candidates": [
                {
                    "text": candidate.text,
                    "score": float(candidate.score),
                }
                for candidate in result.candidates[:3]
            ],
            "observations": "",
        }

        session["case"] = case

        log_event(
            case_id,
            session["examiner"],
            "Recognition Completed",
            "Completed",
            result.confidence,
        )

        return redirect(
            url_for("dashboard")
        )

    except Exception as exc:
        log_event(
            case_id,
            session["examiner"],
            "Recognition",
            "Failed",
        )

        flash(
            f"Recognition failed: {exc}",
            "error",
        )

        return redirect(
            url_for("input_page")
        )


@app.route("/dashboard")
def dashboard():
    if not require_login():
        return redirect(
            url_for("login")
        )

    case = current_case()

    if not case:
        flash(
            "Run recognition from Input first.",
            "info",
        )
        return redirect(
            url_for("input_page")
        )

    return render_template(
        "dashboard.html",
        active_page="dashboard",
        case=case,
        original_url=image_url(
            case["original_path"]
        ),
        preprocessed_url=image_url(
            case["preprocessed_path"]
        ),
        attention_url=image_url(
            case["attention_path"]
        ),
    )


@app.route("/report", methods=["GET", "POST"])
def report():
    if not require_login():
        return redirect(
            url_for("login")
        )

    case = current_case()

    if not case:
        flash(
            "Run recognition from Input first.",
            "info",
        )
        return redirect(
            url_for("input_page")
        )

    if request.method == "POST":
        case["observations"] = request.form.get(
            "observations",
            "",
        ).strip()

        session["case"] = case

        flash(
            "Examiner observations saved.",
            "success",
        )

    return render_template(
        "report.html",
        active_page="report",
        case=case,
    )


def _rebuild_result(case):
    attention = Image.open(
        case["attention_path"]
    ).convert("RGB")

    class Candidate:
        pass

    class Result:
        pass

    result = Result()
    result.recognized_text = case["recognized_text"]
    result.confidence = case["confidence"]
    result.review_status = case["review_status"]
    result.model_name = case["model_name"]
    result.checkpoint_name = case["checkpoint_name"]
    result.attention_overlay = attention
    result.candidates = []

    for item in case["candidates"]:
        candidate = Candidate()
        candidate.text = item["text"]
        candidate.score = item["score"]
        result.candidates.append(candidate)

    return result


@app.route("/report/pdf")
def report_pdf():
    if not require_login():
        return redirect(
            url_for("login")
        )

    case = current_case()

    if not case:
        return redirect(
            url_for("input_page")
        )

    original = Image.open(
        case["original_path"]
    ).convert("RGB")

    result = _rebuild_result(case)

    pdf_bytes = build_pdf_report(
        case=case,
        result=result,
        observations=case.get(
            "observations",
            "",
        ),
        original_image=original,
    )

    log_event(
        case["case_id"],
        session["examiner"],
        "Report Exported (PDF)",
        "Completed",
        case["confidence"],
    )

    return send_file(
        io.BytesIO(pdf_bytes),
        mimetype="application/pdf",
        as_attachment=True,
        download_name=(
            f"{case['case_id']}"
            "_FHR_I_report.pdf"
        ),
    )


@app.route("/report/png")
def report_png():
    if not require_login():
        return redirect(
            url_for("login")
        )

    case = current_case()

    if not case:
        return redirect(
            url_for("input_page")
        )

    original = Image.open(
        case["original_path"]
    ).convert("RGB")

    result = _rebuild_result(case)

    png_bytes = build_png_report(
        case=case,
        result=result,
        observations=case.get(
            "observations",
            "",
        ),
        original_image=original,
    )

    log_event(
        case["case_id"],
        session["examiner"],
        "Report Exported (PNG)",
        "Completed",
        case["confidence"],
    )

    return send_file(
        io.BytesIO(png_bytes),
        mimetype="image/png",
        as_attachment=True,
        download_name=(
            f"{case['case_id']}"
            "_FHR_I_report.png"
        ),
    )


@app.route("/audit")
def audit():
    if not require_login():
        return redirect(
            url_for("login")
        )

    status = request.args.get("status", "All")
    rows = load_audit_log()

    if status != "All":
        rows = [
            row
            for row in rows
            if row.get("status") == status
        ]

    statuses = sorted(
        {
            row.get("status", "")
            for row in load_audit_log()
            if row.get("status")
        }
    )

    return render_template(
        "audit.html",
        active_page="audit",
        rows=rows,
        status=status,
        statuses=statuses,
    )


@app.route("/files/<path:filename>")
def result_file(filename):
    candidates = [
        UPLOAD_DIR / filename,
        RESULT_DIR / filename,
    ]

    for candidate in candidates:
        if candidate.exists():
            return send_file(candidate)

    return "File not found", 404


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
    )
