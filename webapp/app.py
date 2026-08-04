import os, subprocess, uuid, pathlib, json
from flask import Flask, render_template, request, redirect, url_for, flash, send_from_directory

BASE_DIR   = pathlib.Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"
UPLOAD_DIR.mkdir(exist_ok=True, parents=True)
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

# Paths relative to project root
WEIGHTS_PATH   = str((BASE_DIR.parent / "checkpoints" / "resnext_lstm_ft24_ep10.pt").resolve())
PRED_SCRIPT    = str((BASE_DIR.parent / "predict_ensemble.py").resolve())
GRADCAM_SCRIPT = str((BASE_DIR.parent / "gradcam_video.py").resolve())

DEFAULTS = dict(
    frames=24,
    stride=8,
    size=160,
    min_face=100,
    margin=0.15,
    mode="balanced"
)

ALLOWED_EXT = {".mp4"}  # your request: mp4 only

app = Flask(__name__)
app.secret_key = "change-this-secret"

def allowed_file(fname: str) -> bool:
    return pathlib.Path(fname).suffix.lower() in ALLOWED_EXT

def run_cmd(cmd_list):
    proc = subprocess.Popen(cmd_list, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    out_lines = []
    for line in proc.stdout:
        out_lines.append(line.rstrip())
    proc.wait()
    return proc.returncode, "\n".join(out_lines)

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file = request.files.get("video")
        if not file or file.filename.strip() == "":
            flash("Please select a video file (.mp4).", "error")
            return redirect(url_for("index"))

        if not allowed_file(file.filename):
            flash("Unsupported file type. Upload .mp4 only.", "error")
            return redirect(url_for("index"))

        frames  = int(request.form.get("frames", DEFAULTS["frames"]))
        stride  = int(request.form.get("stride", DEFAULTS["stride"]))
        size    = int(request.form.get("size", DEFAULTS["size"]))
        min_face= int(request.form.get("min_face", DEFAULTS["min_face"]))
        margin  = float(request.form.get("margin", DEFAULTS["margin"]))
        mode    = request.form.get("mode", DEFAULTS["mode"])
        do_gradcam = request.form.get("gradcam") == "on"

        uid = uuid.uuid4().hex[:8]
        ext = pathlib.Path(file.filename).suffix.lower()
        safe_name = f"video_{uid}{ext}"
        save_path = UPLOAD_DIR / safe_name
        file.save(str(save_path))

        # run predictor
        cmd = [
            "python", PRED_SCRIPT,
            "--weights", WEIGHTS_PATH,
            "--video", str(save_path),
            "--frames", str(frames),
            "--stride", str(stride),
            "--size", str(size),
            "--min_face", str(min_face),
            "--margin", str(margin),
            "--mode", mode
        ]
        rc, output = run_cmd(cmd)

        pred, score = "UNKNOWN", "NA"
        for line in output.splitlines()[::-1]:
            if "pred=" in line and "score=" in line:
                try:
                    parts = line.strip().split()
                    for p in parts:
                        if p.startswith("pred="):
                            pred = p.split("=")[1]
                        if p.startswith("score="):
                            score = p.split("=")[1]
                except:
                    pass
                break

        gradcam_rel = None
        gradcam_expl_str = None
        if do_gradcam:
            gc_dir = OUTPUT_DIR / f"gradcam_{uid}"
            gc_dir.mkdir(exist_ok=True, parents=True)
            gc_cmd = [
                "python", GRADCAM_SCRIPT,
                "--weights", WEIGHTS_PATH,
                "--video", str(save_path),
                "--frames", str(frames),
                "--size", str(size),
                "--outdir", str(gc_dir),
                "--fps", "8"
            ]
            rc2, out2 = run_cmd(gc_cmd)

            cam_mp4  = gc_dir / "gradcam_output.mp4"
            cam_json = gc_dir / "explanation.json"
            if cam_mp4.exists():
                gradcam_rel = f"/outputs/{cam_mp4.relative_to(OUTPUT_DIR).as_posix()}?u={uid}"
            if cam_json.exists():
                gradcam_expl_str = cam_json.read_text(encoding="utf-8")

        return render_template(
            "result.html",
            filename=safe_name,
            pred=pred, score=score,
            raw_output=output,
            gradcam_url=gradcam_rel,
            gradcam_expl=gradcam_expl_str,
            defaults=DEFAULTS
        )

    return render_template("index.html", defaults=DEFAULTS)

@app.route("/uploads/<path:fname>")
def uploaded(fname):
    return send_from_directory(UPLOAD_DIR, fname, as_attachment=False)

@app.route("/outputs/<path:fname>")
def outputs(fname):
    return send_from_directory(OUTPUT_DIR, fname, as_attachment=False)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
