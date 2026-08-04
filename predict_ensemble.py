import argparse
import subprocess
import sys
import re
import json
from pathlib import Path

# --- helpers ---------------------------------------------------------------

def run_cmd(cmd):
    """Run a python script and return combined stdout as a string."""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    out_lines = []
    for line in proc.stdout:
        out_lines.append(line.rstrip())
    proc.wait()
    return proc.returncode, "\n".join(out_lines)

_NUM_RE = re.compile(r"[-+]?\d*\.\d+|\d+")

def parse_window_probs(output_text):
    """
    Find a line like: window_probs= [0.0162, 0.0324, ...]
    and return a list of floats.
    """
    for line in output_text.splitlines():
        if "window_probs=" in line.replace(" ", ""):
            # extract everything inside brackets
            try:
                start = line.index("[")
                end   = line.index("]", start)
                inside = line[start+1:end]
                # robust parse of floats
                vals = [float(x) for x in _NUM_RE.findall(inside)]
                return vals
            except Exception:
                pass
    return []

# --- decision logic --------------------------------------------------------

def decide(face_probs, center_probs, rule='any_topk', k=5):
    def safe_max(xs): return max(xs) if xs else 0.0
    def safe_mean(xs): return sum(xs)/len(xs) if xs else 0.0
    if rule == 'mean':
        score = max(safe_mean(face_probs), safe_mean(center_probs))
    elif rule == 'max':
        score = max(safe_max(face_probs), safe_max(center_probs))
    elif rule == 'topk':
        kk = max(1, k)
        f_top = sorted(face_probs)[-kk:] if face_probs else []
        c_top = sorted(center_probs)[-kk:] if center_probs else []
        f_score = safe_mean(f_top)
        c_score = safe_mean(c_top)
        score = max(f_score, c_score)
    else:  # any_topk
        kk = max(1, k)
        f_top = sorted(face_probs)[-kk:] if face_probs else []
        c_top = sorted(center_probs)[-kk:] if center_probs else []
        score = max(f_top[-1] if f_top else 0.0, c_top[-1] if c_top else 0.0)
    return float(score)

# --- CLI -------------------------------------------------------------------

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', required=True)
    ap.add_argument('--video', required=True)

    # windowing / crops
    ap.add_argument('--frames', type=int, default=16)
    ap.add_argument('--stride', type=int, default=8)
    ap.add_argument('--size', type=int, default=160)

    # face-crop tuner (used by predict_vote3.py)
    ap.add_argument('--min_face', type=int, default=80)
    ap.add_argument('--margin', type=float, default=0.25)

    # high-level mode (we just pass through; not all scripts need it)
    ap.add_argument('--mode', type=str, default='balanced', choices=['safe','balanced','sensitive'])

    # ensemble decision
    ap.add_argument('--rule', type=str, default='any_topk', choices=['mean','max','topk','any_topk'])
    ap.add_argument('--k', type=int, default=5)
    ap.add_argument('--threshold', type=float, default=0.45)
    return ap.parse_args()

def main():
    args = parse_args()

    root = Path(__file__).resolve().parent

    vote2 = str((root / "predict_vote2.py").resolve())   # center crop path
    vote3 = str((root / "predict_vote3.py").resolve())   # face crop path

    # --- FACE stream (predict_vote3.py) ---
    face_cmd = [
        sys.executable, vote3,
        "--weights", args.weights,
        "--video", args.video,
        "--frames", str(args.frames),
        "--stride", str(args.stride),
        "--size", str(args.size),
        "--min_face", str(args.min_face),
        "--margin", str(args.margin)
    ]
    rc_f, out_f = run_cmd(face_cmd)
    face_probs = parse_window_probs(out_f)

    # --- CENTER stream (predict_vote2.py) ---
    center_cmd = [
        sys.executable, vote2,
        "--weights", args.weights,
        "--video", args.video,
        "--frames", str(args.frames),
        "--stride", str(args.stride),
        "--size", str(args.size),
        "--vote", "max",           # we only need per-window probs; this script prints them
        "--threshold", "0.5"
    ]
    rc_c, out_c = run_cmd(center_cmd)
    center_probs = parse_window_probs(out_c)

    # --- Decision ---
    score = decide(face_probs, center_probs, rule=args.rule, k=args.k)
    pred = "FAKE" if score >= args.threshold else "REAL"

    windows = max(len(face_probs), len(center_probs))
    f_top5 = sorted(face_probs)[-5:][::-1] if face_probs else []
    c_top5 = sorted(center_probs)[-5:][::-1] if center_probs else []
    f_mean = sum(face_probs)/len(face_probs) if face_probs else 0.0
    c_mean = sum(center_probs)/len(center_probs) if center_probs else 0.0

    print(f"windows={windows} pred={pred} score={score:.4f}")
    print(f"face_top5= {f_top5}")
    print(f"center_top5= {c_top5}")
    print(f"face_mean= {f_mean:.4f} center_mean= {c_mean:.4f}")
    # Keep the raw outputs for debugging (optional):
    # print("--- FACE RAW ---\n" + out_f + "\n--- CENTER RAW ---\n" + out_c)

if __name__ == "__main__":
    main()
