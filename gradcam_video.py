"""
Grad-CAM video generator for ResNeXt50 + LSTM deepfake detector.

- Supports binary single-logit or 2-logit heads
- Produces browser-friendly H.264 MP4 (yuv420p)
- Writes explanation.json used by the UI
"""

import os, json, math, tempfile, subprocess, argparse, pathlib
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms as T

# ---- import your model ----
from model_resnext_lstm import ResNeXt50_LSTM


# ---------------- utils ----------------
def ensure_dir(p: pathlib.Path):
    p.mkdir(parents=True, exist_ok=True)

def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-float(x)))


# ---------------- data ----------------
def read_video_frames(path, max_frames, size):
    cap = cv2.VideoCapture(str(path))
    frames = []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, total // max_frames) if total > 0 else 1

    idx = 0
    taken = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if idx % step == 0 and taken < max_frames:
            ok, frame = cap.retrieve()
            if not ok:
                break
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (size, size), interpolation=cv2.INTER_AREA)
            frames.append(frame)
            taken += 1
        idx += 1
    cap.release()

    if len(frames) == 0:
        raise RuntimeError("Could not decode video or zero frames.")

    while len(frames) < max_frames:
        frames.append(frames[-1].copy())
    return frames[:max_frames]


# ---------------- model / gradcam ----------------
def build_model(weights, device):
    model = ResNeXt50_LSTM()  # ctor without num_classes (as in your project)
    ck = torch.load(str(weights), map_location="cpu")
    state = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    model.load_state_dict(state, strict=False)
    model.eval().to(device)
    return model

def backbone_from_model(model):
    if hasattr(model, "backbone"):
        return model.backbone
    raise RuntimeError("Model must expose .backbone for Grad-CAM.")

class BackboneHook:
    def __init__(self, module):
        self.fwd = None
        self.grad = None
        self.h1 = module.register_forward_hook(self._save_fwd)
        self.h2 = module.register_full_backward_hook(self._save_bwd)

    def _save_fwd(self, m, inp, out):
        self.fwd = out.detach()

    def _save_bwd(self, m, ginp, gout):
        self.grad = gout[0].detach()

    def close(self):
        self.h1.remove(); self.h2.remove()

def gradcam_map(fmap, gmap):
    # weights: GAP over spatial dims of grads
    weights = gmap.mean(dim=(2,3), keepdim=True)  # (1,C,1,1)
    cam = (weights * fmap).sum(dim=1, keepdim=True)  # (1,1,H,W)
    cam = torch.relu(cam)
    cam = cam / (cam.max() + 1e-8)
    return cam[0,0].cpu().numpy()

def colorize_cam(rgb, cam, alpha=0.45):
    heat = cv2.applyColorMap(np.uint8(cam*255), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    out  = (1-alpha)*rgb + alpha*heat
    return np.clip(out,0,255).astype(np.uint8)

def quadrant_scores(cam):
    h, w = cam.shape
    h2, w2 = h//2, w//2
    ul = cam[:h2, :w2].mean()
    ur = cam[:h2, w2:].mean()
    ll = cam[h2:, :w2].mean()
    lr = cam[h2:, w2:].mean()
    return dict(upper_left=float(ul), upper_right=float(ur),
                lower_left=float(ll), lower_right=float(lr))


# ---------------- main ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--frames", type=int, default=24)
    ap.add_argument("--size",   type=int, default=160)
    ap.add_argument("--outdir", type=str, default="webapp/outputs")
    ap.add_argument("--fps",    type=int, default=8)
    args = ap.parse_args()

    outdir = pathlib.Path(args.outdir).resolve()
    ensure_dir(outdir)
    weights = pathlib.Path(args.weights).resolve()
    video   = pathlib.Path(args.video).resolve()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Loading model: {weights}")

    model = build_model(weights, device)
    bb = backbone_from_model(model)

    # find last conv layer in backbone
    last_conv = None
    for _, m in bb.named_modules():
        if isinstance(m, torch.nn.Conv2d):
            last_conv = m
    if last_conv is None:
        raise RuntimeError("Could not find a Conv2d layer in backbone for CAM.")
    hook = BackboneHook(last_conv)

    frames = read_video_frames(video, args.frames, args.size)

    tx = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])

    clip = torch.stack([tx(fr) for fr in frames], dim=0)  # (T,3,H,W)
    clip = clip.unsqueeze(0).to(device)  # (1,T,3,H,W)

    # >>> DO NOT DISABLE GRAD HERE (fix for your error)
    logits = model(clip)  # keep graph so we can backprop for CAM
    out_shape = tuple(logits.shape)
    print(f"[INFO] Probe model output shape: {out_shape}")

    if out_shape[-1] == 1:  # single logit -> sigmoid
        fake_prob = sigmoid(logits.flatten()[0].item())
        loss = logits.flatten()[0]           # backprop through the actual logit
    elif out_shape[-1] >= 2:
        probs = F.softmax(logits, dim=-1)
        fake_prob = float(probs[0,1].item())
        loss = logits[0,1]                   # backprop wrt FAKE class
    else:
        raise RuntimeError("Unsupported output shape from model.")

    pred_label = "FAKE" if fake_prob >= 0.5 else "REAL"

    # backprop to populate hook.grad
    model.zero_grad(set_to_none=True)
    loss.backward(retain_graph=True)

    cams_resized = []
    for fr in frames:
        # fresh forward through backbone to get fmap; grad weights remain from backward above
        x = tx(fr).unsqueeze(0).to(device)  # (1,3,H,W)
        _ = bb(x)                           # updates hook.fwd
        if hook.fwd is None or hook.grad is None:
            cam = np.zeros((fr.shape[0], fr.shape[1]), dtype=np.float32)
        else:
            fmap = hook.fwd
            gmap = hook.grad                # from the earlier backward call
            cam = gradcam_map(fmap, gmap)
            cam = cv2.resize(cam, (fr.shape[1], fr.shape[0]), interpolation=cv2.INTER_LINEAR)

        alpha = 0.35 + 0.35*fake_prob       # stronger overlay if more fake-like
        overlay = colorize_cam(fr.astype(np.uint8), cam, alpha=alpha)
        cams_resized.append(overlay)

    hook.close()

    # region dominance
    mean_cam_rgb = np.mean([cv2.cvtColor(c, cv2.COLOR_RGB2BGR) for c in cams_resized], axis=0)
    gray_energy = cv2.cvtColor(mean_cam_rgb.astype(np.uint8), cv2.COLOR_BGR2GRAY)/255.0
    regs = quadrant_scores(gray_energy)

    # per-frame energy (variance of heat)
    frame_energy = []
    for ov in cams_resized:
        g = cv2.cvtColor(ov, cv2.COLOR_RGB2GRAY)
        frame_energy.append(float(np.var(g)))
    top_idx = np.argsort(frame_energy)[-8:][::-1]
    top_idx_list = [int(i+1) for i in top_idx.tolist()]

    def reason_text():
        ul, ur, ll, lr = regs["upper_left"], regs["upper_right"], regs["lower_left"], regs["lower_right"]
        upper = (ul+ur)/2.0
        lower = (ll+lr)/2.0
        right = (ur+lr)/2.0
        left  = (ul+ll)/2.0

        dom_val = max(ul,ur,ll,lr)
        dom = []
        if ul == dom_val: dom.append("upper-left")
        if ur == dom_val: dom.append("upper-right")
        if ll == dom_val: dom.append("lower-left")
        if lr == dom_val: dom.append("lower-right")

        if pred_label == "FAKE":
            pieces = ["High attention over " + ", ".join(dom) + "."]
            if lower > upper + 0.03:
                pieces.append("Mouth/jaw region dominates — lip-sync or blending artifacts likely.")
            if right > left + 0.03:
                pieces.append("Right-side boundary draws attention — possible splice/lighting inconsistency.")
            if dom_val > 0.55:
                pieces.append("Strong localized hotspots typical of manipulation seams.")
            return " ".join(pieces)
        else:
            pieces = ["Attention is evenly distributed with no sharp hotspots."]
            if upper >= lower:
                pieces.append("Eyes/forehead are typical focus without boundary spikes.")
            else:
                pieces.append("Lower-face attention remains smooth without artifact peaks.")
            return " ".join(pieces)

    # write intermediate MP4, then transcode to H.264 for web playback
    tmp_dir = tempfile.mkdtemp()
    raw_path = pathlib.Path(tmp_dir) / "tmp_cam.mp4"
    h, w, _ = cams_resized[0].shape
    vw = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w,h))
    for fr in cams_resized:
        bgr = cv2.cvtColor(fr, cv2.COLOR_RGB2BGR)
        vw.write(bgr)
    vw.release()

    final_mp4 = pathlib.Path(args.outdir) / "gradcam_output.mp4"
    cmd = [
        "ffmpeg","-y","-i",str(raw_path),
        "-vcodec","libx264","-pix_fmt","yuv420p","-movflags","+faststart",
        "-preset","veryfast","-crf","23",
        str(final_mp4)
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)

    explanation = {
        "pred": pred_label,
        "fake_prob": float(fake_prob),
        "frames_used": int(len(frames)),
        "region_scores": regs,
        "top_frames": top_idx_list,
        "reason": reason_text()
    }
    with open(pathlib.Path(args.outdir) / "explanation.json", "w", encoding="utf-8") as f:
        json.dump(explanation, f, indent=2)

    print(f"[PRED] {pred_label} (fake_prob={fake_prob:.4f})")
    print(f"[OK] Grad-CAM MP4 -> {final_mp4}")
    print(f"[OK] Explanation  -> {pathlib.Path(args.outdir) / 'explanation.json'}")


if __name__ == "__main__":
    main()
