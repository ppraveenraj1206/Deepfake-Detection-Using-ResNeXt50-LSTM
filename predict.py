# predict.py
import argparse, torch, cv2, numpy as np
import torchvision.transforms as T
from PIL import Image
from model_resnext_lstm import ResNeXt50_LSTM

def read_video(vpath):
    cap = cv2.VideoCapture(vpath)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok: break
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames

def sample_clip(frames, Tn):
    idxs = np.linspace(0, len(frames)-1, Tn).round().astype(int).tolist()
    return [frames[i] for i in idxs]

def preprocess(frames, size):
    tx = T.Compose([
        T.Resize((size,size)),
        T.ToTensor(),
        T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    ten = torch.stack([tx(Image.fromarray(f)) for f in frames], dim=0)  # (T,C,H,W)
    return ten.unsqueeze(0)  # (1,T,C,H,W)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', required=True)
    ap.add_argument('--video', required=True)
    ap.add_argument('--frames', type=int, default=16)
    ap.add_argument('--size', type=int, default=224)
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = ResNeXt50_LSTM()
    ckpt = torch.load(args.weights, map_location=device)
    state = ckpt['model'] if isinstance(ckpt, dict) and 'model' in ckpt else ckpt
    model.load_state_dict(state, strict=False)
    model.to(device).eval()

    frames = read_video(args.video)
    if len(frames) == 0:
        raise SystemExit("Could not read frames from video.")
    clip = sample_clip(frames, args.frames)
    clip = preprocess(clip, args.size).to(device)

    with torch.no_grad():
        logit = model(clip)
        prob = torch.sigmoid(logit).item()
        label = "FAKE" if prob >= 0.5 else "REAL"
        print(f"Prediction: {label}  (fake_prob={prob:.4f})")

if __name__ == "__main__":
    main()
