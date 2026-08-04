import argparse, os, cv2, numpy as np, torch
import torchvision.transforms as T
from PIL import Image
from model_resnext_lstm import ResNeXt50_LSTM

FACE_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

def read_frames(p):
    cap = cv2.VideoCapture(p); fs=[]
    while True:
        ok,f = cap.read()
        if not ok: break
        fs.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release(); return fs

def crop_face(rgb, margin=0.25):
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    faces = FACE_CASCADE.detectMultiScale(g, 1.1, 3, minSize=(40,40))
    if len(faces)==0:
        h,w,_=rgb.shape; s=min(h,w); y0=(h-s)//2; x0=(w-s)//2
        return rgb[y0:y0+s, x0:x0+s]
    x,y,w,h = max(faces, key=lambda b:b[2]*b[3])
    cx,cy = x+w/2, y+h/2
    s = int(max(w,h)*(1+margin))
    x0=max(0,int(cx-s/2)); y0=max(0,int(cy-s/2))
    x1=min(rgb.shape[1], x0+s); y1=min(rgb.shape[0], y0+s)
    return rgb[y0:y1, x0:x1]

def sample(frames, Tn):
    idx = np.linspace(0, len(frames)-1, Tn).round().astype(int).tolist()
    return [frames[i] for i in idx]

def preprocess(frames, size):
    tx = T.Compose([
        T.Resize((size,size)),
        T.ToTensor(),
        T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    return torch.stack([tx(Image.fromarray(f)) for f in frames], dim=0).unsqueeze(0)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', required=True)
    ap.add_argument('--video', required=True)
    ap.add_argument('--frames', type=int, default=16)
    ap.add_argument('--size', type=int, default=160)
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = ResNeXt50_LSTM().to(device)
    ckpt = torch.load(args.weights, map_location=device)
    state = ckpt['model'] if isinstance(ckpt, dict) and 'model' in ckpt else ckpt
    model.load_state_dict(state, strict=False)
    model.eval()

    fs = read_frames(args.video)
    if not fs:
        raise SystemExit("Could not read frames.")
    fs = [crop_face(f) for f in fs]               # <<< face crop to match training
    clip = preprocess(sample(fs, args.frames), args.size).to(device)

    with torch.no_grad():
        logit = model(clip)
        prob = torch.sigmoid(logit).item()
        label = "FAKE" if prob >= 0.5 else "REAL"
        print(f"Prediction: {label}  (fake_prob={prob:.4f})")

if __name__ == "__main__":
    main()
