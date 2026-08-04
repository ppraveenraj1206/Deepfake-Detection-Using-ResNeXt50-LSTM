import argparse, cv2, numpy as np, torch, torchvision.transforms as T
from PIL import Image
from model_resnext_lstm import ResNeXt50_LSTM

FACE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

def read_frames(p):
    cap=cv2.VideoCapture(p); fs=[]
    while True:
        ok,f=cap.read()
        if not ok: break
        fs.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release(); return fs

def crop_face(rgb, margin=0.30, min_face=32):
    g=cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    faces=FACE.detectMultiScale(g, 1.1, 3, minSize=(min_face,min_face))
    if len(faces)==0:
        h,w,_=rgb.shape; s=min(h,w); y0=(h-s)//2; x0=(w-s)//2
        return rgb[y0:y0+s, x0:x0+s]
    x,y,w,h=max(faces,key=lambda b:b[2]*b[3])
    cx,cy=x+w/2,y+h/2; s=int(max(w,h)*(1+margin))
    x0=max(0,int(cx-s/2)); y0=max(0,int(cy-s/2))
    x1=min(rgb.shape[1],x0+s); y1=min(rgb.shape[0],y0+s)
    return rgb[y0:y1,x0:x1]

def preprocess(frames, size):
    tx=T.Compose([T.Resize((size,size)), T.ToTensor(),
                  T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
    ten=torch.stack([tx(Image.fromarray(f)) for f in frames], dim=0).unsqueeze(0)
    return ten

def windows(n, Tn, stride):
    idx=[]
    if n<=0: return idx
    if n<Tn:
        idx.append(np.linspace(0, n-1, Tn).round().astype(int).tolist())
        return idx
    for s in range(0, n-Tn+1, stride):
        idx.append(list(range(s, s+Tn)))
    if idx and idx[-1][-1] < n-1:
        idx.append(list(range(n-Tn, n)))
    return idx

def vote_score(probs, mode="mean", k=5):
    if not probs: return 0.0
    if mode=="mean": return float(np.mean(probs))
    if mode=="max":  return float(np.max(probs))
    if mode=="topk":
        k=min(k, len(probs))
        return float(np.mean(sorted(probs, reverse=True)[:k]))
    if mode=="last_half":
        half = probs[len(probs)//2:]
        return float(np.mean(half) if half else np.mean(probs))
    return float(np.mean(probs))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--weights', required=True)
    ap.add_argument('--video', required=True)
    ap.add_argument('--frames', type=int, default=16)
    ap.add_argument('--stride', type=int, default=8)
    ap.add_argument('--size', type=int, default=160)
    ap.add_argument('--threshold', type=float, default=0.5)
    ap.add_argument('--vote', choices=['mean','max','topk','last_half'], default='topk')
    ap.add_argument('--k', type=int, default=5)
    ap.add_argument('--min_face', type=int, default=32)
    ap.add_argument('--margin', type=float, default=0.30)
    args=ap.parse_args()

    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=ResNeXt50_LSTM().to(device).eval()
    ckpt=torch.load(args.weights, map_location=device)
    state=ckpt['model'] if 'model' in ckpt else ckpt
    model.load_state_dict(state, strict=False)

    fs=read_frames(args.video)
    if not fs: raise SystemExit("Could not read frames.")
    fs=[crop_face(f, margin=args.margin, min_face=args.min_face) for f in fs]

    idxs = windows(len(fs), args.frames, args.stride)
    probs=[]
    with torch.no_grad():
        for seq in idxs:
            clip=[fs[i] for i in seq]
            ten=preprocess(clip, args.size).to(device)
            prob=torch.sigmoid(model(ten)).item()
            probs.append(prob)

    agg = vote_score(probs, mode=args.vote, k=args.k)
    label = "FAKE" if agg >= args.threshold else "REAL"
    print(f"windows={len(probs)}  vote={args.vote}  score={agg:.4f}  -> {label}  (th={args.threshold})")
    print("window_probs=", [round(p,4) for p in probs])

if __name__=="__main__":
    main()
