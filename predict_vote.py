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

def crop_face(rgb, margin=0.25):
    g=cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    faces=FACE.detectMultiScale(g,1.1,3,minSize=(40,40))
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
    ten=torch.stack([tx(Image.fromarray(f)) for f in frames], dim=0)  # (T,C,H,W)
    return ten.unsqueeze(0)  # (1,T,C,H,W)

def clip_indices(n, T, stride):
    idxs=[]
    if n<=0: return idxs
    for start in range(0, max(1, n-T+1), stride):
        seq=[min(n-1, start+i*(max(1,(n-start-1))//(T-1) if T>1 else 1)) for i in range(T)]
        # more stable: uniform within window
        seq=np.linspace(start, min(n-1, start+T*stride), T).round().astype(int).tolist()
        idxs.append(seq)
    if not idxs:  # very short videos
        seq=np.linspace(0, n-1, T).round().astype(int).tolist()
        idxs=[seq]
    return idxs

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--weights', required=True)
    ap.add_argument('--video', required=True)
    ap.add_argument('--frames', type=int, default=16)     # T per window
    ap.add_argument('--stride', type=int, default=8)      # step between windows (frames)
    ap.add_argument('--size', type=int, default=160)
    ap.add_argument('--threshold', type=float, default=0.5)  # fake threshold
    args=ap.parse_args()

    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=ResNeXt50_LSTM().to(device).eval()
    ckpt=torch.load(args.weights, map_location=device)
    state=ckpt['model'] if 'model' in ckpt else ckpt
    model.load_state_dict(state, strict=False)

    frames=read_frames(args.video)
    if not frames: raise SystemExit("Could not read frames.")
    frames=[crop_face(f) for f in frames]

    idx_windows=clip_indices(len(frames), args.frames, args.stride)
    probs=[]
    with torch.no_grad():
        for seq in idx_windows:
            clip=[frames[i] for i in seq]
            ten=preprocess(clip, args.size).to(device)
            logit=model(ten)
            probs.append(torch.sigmoid(logit).item())

    prob=np.mean(probs)
    label="FAKE" if prob>=args.threshold else "REAL"
    print(f"Windows: {len(idx_windows)} | mean_fake_prob={prob:.4f} | Pred: {label} (th={args.threshold})")
    print("window_probs=", [round(p,4) for p in probs])

if __name__=="__main__":
    main()
