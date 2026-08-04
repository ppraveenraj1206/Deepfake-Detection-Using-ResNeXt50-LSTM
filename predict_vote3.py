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

def crop_face(rgb, margin=0.15, min_face=80):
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
    ten=torch.stack([tx(Image.fromarray(f)) for f in frames], dim=0)
    return ten.unsqueeze(0)

def windows(n, Tn, stride):
    if n<=0: return []
    if n<Tn: return [np.linspace(0,n-1,Tn).round().astype(int).tolist()]
    idx=[]
    for s in range(0, n-Tn+1, stride):
        idx.append(list(range(s, s+Tn)))
    if idx and idx[-1][-1] < n-1:
        idx.append(list(range(n-Tn, n)))
    return idx

def run(model, device, frames, frames_per_win, stride, size, margin, min_face):
    fs=[crop_face(f, margin=margin, min_face=min_face) for f in frames]
    idxs=windows(len(fs), frames_per_win, stride)
    probs=[]
    with torch.no_grad():
        for seq in idxs:
            clip=[fs[i] for i in seq]
            ten=preprocess(clip, size).to(device)
            prob=torch.sigmoid(model(ten)).item()
            probs.append(prob)
    return probs

def decide(probs, hard=0.85, high=0.60, low=0.40, min_count=3, min_fraction=0.25):
    # 1) hard trigger: any very high window -> FAKE
    if len(probs)==0: return "REAL", 0.0
    if max(probs) >= hard:
        return "FAKE", max(probs)
    # 2) consistency: enough windows above 'high'
    count_high = sum(p>=high for p in probs)
    if count_high >= max(min_count, int(len(probs)*min_fraction)):
        return "FAKE", float(np.mean(sorted(probs, reverse=True)[:max(min_count,3)]))
    # 3) otherwise REAL if majority below 'low'
    count_low = sum(p<=low for p in probs)
    if count_low >= int(0.5*len(probs)):
        return "REAL", float(np.mean(probs))
    # 4) fallback on mean
    return ("FAKE" if np.mean(probs)>=0.5 else "REAL"), float(np.mean(probs))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--weights', required=True)
    ap.add_argument('--video', required=True)
    ap.add_argument('--frames', type=int, default=16)
    ap.add_argument('--stride', type=int, default=8)
    ap.add_argument('--size', type=int, default=160)
    ap.add_argument('--margin', type=float, default=0.15)
    ap.add_argument('--min_face', type=int, default=80)
    args=ap.parse_args()

    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=ResNeXt50_LSTM().to(device).eval()
    ck=torch.load(args.weights, map_location=device)
    st=ck['model'] if 'model' in ck else ck
    model.load_state_dict(st, strict=False)

    cap_frames=read_frames(args.video)
    probs=run(model, device, cap_frames, args.frames, args.stride, args.size, args.margin, args.min_face)
    pred, score = decide(probs)
    print(f"windows={len(probs)} pred={pred} score={score:.4f}")
    print("window_probs=", [round(p,4) for p in probs])

if __name__=='__main__':
    main()
