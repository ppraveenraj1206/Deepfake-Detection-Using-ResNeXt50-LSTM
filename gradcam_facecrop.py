import argparse, cv2, numpy as np, torch, torchvision.transforms as T
from PIL import Image
from model_resnext_lstm import ResNeXt50_LSTM
import os

FACE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

def crop_face(rgb, margin=0.30):
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    faces = FACE.detectMultiScale(g, 1.1, 3, minSize=(40,40))
    if len(faces)==0:
        h,w,_ = rgb.shape; s=min(h,w); y0=(h-s)//2; x0=(w-s)//2
        return rgb[y0:y0+s, x0:x0+s]
    x,y,w,h = max(faces, key=lambda b:b[2]*b[3])
    cx,cy = x+w/2, y+h/2; s=int(max(w,h)*(1+margin))
    x0=max(0,int(cx-s/2)); y0=max(0,int(cy-s/2))
    x1=min(rgb.shape[1],x0+s); y1=min(rgb.shape[0],y0+s)
    return rgb[y0:y1,x0:x1]

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.layer = target_layer
        self.grad = None
        self.act = None
        def fwd_hook(m, i, o): self.act = o
        def bwd_hook(m, gi, go): self.grad = go[0]
        self.layer.register_forward_hook(fwd_hook)
        self.layer.register_full_backward_hook(bwd_hook)

    def __call__(self, x):  # x: (B,T,C,H,W)
        B, Tn = x.shape[0], x.shape[1]
        logits = self.model(x)
        score = torch.sigmoid(logits).sum()
        self.model.zero_grad()
        score.backward(retain_graph=True)

        acts = self.act.detach()   # (B*T, C, h, w)
        grads = self.grad.detach() # (B*T, C, h, w)

        weights = grads.mean(dim=(2,3), keepdim=True)      # (B*T, C, 1, 1)
        cam = (weights * acts).sum(dim=1)                  # (B*T, h, w)
        cam = torch.relu(cam)

        Bt, h, w = cam.shape
        cam = cam.view(B, Tn, h, w)                        # (B,T,h,w)

        cams = []
        for t in range(Tn):
            m = cam[0, t]
            m = m - m.min()
            m = m / (m.max() + 1e-6)
            cams.append(m.unsqueeze(0))
        cams = torch.stack(cams, dim=0).squeeze(1)         # (T,h,w)
        return cams.cpu().numpy()

def read_frames(p):
    cap=cv2.VideoCapture(p); fs=[]
    while True:
        ok,f=cap.read()
        if not ok: break
        fs.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release(); return fs

def preprocess(frames, size):
    tx=T.Compose([
        T.Resize((size,size)),
        T.ToTensor(),
        T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    ten=torch.stack([tx(Image.fromarray(f)) for f in frames], dim=0).unsqueeze(0)
    return ten

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--size", type=int, default=160)
    ap.add_argument("--outdir", default="outputs_gradcam")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = ResNeXt50_LSTM().to(device).eval()
    ck = torch.load(args.weights, map_location=device)
    st = ck["model"] if "model" in ck else ck
    model.load_state_dict(st, strict=False)

    frames = read_frames(args.video)
    frames = [crop_face(f) for f in frames]
    idx = np.linspace(0, len(frames)-1, args.frames).round().astype(int).tolist()
    clip = [frames[i] for i in idx]

    inp = preprocess(clip, args.size).to(device)

    # the last conv block of ResNeXt backbone
    target_layer = model.backbone[-1]
    cam = GradCAM(model, target_layer)
    heatmaps = cam(inp)  # (T,H,W)

    for i,(orig,heat) in enumerate(zip(clip, heatmaps)):
        h = cv2.resize((heat*255).astype(np.uint8), (orig.shape[1],orig.shape[0]))
        h = cv2.applyColorMap(h, cv2.COLORMAP_JET)
        blend = cv2.addWeighted(cv2.cvtColor(orig, cv2.COLOR_RGB2BGR), 0.55, h, 0.45, 0)
        cv2.imwrite(f"{args.outdir}/gradcam_{i:03d}.jpg", blend)

    print("✅ Grad-CAM saved to:", args.outdir)

if __name__ == "__main__":
    main()
