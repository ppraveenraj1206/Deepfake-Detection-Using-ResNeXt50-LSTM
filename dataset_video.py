import os, cv2, torch, random
import numpy as np
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image

FACE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

def read_all_frames(path):
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames

def crop_face(rgb, margin=0.20, min_face=60):
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    faces = FACE.detectMultiScale(g, 1.1, 3, minSize=(min_face, min_face))
    if len(faces) == 0:
        h, w, _ = rgb.shape
        s = min(h, w)
        y0 = (h - s) // 2
        x0 = (w - s) // 2
        return rgb[y0:y0 + s, x0:x0 + s]
    x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
    cx, cy = x + w / 2, y + h / 2
    s = int(max(w, h) * (1 + margin))
    x0 = max(0, int(cx - s / 2))
    y0 = max(0, int(cy - s / 2))
    x1 = min(rgb.shape[1], x0 + s)
    y1 = min(rgb.shape[0], y0 + s)
    return rgb[y0:y1, x0:x1]

class VideoDataset(Dataset):
    """
    Expects:
      real_dir: folder of real .mp4
      fake_dir: folder of fake .mp4
    Returns:
      tensor (seq_len, C, H, W), label in {0.,1.}
    """
    def __init__(self, real_dir, fake_dir, seq_len=16, size=160, train=True):
        self.items = []
        self.T = seq_len
        self.size = size
        self.train = train

        if isinstance(real_dir, list):
            reals = real_dir
        else:
            reals = [os.path.join(real_dir, f) for f in os.listdir(real_dir)
                     if f.lower().endswith('.mp4')]
        if isinstance(fake_dir, list):
            fakes = fake_dir
        else:
            fakes = [os.path.join(fake_dir, f) for f in os.listdir(fake_dir)
                     if f.lower().endswith('.mp4')]

        self.items += [(p, 0) for p in reals]
        self.items += [(p, 1) for p in fakes]
        random.shuffle(self.items)

        if train:
            self.tx = transforms.Compose([
                transforms.Resize((size, size)),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                transforms.RandomApply([transforms.GaussianBlur(3)], p=0.2),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406],
                                     [0.229, 0.224, 0.225]),
            ])
        else:
            self.tx = transforms.Compose([
                transforms.Resize((size, size)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406],
                                     [0.229, 0.224, 0.225]),
            ])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, lab = self.items[idx]
        frames = read_all_frames(path)

        # choose seq_len frames
        if len(frames) < self.T:
            idxs = np.linspace(0, len(frames) - 1, self.T).round().astype(int).tolist()
        else:
            start = 0
            end = len(frames) - self.T
            if self.train and end > 0:
                start = random.randint(0, end)
            idxs = list(range(start, start + self.T))

        clip_rgb = [frames[i] for i in idxs]
        clip_rgb = [crop_face(fr,
                              margin=0.20 if self.train else 0.15,
                              min_face=60 if self.train else 80)
                    for fr in clip_rgb]

        clip = torch.stack([self.tx(Image.fromarray(fr)) for fr in clip_rgb], dim=0)  # (T,C,H,W)
        return clip, torch.tensor(float(lab))
