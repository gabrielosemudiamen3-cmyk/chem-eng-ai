"""
mini_image_diffusion.py - DDPM + UNet from scratch
Setup:   pip install torch torchvision pillow datasets
Train:   python mini_image_diffusion.py train
Sample:  python mini_image_diffusion.py sample
Data: SMART - if images/ has < 1200 images, it streams 1200 real faces (~25MB)
"""
import os, sys, math, glob
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision, torchvision.transforms as T
from torchvision.utils import save_image

device = "cuda" if torch.cuda.is_available() else (
    "mps" if torch.backends.mps.is_available() else "cpu")
IMG, STEPS, BATCH, EPOCHS, LR, CKPT = 32, 1000, 32, 30, 2e-4, "image_diffusion.pt"
TARGET_IMAGES = 1200

# ------------------ VERY INTELLIGENT LIGHT DOWNLOAD ------------------
def ensure_dataset(target=TARGET_IMAGES):
    os.makedirs("images", exist_ok=True)
    files = sorted(glob.glob("images/*.*"))
    # 1. Clean broken images
    good = []
    for f in files:
        try:
            with Image.open(f) as im: im.verify()
            good.append(f)
        except:
            print(f"Removing broken: {f}")
            os.remove(f)
    print(f"Found {len(good)} good images in images/")

    if len(good) >= target:
        print(f"Enough images ({len(good)} >= {target}). No download needed.")
        return

    need = target - len(good)
    print(f"Need {need} more. Streaming real faces from CelebA... ~25MB total, not 1.4GB")
    try:
        from datasets import load_dataset
        ds = load_dataset("flwrlabs/celeba", split="train", streaming=True)
        saved = len(good)
        for item in ds:
            if saved >= target:
                break
            try:
                path = f"images/face_{saved:05d}.jpg"
                if not os.path.exists(path):
                    item['image'].convert("RGB").save(path, quality=85)
                    saved += 1
                    if saved % 100 == 0:
                        print(f"  Saved {saved}/{target} ...")
                else:
                    saved += 1
            except Exception as e:
                print(f"  Skip: {e}")
        print(f"DONE! Now you have {len(glob.glob('images/*.*'))} real images.")
    except Exception as e:
        print(f"Streaming failed: {e}")
        print("Run: pip install datasets  then run again - it will resume.")

ensure_dataset(TARGET_IMAGES)

# ------------------------------ data ----------------------------------
files = sorted(glob.glob("images/*.*"))
if files:
    CH = 3
    tf = T.Compose([T.Resize(IMG), T.CenterCrop(IMG), T.RandomHorizontalFlip(),
                    T.ToTensor(), T.Normalize([0.5] * 3, [0.5] * 3)])
    class Folder(Dataset):
        def __len__(self): return len(files)
        def __getitem__(self, i): return tf(Image.open(files[i]).convert("RGB"))
    dataset = Folder()
else:
    CH = 1
    tf = T.Compose([T.Resize(IMG), T.ToTensor(), T.Normalize([0.5], [0.5])])
    mn = torchvision.datasets.MNIST("mnist_data", train=True, download=True, transform=tf)
    class Digits(Dataset):
        def __len__(self): return len(mn)
        def __getitem__(self, i): return mn[i][0]
    dataset = Digits()

# ------------------------------ model ---------------------------------
def t_embed(t, dim):
    half = dim // 2
    f = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    a = t[:, None].float() * f[None]
    return torch.cat([a.sin(), a.cos()], -1)

class Res(nn.Module):
    def __init__(s, i, o, td):
        super().__init__()
        s.n1, s.c1 = nn.GroupNorm(8, i), nn.Conv2d(i, o, 3, padding=1)
        s.t = nn.Linear(td, o)
        s.n2, s.c2 = nn.GroupNorm(8, o), nn.Conv2d(o, o, 3, padding=1)
        s.skip = nn.Conv2d(i, o, 1) if i != o else nn.Identity()
    def forward(s, x, te):
        h = s.c1(F.silu(s.n1(x))) + s.t(te)[:, :, None, None]
        h = s.c2(F.silu(s.n2(h)))
        return h + s.skip(x)

class UNet(nn.Module):
    def __init__(s, ch, base=64):
        super().__init__()
        s.base, td = base, base * 4
        s.temb = nn.Sequential(nn.Linear(base, td), nn.SiLU(), nn.Linear(td, td))
        s.inp = nn.Conv2d(ch, base, 3, padding=1)
        s.d1, s.d2, s.d3 = Res(base, base, td), Res(base, base * 2, td), Res(base * 2, base * 2, td)
        s.mid = Res(base * 2, base * 2, td)
        s.u3, s.u2, s.u1 = Res(base * 4, base * 2, td), Res(base * 4, base, td), Res(base * 2, base, td)
        s.out = nn.Conv2d(base, ch, 3, padding=1)
    def forward(s, x, t):
        te = s.temb(t_embed(t, s.base))
        h1 = s.d1(s.inp(x), te)
        h2 = s.d2(F.avg_pool2d(h1, 2), te)
        h3 = s.d3(F.avg_pool2d(h2, 2), te)
        u = s.u3(torch.cat([s.mid(h3, te), h3], 1), te)
        u = s.u2(torch.cat([F.interpolate(u, scale_factor=2), h2], 1), te)
        u = s.u1(torch.cat([F.interpolate(u, scale_factor=2), h1], 1), te)
        return s.out(u)

# --------------------------- diffusion math ---------------------------
betas = torch.linspace(1e-4, 0.02, STEPS).to(device)
alphas = 1 - betas
abar = torch.cumprod(alphas, 0)

def train():
    model = UNet(CH).to(device)
    print(f"device={device} | params={sum(p.numel() for p in model.parameters())/1e6:.1f}M "
          f"| images={len(dataset)}")
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    dl = DataLoader(dataset, BATCH, shuffle=True, drop_last=False)
    for ep in range(EPOCHS):
        loss = torch.tensor(0.0)
        for x0 in dl:
            x0 = x0.to(device)
            t = torch.randint(0, STEPS, (x0.size(0),), device=device)
            noise = torch.randn_like(x0)
            a = abar[t][:, None, None, None]
            xt = a.sqrt() * x0 + (1 - a).sqrt() * noise
            loss = F.mse_loss(model(xt, t), noise)
            opt.zero_grad(); loss.backward(); opt.step()
        print(f"epoch {ep+1}/{EPOCHS} loss {loss.item():.4f}")
        torch.save(model.state_dict(), CKPT)
        if (ep + 1) % 5 == 0:
            sample(model, f"samples_ep{ep+1}.png")

@torch.no_grad()
def sample(model=None, path="samples.png", n=16):
    if model is None:
        model = UNet(CH).to(device)
        model.load_state_dict(torch.load(CKPT, map_location=device))
    model.eval()
    x = torch.randn(n, CH, IMG, IMG, device=device)
    for t in reversed(range(STEPS)):
        tt = torch.full((n,), t, device=device)
        eps = model(x, tt)
        x = (x - (1 - alphas[t]) / (1 - abar[t]).sqrt() * eps) / alphas[t].sqrt()
        if t > 0:
            x = x + betas[t].sqrt() * torch.randn_like(x)
    save_image((x.clamp(-1, 1) + 1) / 2, path, nrow=4)
    print("saved", path)
    model.train()

if __name__ == "__main__":
    train() if (sys.argv[1:] or ["train"])[0] == "train" else sample()
