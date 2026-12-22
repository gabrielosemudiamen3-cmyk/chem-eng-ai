"""
mini_video_diffusion.py - video generator built from scratch (3D DDPM).

Setup:   pip install torch pillow numpy
Train:   python mini_video_diffusion.py train
Sample:  python mini_video_diffusion.py sample      -> saves video_0.gif ...

It learns from synthetic clips of bouncing squares (no download needed).
To use your own videos, replace make_clip() with a function that returns
a tensor of shape (1, FRAMES, 32, 32) with values in [-1, 1].
"""
import sys, math
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image

device = "cuda" if torch.cuda.is_available() else (
    "mps" if torch.backends.mps.is_available() else "cpu")
FRAMES, SIZE, STEPS, BATCH, ITERS, LR, CKPT = 16, 32, 500, 32, 4000, 2e-4, "video_diffusion.pt"


# ------------------------------ data ----------------------------------
def make_clip(F_=FRAMES, S=SIZE, sz=8):
    x, y = int(np.random.randint(0, S - sz)), int(np.random.randint(0, S - sz))
    vx, vy = int(np.random.choice([-2, -1, 1, 2])), int(np.random.choice([-2, -1, 1, 2]))
    clip = np.full((F_, S, S), -1.0, dtype=np.float32)
    for f in range(F_):
        clip[f, y:y + sz, x:x + sz] = 1.0
        x, y = x + vx, y + vy
        if x < 0 or x > S - sz: vx, x = -vx, max(0, min(S - sz, x))
        if y < 0 or y > S - sz: vy, y = -vy, max(0, min(S - sz, y))
    return torch.from_numpy(clip)[None]          # (1, F, H, W)


def get_batch():
    return torch.stack([make_clip() for _ in range(BATCH)]).to(device)


# ------------------------------ model ---------------------------------
def t_embed(t, dim):
    half = dim // 2
    f = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    a = t[:, None].float() * f[None]
    return torch.cat([a.sin(), a.cos()], -1)


class Res3D(nn.Module):
    def __init__(s, i, o, td):
        super().__init__()
        s.n1, s.c1 = nn.GroupNorm(8, i), nn.Conv3d(i, o, 3, padding=1)
        s.t = nn.Linear(td, o)
        s.n2, s.c2 = nn.GroupNorm(8, o), nn.Conv3d(o, o, 3, padding=1)
        s.skip = nn.Conv3d(i, o, 1) if i != o else nn.Identity()

    def forward(s, x, te):
        h = s.c1(F.silu(s.n1(x))) + s.t(te)[:, :, None, None, None]
        h = s.c2(F.silu(s.n2(h)))
        return h + s.skip(x)


class VideoUNet(nn.Module):
    """Convs look across time AND space, so frames stay consistent."""
    def __init__(s, ch=1, base=32):
        super().__init__()
        s.base, td = base, base * 4
        s.temb = nn.Sequential(nn.Linear(base, td), nn.SiLU(), nn.Linear(td, td))
        s.inp = nn.Conv3d(ch, base, 3, padding=1)
        s.d1, s.d2 = Res3D(base, base, td), Res3D(base, base * 2, td)
        s.mid = Res3D(base * 2, base * 2, td)
        s.u2, s.u1 = Res3D(base * 4, base, td), Res3D(base * 2, base, td)
        s.out = nn.Conv3d(base, ch, 3, padding=1)

    def forward(s, x, t):
        te = s.temb(t_embed(t, s.base))
        h1 = s.d1(s.inp(x), te)                                  # 32x32
        h2 = s.d2(F.avg_pool3d(h1, (1, 2, 2)), te)               # 16x16
        m = s.mid(h2, te)
        u = s.u2(torch.cat([m, h2], 1), te)
        u = F.interpolate(u, scale_factor=(1, 2, 2))
        u = s.u1(torch.cat([u, h1], 1), te)
        return s.out(u)


# --------------------------- diffusion math ---------------------------
betas = torch.linspace(1e-4, 0.02, STEPS).to(device)
alphas = 1 - betas
abar = torch.cumprod(alphas, 0)


def train():
    model = VideoUNet().to(device)
    print(f"device={device} | params={sum(p.numel() for p in model.parameters())/1e6:.2f}M")
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    for it in range(1, ITERS + 1):
        x0 = get_batch()
        t = torch.randint(0, STEPS, (BATCH,), device=device)
        noise = torch.randn_like(x0)
        a = abar[t][:, None, None, None, None]
        xt = a.sqrt() * x0 + (1 - a).sqrt() * noise
        loss = F.mse_loss(model(xt, t), noise)
        opt.zero_grad(); loss.backward(); opt.step()
        if it % 100 == 0:
            print(f"iter {it}/{ITERS} loss {loss.item():.4f}")
            torch.save(model.state_dict(), CKPT)


@torch.no_grad()
def sample(n=4):
    model = VideoUNet().to(device)
    model.load_state_dict(torch.load(CKPT, map_location=device))
    model.eval()
    x = torch.randn(n, 1, FRAMES, SIZE, SIZE, device=device)
    for t in reversed(range(STEPS)):
        eps = model(x, torch.full((n,), t, device=device))
        x = (x - (1 - alphas[t]) / (1 - abar[t]).sqrt() * eps) / alphas[t].sqrt()
        if t > 0:
            x = x + betas[t].sqrt() * torch.randn_like(x)
    x = ((x.clamp(-1, 1) + 1) * 127.5).byte().cpu().numpy()[:, 0]   # (n, F, H, W)
    for i in range(n):
        frames = [Image.fromarray(f).resize((SIZE * 4, SIZE * 4), Image.NEAREST) for f in x[i]]
        frames[0].save(f"video_{i}.gif", save_all=True, append_images=frames[1:], duration=80, loop=0)
        print("saved", f"video_{i}.gif")


if __name__ == "__main__":
    train() if (sys.argv[1:] or ["train"])[0] == "train" else sample()