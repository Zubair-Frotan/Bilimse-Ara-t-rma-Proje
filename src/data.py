"""EuroSAT RGB: indirme, bölme, iç içe tabakalı etiket alt kümeleri, GPU artırma.

Tasarım kararları (bildiri §Deneysel Kurulum):
- Bölme, TorchGeo'nun yayımladığı Neumann vd. (2019) 60/20/20 listeleriyle yapılır.
  Liste indirilemezse sabit tohumlu tabakalı 60/20/20 üretilir ve `split_source`
  alanına yazılır (bildiride belirtilmelidir).
- Etiket alt kümeleri yalnızca eğitim havuzundan, sınıf bazında tabakalı ve iç içe
  (%1 ⊂ %5 ⊂ %10 ⊂ %25 ⊂ %100) çekilir; her tohum kendi permütasyonunu kullanır.
- Tüm veri (27k × 64×64×3 uint8 ≈ 330 MB) belleğe/GPU'ya alınır; artırma ve
  yeniden boyutlandırma GPU'da yapılır (DataLoader yok → hızlı ve tekrarlanabilir).
"""
from __future__ import annotations

import hashlib
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

from . import config as C


# ------------------------------------------------------------------ indirme
def _download(url: str, dest: Path, tries: int = 3) -> bool:
    for t in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
                shutil.copyfileobj(r, f)
            return dest.stat().st_size > 0
        except Exception as e:  # noqa: BLE001
            print(f"  indirme denemesi {t + 1}/{tries} başarısız: {url} ({e})")
    return False


def _find_class_dirs(root: Path) -> Path | None:
    for d in [root, *root.rglob("*")]:
        if d.is_dir() and all((d / c).is_dir() for c in C.CLASSES):
            return d
    return None


def ensure_dataset(data_dir: str | Path) -> Path:
    """EuroSAT RGB'yi indirir/çıkarır; sınıf klasörlerini içeren dizini döndürür."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    found = _find_class_dirs(data_dir)
    if found:
        return found
    zip_path = data_dir / "EuroSAT_RGB.zip"
    if not zip_path.exists():
        for url in C.RGB_URLS:
            print(f"İndiriliyor: {url}")
            if _download(url, zip_path):
                break
        else:
            raise RuntimeError(
                "EuroSAT RGB indirilemedi. Zip'i elle indirip "
                f"{zip_path} yoluna koyun ve hücreyi yeniden çalıştırın.")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(data_dir)
    found = _find_class_dirs(data_dir)
    if not found:
        raise RuntimeError("Zip açıldı ama 10 sınıf klasörü bulunamadı.")
    return found


# ------------------------------------------------------------------ yükleme
def load_arrays(data_dir: str | Path) -> dict:
    """Görüntüleri uint8 dizisine yükler ve önbelleğe alır.

    Döndürür: X (N,64,64,3) uint8, y (N,) int64, names (N,) dosya kökleri.
    """
    from PIL import Image

    data_dir = Path(data_dir)
    cache = data_dir / "eurosat_rgb_cache.npz"
    if cache.exists():
        d = np.load(cache, allow_pickle=False)
        return {"X": d["X"], "y": d["y"], "names": d["names"]}
    root = ensure_dataset(data_dir)
    X, y, names = [], [], []
    for ci, cname in enumerate(C.CLASSES):
        files = sorted((root / cname).glob("*.jpg")) + sorted((root / cname).glob("*.tif"))
        for fp in files:
            img = Image.open(fp).convert("RGB")
            if img.size != (64, 64):
                raise ValueError(f"Beklenmeyen boyut {img.size}: {fp}")
            X.append(np.asarray(img, dtype=np.uint8))
            y.append(ci)
            names.append(fp.stem)
    X = np.stack(X)
    y = np.asarray(y, dtype=np.int64)
    names = np.asarray(names)
    if len(X) != C.EXPECTED_TOTAL:
        print(f"UYARI: {len(X)} görüntü bulundu, {C.EXPECTED_TOTAL} bekleniyordu.")
    np.savez(cache, X=X, y=y, names=names)
    return {"X": X, "y": y, "names": names}


# ------------------------------------------------------------------ bölme
def _stratified_split(y: np.ndarray, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    out = {"train": [], "val": [], "test": []}
    for c in range(C.NUM_CLASSES):
        idx = rng.permutation(np.flatnonzero(y == c))
        n = len(idx)
        n_tr, n_va = int(round(0.6 * n)), int(round(0.2 * n))
        out["train"] += idx[:n_tr].tolist()
        out["val"] += idx[n_tr:n_tr + n_va].tolist()
        out["test"] += idx[n_tr + n_va:].tolist()
    return {k: np.sort(np.asarray(v)) for k, v in out.items()}


def get_split(data: dict, data_dir: str | Path) -> dict:
    """Neumann/TorchGeo bölmesini uygular. Döndürür: {'train','val','test' -> indeks, 'source'}."""
    data_dir = Path(data_dir)
    stem_to_idx = {s: i for i, s in enumerate(data["names"])}
    split = {}
    try:
        for s, url in C.SPLIT_URLS.items():
            fp = data_dir / f"eurosat-{s}.txt"
            if not fp.exists() and not _download(url, fp):
                raise RuntimeError("liste indirilemedi")
            stems = [Path(l.strip()).stem for l in fp.read_text().splitlines() if l.strip()]
            missing = [t for t in stems if t not in stem_to_idx]
            if missing:
                raise RuntimeError(f"{len(missing)} dosya adı eşleşmedi, örn. {missing[:3]}")
            split[s] = np.sort(np.asarray([stem_to_idx[t] for t in stems]))
        sizes = {k: len(v) for k, v in split.items()}
        allidx = np.concatenate(list(split.values()))
        if sizes != C.EXPECTED_SPLIT_SIZES or len(np.unique(allidx)) != len(allidx):
            raise RuntimeError(f"bölme boyutları/ayrıklık beklenenden farklı: {sizes}")
        split["source"] = "neumann2019_torchgeo"
    except Exception as e:  # noqa: BLE001
        print(f"UYARI: resmi bölme kullanılamadı ({e}); tabakalı 60/20/20 üretiliyor.")
        split = _stratified_split(data["y"], C.FALLBACK_SPLIT_SEED)
        split["source"] = f"stratified_602020_seed{C.FALLBACK_SPLIT_SEED}"
    return split


def duplicate_report(X: np.ndarray, split: dict) -> dict:
    """Piksel düzeyinde birebir kopyaları bulur (bölmeler içi ve arası)."""
    h = np.asarray([hashlib.md5(x.tobytes()).hexdigest() for x in X])
    where = {}
    for s in ("train", "val", "test"):
        for i in split[s]:
            where.setdefault(h[i], []).append(s)
    groups = [v for v in where.values() if len(v) > 1]
    cross = [v for v in groups if len(set(v)) > 1]
    return {"duplicate_groups": len(groups), "cross_split_groups": len(cross),
            "cross_split_examples": cross[:5]}


# ------------------------------------------------------------------ alt kümeler
def make_subsets(y_train: np.ndarray, seed: int, fractions=C.FRACTIONS) -> dict:
    """İç içe, sınıf bazında tabakalı alt kümeler (eğitim havuzundaki konumlar).

    Her sınıf için tohuma bağlı bir permütasyon üretilir ve oranın gerektirdiği
    kadar ilk eleman alınır; ön ek (prefix) alındığı için alt kümeler iç içedir.
    """
    rng = np.random.default_rng([seed, 20261116])
    perms = {c: rng.permutation(np.flatnonzero(y_train == c)) for c in range(C.NUM_CLASSES)}
    out = {}
    for f in sorted(fractions):
        take = []
        for c in range(C.NUM_CLASSES):
            n_c = len(perms[c])
            k = n_c if f >= 1.0 else max(1, int(round(f * n_c)))
            take.append(perms[c][:k])
        out[f] = np.sort(np.concatenate(take))
    fs = sorted(fractions)
    for a, b in zip(fs, fs[1:]):
        assert set(out[a]).issubset(set(out[b])), "alt kümeler iç içe değil"
    return out


def save_subsets(path: Path, subsets_by_seed: dict, split_source: str):
    obj = {"split_source": split_source,
           "subsets": {str(s): {f"{f:g}": v.tolist() for f, v in sub.items()}
                       for s, sub in subsets_by_seed.items()}}
    path.write_text(json.dumps(obj))


# ------------------------------------------------------------------ GPU tarafı
def to_device_uint8(X: np.ndarray, device):
    import torch
    return torch.from_numpy(X).permute(0, 3, 1, 2).contiguous().to(device)  # N,3,64,64 uint8


def d4_view(x, v: int):
    """Dihedral grubun v. elemanı (v=0..7): v%4 kez 90° döndür, v>=4 ise yatay çevir."""
    import torch
    out = torch.rot90(x, v % 4, dims=(-2, -1))
    return out.flip(-1) if v >= 4 else out


def augment(x_u8, gen):
    """Eğitim artırması: rastgele D4 (8 dönüşüm) + hafif parlaklık/kontrast.

    x_u8: (B,3,H,W) uint8 → (B,3,H,W) float [0,1]. `gen` cihazdaki torch.Generator.
    """
    import torch
    x = x_u8.float().div_(255.0)
    B = x.shape[0]
    v = torch.randint(0, 8, (B,), device=x.device, generator=gen)
    out = torch.empty_like(x)
    for k in range(8):
        m = v == k
        if m.any():
            out[m] = d4_view(x[m], k)
    c = 1.0 + (torch.rand(B, 1, 1, 1, device=x.device, generator=gen) * 2 - 1) * C.CONTRAST
    b = (torch.rand(B, 1, 1, 1, device=x.device, generator=gen) * 2 - 1) * C.BRIGHTNESS
    mean = out.mean(dim=(1, 2, 3), keepdim=True)
    out = ((out - mean) * c + mean + b).clamp_(0.0, 1.0)
    return out


def preprocess(x_float, size: int, mean, std):
    """[0,1] float → (gerekirse bilineer büyütme) → normalizasyon."""
    import torch
    import torch.nn.functional as F
    if x_float.shape[-1] != size:
        x_float = F.interpolate(x_float, size=(size, size), mode="bilinear",
                                align_corners=False)
    m = torch.tensor(mean, device=x_float.device).view(1, 3, 1, 1)
    s = torch.tensor(std, device=x_float.device).view(1, 3, 1, 1)
    return (x_float - m) / s


def channel_stats(X_train: np.ndarray):
    """Sıfırdan model için kanal ortalaması/std — yalnızca eğitim havuzundan."""
    s = np.zeros(3)
    ss = np.zeros(3)
    n = 0
    for i in range(0, len(X_train), 2000):  # parça parça: büyük float64 kopyası oluşturmaz
        x = X_train[i:i + 2000].reshape(-1, 3).astype(np.float64) / 255.0
        s += x.sum(0)
        ss += (x * x).sum(0)
        n += len(x)
    mean = s / n
    std = np.sqrt(ss / n - mean ** 2)
    return tuple(mean.tolist()), tuple(std.tolist())
