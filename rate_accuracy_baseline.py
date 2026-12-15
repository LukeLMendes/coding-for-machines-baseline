"""
Rate-accuracy baseline for coding for machines.

How much does a ResNet-50 classifier lose when its input images are compressed by
(a) learned codecs (CompressAI pre-trained models, optimised for MSE, i.e. for humans)
(b) classic JPEG, at a similar bitrate?

Dataset: Imagenette (10 ImageNet classes, ~3.9k validation images, ~100 MB)
  wget https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz && tar xzf imagenette2-320.tgz

Setup:
  pip install torch torchvision compressai matplotlib pillow
Run (GPU recommended; on CPU use --limit 500):
  python rate_accuracy_baseline.py --data imagenette2-320/val --limit 1000
"""
import argparse, io, json, math
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms
from compressai.zoo import bmshj2018_hyperprior, mbt2018_mean, cheng2020_anchor

# Imagenette folder -> ImageNet-1k class index
WNID_TO_IDX = {
    "n01440764": 0, "n02102040": 217, "n02979186": 482, "n03000684": 491,
    "n03028079": 497, "n03394916": 566, "n03417042": 569, "n03425413": 571,
    "n03445777": 574, "n03888605": 701,
}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

prep = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(256), transforms.ToTensor()])


def load_samples(root, limit):
    samples = []
    for wnid, idx in WNID_TO_IDX.items():
        samples += [(p, idx) for p in sorted((Path(root) / wnid).glob("*.JPEG"))]
    if not samples:
        raise SystemExit(
            f"No images found in '{root}'. Expected folders like {root}/n01440764/*.JPEG.\n"
            "Download the dataset first:\n"
            "  wget https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz && tar xzf imagenette2-320.tgz")
    samples = samples[:: max(1, len(samples) // limit)][:limit] if limit else samples
    return samples


@torch.no_grad()
def classify(clf, x, dev):
    x = F.interpolate(x, size=224, mode="bilinear", align_corners=False)  # 256 -> 224
    return clf(((x - MEAN.to(dev)) / STD.to(dev))).argmax(1)


@torch.no_grad()
def learned_codec(net, x):
    out = net(x)  # x is 256x256, a multiple of 64 as the models require
    n_pix = x.shape[2] * x.shape[3]
    bits = sum(torch.log(l).sum() / -math.log(2) for l in out["likelihoods"].values())
    return out["x_hat"].clamp(0, 1), (bits / n_pix).item()


def jpeg_codec(x, quality):
    img = transforms.ToPILImage()(x[0].cpu())
    buf = io.BytesIO(); img.save(buf, "JPEG", quality=quality)
    bpp = buf.tell() * 8 / (x.shape[2] * x.shape[3])
    return transforms.ToTensor()(Image.open(buf)).unsqueeze(0).to(x.device), bpp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--limit", type=int, default=1000)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    clf = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2).eval().to(dev)
    samples = load_samples(args.data, args.limit)
    print(f"{len(samples)} images on {dev}")

    configs = [("original", None, None)]
    configs += [("jpeg", None, q) for q in (5, 10, 20, 40, 75)]
    for name, fn in [("bmshj2018-hyperprior", bmshj2018_hyperprior),
                     ("mbt2018-mean", mbt2018_mean), ("cheng2020-anchor", cheng2020_anchor)]:
        for q in (1, 2, 3, 4, 6):
            configs.append((name, fn, q))

    results = []
    for codec, fn, q in configs:
        net = fn(quality=q, pretrained=True).eval().to(dev) if fn else None
        correct, bpp_sum = 0, 0.0
        for path, label in samples:
            x = prep(Image.open(path).convert("RGB")).unsqueeze(0).to(dev)
            if codec == "original":
                x_hat, bpp = x, 24.0
            elif codec == "jpeg":
                x_hat, bpp = jpeg_codec(x, q)
            else:
                x_hat, bpp = learned_codec(net, x)
            correct += int(classify(clf, x_hat, dev).item() == label)
            bpp_sum += bpp
        r = dict(codec=codec, quality=q, bpp=bpp_sum / len(samples), top1=correct / len(samples))
        results.append(r)
        print(f"{codec:22s} q={q!s:4s} bpp={r['bpp']:.3f} top-1={r['top1']*100:.1f}%")

    Path("results.json").write_text(json.dumps(results, indent=2))

    import matplotlib.pyplot as plt
    base = results[0]["top1"] * 100
    plt.figure(figsize=(6, 4))
    for codec in dict.fromkeys(r["codec"] for r in results[1:]):
        pts = sorted((r["bpp"], r["top1"] * 100) for r in results if r["codec"] == codec)
        plt.plot(*zip(*pts), marker="o", label=codec)
    plt.axhline(base, ls="--", c="gray", label=f"uncompressed ({base:.1f}%)")
    plt.xlabel("bits per pixel"); plt.ylabel("ResNet-50 top-1 (%)")
    plt.title("Rate-accuracy on Imagenette"); plt.legend(); plt.grid(alpha=.3)
    plt.tight_layout(); plt.savefig("rate_accuracy.png", dpi=200)
    print("saved results.json and rate_accuracy.png")


if __name__ == "__main__":
    main()
