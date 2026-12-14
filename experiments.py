"""
Siamese Network experiments for EEB532 Pattern Recognition final project.

Based on the official PyTorch example:
    https://github.com/pytorch/examples/tree/main/siamese_network  (BSD-3-Clause)
The backbone, loss (BCELoss), optimizer (Adadelta) and scheduler (StepLR) are kept
the same as main.py. Changes added for this project:

  1. --dataset   : MNIST or Fashion-MNIST
  2. --holdout   : leave some classes out of training to test on unseen classes
  3. --head      : "concat" (original: [f1, f2]) or "absdiff" (Koch et al. 2015: |f1 - f2|)
  4. Fixed, balanced test pairs (the original samples new random test pairs every time)
  5. Extra evaluation: ROC-AUC, score histogram, ROC curve, t-SNE, failure cases
  6. Per-epoch metrics saved to CSV and one summary row per run in results/summary.csv

Example:
    python experiments.py --dataset fashion --head absdiff --name fashion_absdiff
"""

import argparse
import csv
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from sklearn.manifold import TSNE
from sklearn.metrics import roc_auc_score, roc_curve
from torch.optim.lr_scheduler import StepLR

CLASS_NAMES = {
    "mnist": [str(i) for i in range(10)],
    "fashion": ["T-shirt", "Trouser", "Pullover", "Dress", "Coat",
                "Sandal", "Shirt", "Sneaker", "Bag", "Boot"],
}


# --------------------------------------------------------------------------- #
# Model (same as main.py, plus an optional |f1 - f2| head)
# --------------------------------------------------------------------------- #
class SiameseNetwork(nn.Module):
    def __init__(self, head="concat"):
        super().__init__()
        self.head = head
        self.resnet = torchvision.models.resnet18(weights=None)
        # MNIST images are grayscale: replace the first conv with a 1-channel conv
        self.resnet.conv1 = nn.Conv2d(1, 64, kernel_size=(7, 7), stride=(2, 2),
                                      padding=(3, 3), bias=False)
        self.fc_in_features = self.resnet.fc.in_features          # 512
        # remove the last (classification) layer -> 512-d embedding
        self.resnet = nn.Sequential(*(list(self.resnet.children())[:-1]))

        in_dim = self.fc_in_features * 2 if head == "concat" else self.fc_in_features
        self.fc = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 1),
        )
        self.sigmoid = nn.Sigmoid()
        self.fc.apply(self.init_weights)

    @staticmethod
    def init_weights(m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            m.bias.data.fill_(0.01)

    def forward_once(self, x):
        """Shared-weight branch: both images go through the SAME network."""
        out = self.resnet(x)
        return out.view(out.size(0), -1)

    def forward(self, x1, x2):
        f1 = self.forward_once(x1)
        f2 = self.forward_once(x2)
        if self.head == "concat":
            z = torch.cat((f1, f2), dim=1)
        else:                                   # "absdiff"
            z = torch.abs(f1 - f2)
        return self.sigmoid(self.fc(z))


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_data(name, root):
    ds_cls = torchvision.datasets.MNIST if name == "mnist" else torchvision.datasets.FashionMNIST
    tr = ds_cls(root, train=True, download=True)
    te = ds_cls(root, train=False, download=True)
    # same scaling as transforms.ToTensor(): uint8 [0,255] -> float [0,1], shape (N,1,28,28)
    to_x = lambda d: d.data.float().div(255.0).unsqueeze(1)
    return to_x(tr), tr.targets.clone(), to_x(te), te.targets.clone()


def make_pairs(labels, classes, n_pairs, rng):
    """Balanced pairs: first half same class (target 1), second half different class (target 0).

    labels : 1-D numpy array of class labels for the image pool
    classes: classes allowed in this pool
    returns idx1, idx2, target  (numpy arrays)
    """
    classes = np.asarray(classes)
    by_class = {c: np.where(labels == c)[0] for c in classes}
    n_pos = n_pairs // 2
    n_neg = n_pairs - n_pos

    # positive pairs: two different images of the same class
    c_pos = rng.choice(classes, size=n_pos)
    i1, i2 = np.empty(n_pos, dtype=np.int64), np.empty(n_pos, dtype=np.int64)
    for c in classes:
        m = c_pos == c
        k = int(m.sum())
        if k == 0:
            continue
        pool = by_class[c]
        a = rng.integers(0, len(pool), size=k)
        b = (a + rng.integers(1, len(pool), size=k)) % len(pool)   # guaranteed b != a
        i1[m], i2[m] = pool[a], pool[b]

    # negative pairs: images from two different classes
    c_a = rng.choice(classes, size=n_neg)
    offset = rng.integers(1, len(classes), size=n_neg)
    pos_in = np.searchsorted(classes, c_a)
    c_b = classes[(pos_in + offset) % len(classes)]
    j1 = np.array([rng.choice(by_class[c]) for c in c_a], dtype=np.int64)
    j2 = np.array([rng.choice(by_class[c]) for c in c_b], dtype=np.int64)

    idx1 = np.concatenate([i1, j1])
    idx2 = np.concatenate([i2, j2])
    target = np.concatenate([np.ones(n_pos), np.zeros(n_neg)]).astype(np.float32)
    return idx1, idx2, target


# --------------------------------------------------------------------------- #
# Train / evaluate
# --------------------------------------------------------------------------- #
def train_one_epoch(model, x, y_np, classes, n_pairs, batch_size, optimizer, device, rng, log_every):
    model.train()
    criterion = nn.BCELoss()
    idx1, idx2, target = make_pairs(y_np, classes, n_pairs, rng)
    perm = rng.permutation(len(target))
    idx1, idx2, target = idx1[perm], idx2[perm], target[perm]

    total, n = 0.0, 0
    for b, s in enumerate(range(0, len(target), batch_size)):
        sl = slice(s, s + batch_size)
        a = x[idx1[sl]].to(device, non_blocking=True)
        p = x[idx2[sl]].to(device, non_blocking=True)
        t = torch.from_numpy(target[sl]).to(device)
        optimizer.zero_grad()
        out = model(a, p).squeeze(1)
        loss = criterion(out, t)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(t)
        n += len(t)
        if log_every and b % log_every == 0:
            print(f"  [{s:>6}/{len(target)}] loss {loss.item():.6f}", flush=True)
    return total / n


@torch.no_grad()
def predict_pairs(model, x, idx1, idx2, device, batch_size=1000):
    model.eval()
    scores = []
    for s in range(0, len(idx1), batch_size):
        a = x[idx1[s:s + batch_size]].to(device)
        p = x[idx2[s:s + batch_size]].to(device)
        scores.append(model(a, p).squeeze(1).cpu())
    return torch.cat(scores).numpy()


def evaluate(model, x, pairs, device):
    idx1, idx2, target = pairs
    scores = predict_pairs(model, x, idx1, idx2, device)
    eps = 1e-7
    s = np.clip(scores, eps, 1 - eps)
    loss = float(-np.mean(target * np.log(s) + (1 - target) * np.log(1 - s)))
    acc = float(np.mean((scores > 0.5) == (target == 1)))
    auc = float(roc_auc_score(target, scores))
    return {"loss": loss, "acc": acc, "auc": auc, "scores": scores}


@torch.no_grad()
def embed(model, x, device, batch_size=1000):
    model.eval()
    out = []
    for s in range(0, len(x), batch_size):
        out.append(model.forward_once(x[s:s + batch_size].to(device)).cpu())
    return torch.cat(out).numpy()


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def plot_curves(hist, path, title):
    ep = [h["epoch"] for h in hist]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ep, [h["train_loss"] for h in hist], marker="o", label="train loss")
    for key, lab in [("seen_loss", "test loss (seen classes)"), ("unseen_loss", "test loss (unseen classes)")]:
        if key in hist[0]:
            ax[0].plot(ep, [h[key] for h in hist], marker="o", label=lab)
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("BCE loss"); ax[0].set_yscale("log")
    ax[0].legend(); ax[0].set_title("Loss")
    for key, lab in [("seen_acc", "accuracy (seen)"), ("unseen_acc", "accuracy (unseen)"),
                     ("seen_auc", "ROC-AUC (seen)"), ("unseen_auc", "ROC-AUC (unseen)")]:
        if key in hist[0]:
            ax[1].plot(ep, [h[key] for h in hist], marker="o", label=lab)
    ax[1].set_xlabel("epoch"); ax[1].set_ylabel("score"); ax[1].legend(); ax[1].set_title("Test metrics")
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_hist_roc(results, path, title):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for name, (res, target) in results.items():
        sc = res["scores"]
        ax[0].hist(sc[target == 1], bins=50, alpha=0.5, label=f"{name}: same class")
        ax[0].hist(sc[target == 0], bins=50, alpha=0.5, label=f"{name}: different class")
        fpr, tpr, _ = roc_curve(target, sc)
        ax[1].plot(fpr, tpr, label=f"{name} (AUC={res['auc']:.4f})")
    ax[0].axvline(0.5, color="k", ls="--", lw=1, label="threshold 0.5")
    ax[0].set_yscale("log"); ax[0].set_xlabel("similarity score"); ax[0].set_ylabel("pairs (log)")
    ax[0].legend(fontsize=8); ax[0].set_title("Similarity score distribution")
    ax[1].plot([0, 1], [0, 1], "k--", lw=1)
    ax[1].set_xlabel("false positive rate"); ax[1].set_ylabel("true positive rate")
    ax[1].legend(); ax[1].set_title("ROC curve")
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_tsne(emb, labels, names, holdout, path, title, seed):
    z = TSNE(n_components=2, init="pca", random_state=seed).fit_transform(emb)
    fig, ax = plt.subplots(figsize=(7, 6))
    cmap = plt.get_cmap("tab10")
    for c in np.unique(labels):
        m = labels == c
        unseen = c in holdout
        ax.scatter(z[m, 0], z[m, 1], s=6, color=cmap(int(c)), marker="x" if unseen else "o",
                   label=f"{names[c]}{' (unseen)' if unseen else ''}", alpha=0.7)
    ax.legend(markerscale=2, fontsize=8, loc="best"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_failures(x, y, pairs, scores, names, path, title, k=8):
    idx1, idx2, target = pairs
    pred = scores > 0.5
    wrong = np.where(pred != (target == 1))[0]
    if len(wrong) == 0:
        return 0
    conf = np.abs(scores[wrong] - 0.5)
    pick = wrong[np.argsort(-conf)][:k]           # most confident mistakes
    fig, ax = plt.subplots(2, len(pick), figsize=(1.6 * len(pick), 3.8))
    ax = np.array(ax).reshape(2, -1)
    for j, i in enumerate(pick):
        for r, idx in enumerate((idx1[i], idx2[i])):
            ax[r, j].imshow(x[idx, 0].numpy(), cmap="gray")
            ax[r, j].set_xticks([]); ax[r, j].set_yticks([])
            ax[r, j].set_xlabel(names[int(y[idx])], fontsize=8)
        kind = "same" if target[i] == 1 else "diff"
        ax[0, j].set_title(f"true {kind}\ns={scores[i]:.2f}", fontsize=8)
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    return len(wrong)


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="Siamese network experiments")
    ap.add_argument("--dataset", choices=["mnist", "fashion"], default="mnist")
    ap.add_argument("--head", choices=["concat", "absdiff"], default="concat")
    ap.add_argument("--holdout", default="", help="comma-separated classes left out of training, e.g. 7,8,9")
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.0)
    ap.add_argument("--gamma", type=float, default=0.7)
    ap.add_argument("--train-pairs", type=int, default=60000, help="new random pairs per epoch (main.py uses 60000)")
    ap.add_argument("--test-pairs", type=int, default=10000, help="fixed test pairs per test set")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--data", default="../data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--name", default=None)
    ap.add_argument("--log-every", type=int, default=100)
    args = ap.parse_args()

    holdout = sorted(int(c) for c in args.holdout.split(",") if c.strip() != "")
    name = args.name or f"{args.dataset}_{args.head}" + (f"_holdout{''.join(map(str, holdout))}" if holdout else "")
    out_dir = os.path.join(args.out, name)
    os.makedirs(out_dir, exist_ok=True)

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Run: {name} | device: {device}")

    names = CLASS_NAMES[args.dataset]
    xtr, ytr, xte, yte = load_data(args.dataset, args.data)
    ytr_np, yte_np = ytr.numpy(), yte.numpy()
    seen = [c for c in range(10) if c not in holdout]

    # training pool: only the seen classes
    tr_mask = np.isin(ytr_np, seen)
    xtr_s, ytr_s = xtr[tr_mask], ytr_np[tr_mask]

    # FIXED test pairs (generated once with their own seed, reused every epoch and every run)
    test_rng = np.random.default_rng(12345)
    test_sets = {"seen": make_pairs(yte_np, seen, args.test_pairs, test_rng)}
    if len(holdout) >= 2:
        test_sets["unseen"] = make_pairs(yte_np, holdout, args.test_pairs, test_rng)

    model = SiameseNetwork(args.head).to(device)
    optimizer = torch.optim.Adadelta(model.parameters(), lr=args.lr)
    scheduler = StepLR(optimizer, step_size=1, gamma=args.gamma)

    hist = []
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        tl = train_one_epoch(model, xtr_s, ytr_s, seen, args.train_pairs, args.batch_size,
                             optimizer, device, rng, args.log_every)
        row = {"epoch": epoch, "train_loss": tl}
        for k, pairs in test_sets.items():
            r = evaluate(model, xte, pairs, device)
            row.update({f"{k}_loss": r["loss"], f"{k}_acc": r["acc"], f"{k}_auc": r["auc"]})
        hist.append(row)
        msg = " | ".join(f"{k}={v:.4f}" for k, v in row.items() if k != "epoch")
        print(f"Epoch {epoch:>2}: {msg}", flush=True)
        scheduler.step()
    train_time = time.time() - t0

    torch.save(model.state_dict(), os.path.join(out_dir, "model.pt"))
    with open(os.path.join(out_dir, "metrics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(hist[0].keys()))
        w.writeheader(); w.writerows(hist)

    # ---------------- final evaluation + figures ----------------
    final = {k: (evaluate(model, xte, p, device), p[2]) for k, p in test_sets.items()}
    title = f"{args.dataset} | head={args.head}" + (f" | holdout={holdout}" if holdout else "")
    plot_curves(hist, os.path.join(out_dir, "fig_curves.png"), title)
    plot_hist_roc(final, os.path.join(out_dir, "fig_scores_roc.png"), title)

    sub_rng = np.random.default_rng(0)
    sub = sub_rng.choice(len(xte), size=2000, replace=False)
    emb = embed(model, xte[sub], device)
    plot_tsne(emb, yte_np[sub], names, holdout, os.path.join(out_dir, "fig_tsne.png"),
              f"t-SNE of 512-d embeddings ({title})", args.seed)

    n_wrong = {}
    for k, p in test_sets.items():
        n_wrong[k] = plot_failures(xte, yte_np, p, final[k][0]["scores"], names,
                                   os.path.join(out_dir, f"fig_failures_{k}.png"),
                                   f"Most confident mistakes ({k} classes)")

    summary = {"run": name, "dataset": args.dataset, "head": args.head,
               "holdout": ",".join(map(str, holdout)), "epochs": args.epochs, "seed": args.seed,
               "train_time_s": round(train_time, 1)}
    for k in test_sets:
        r = final[k][0]
        summary.update({f"{k}_acc": round(r["acc"], 4), f"{k}_auc": round(r["auc"], 4),
                        f"{k}_errors": f"{n_wrong[k]}/{len(final[k][1])}"})
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump({**summary, "args": vars(args)}, f, indent=2)

    cols = ["run", "dataset", "head", "holdout", "epochs", "seed", "train_time_s",
            "seen_acc", "seen_auc", "seen_errors", "unseen_acc", "unseen_auc", "unseen_errors"]
    summary_path = os.path.join(args.out, "summary.csv")
    new = not os.path.exists(summary_path)
    with open(summary_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        if new:
            w.writeheader()
        w.writerow({c: summary.get(c, "") for c in cols})

    print("\nFinal:", json.dumps(summary, indent=2))
    print(f"Saved to {out_dir}")


if __name__ == "__main__":
    main()
