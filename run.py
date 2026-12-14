"""Train or evaluate one direct pair classifier. Run from the repository root."""
import argparse
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path

import lmdb
import numpy as np
import torch
from torch.utils.data import DataLoader

from dataloader import GraphPairs, MODES, get_amino_dgl_graph, read_pairs
from joint_msm_own_refinement import joint_model
from utils import capture_rng, collate_dgl, evaluat_metrics, restore_rng, set_seed


def save(obj, path):
    tmp = path.with_suffix(".part")
    torch.save(obj, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    rows = []
    for _, a, b, _, _, y in loader:
        rows.append((model(a.to(device), b.to(device), None, None).cpu(), y))
    logits, labels = (torch.cat(v) for v in zip(*rows))
    if not torch.isfinite(logits).all():
        raise ValueError("Non-finite predictions")
    return logits, labels


def train(model, cfg, out, loaders, device, resume, signature):
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["pretrain_learning_rate"],
                            weight_decay=cfg["pretrain_weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.8, patience=5, min_lr=5e-6)
    first, best, stale, best_epoch = 1, -1., 0, 0
    if resume:
        ck = torch.load(out / "last.pt", map_location="cpu")
        if signature != ck["signature"]:
            raise ValueError("Configuration or input data changed")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        restore_rng(ck["rng"])
        first, best = ck["epoch"] + 1, ck["best"]
        stale, best_epoch = ck["stale"], ck["best_epoch"]
        del ck
    for epoch in range(first, cfg["pretrain_epoch"] + 1):
        if stale >= cfg["pretrain_patience"]:
            break
        model.train()
        losses = []
        for _, a, b, _, _, y in loaders["train"]:
            opt.zero_grad(set_to_none=True)
            logits = model(a.to(device), b.to(device), None, None)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y.to(device))
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            loss.backward()
            opt.step()
            losses.append(loss.item())
            del logits, loss
            if device.type == "cuda":
                torch.cuda.empty_cache()
        mean_loss = sum(losses) / len(losses)
        sched.step(mean_loss)
        # Keep the original validation rule to reproduce checkpoint selection.
        score = evaluat_metrics(*predict(model, loaders["val"], device))
        if score >= best:
            best, best_epoch, stale = score, epoch, 0
            save(dict(model=model.state_dict(), epoch=epoch, signature=signature), out / "best.pt")
        else:
            stale += 1
        save(dict(model=model.state_dict(), optimizer=opt.state_dict(),
                  scheduler=sched.state_dict(), rng=capture_rng(), signature=signature,
                  epoch=epoch, best=best, stale=stale, best_epoch=best_epoch), out / "last.pt")
        print(f"epoch={epoch} loss={mean_loss:.6f} val_micro_f1={score:.6f} best_epoch={best_epoch}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["prepare", "check", "train", "test"])
    p.add_argument("--dataset", required=True, choices=["SHS27k", "SHS148k"])
    p.add_argument("--split", default="random", choices=["random", "bfs", "dfs"])
    p.add_argument("--seed", type=int, default=1111)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--output", type=Path, default=Path("runs"))
    p.add_argument("--resume", action="store_true")
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args()
    if args.resume and args.stage != "train":
        p.error("--resume applies only to train")
    if args.threads < 1:
        p.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    ds = args.dataset
    folder = args.data / ds
    cache = folder / f"{ds}_protein_amino_graphs_all_lmdb"
    if args.stage == "prepare":
        if args.data.resolve() != Path("data").resolve():
            p.error("The graph builder uses data/ under the working directory")
        get_amino_dgl_graph(folder / f"amino_protein.rball.edges.{ds}.npy",
                            folder / f"amino_protein.knn.edges.{ds}.npy", ds, "all")
        return
    cfg = json.loads((Path(__file__).parent / "configs" / f"{ds}_{args.split}.json").read_text())
    cfg["seed"] = args.seed
    pairs, labels, parts = read_pairs(args.data, ds, args.split)
    digest = hashlib.sha256(pairs.tobytes() + labels.tobytes() + json.dumps(parts, sort_keys=True).encode())
    digest.update((folder / f"protein.{ds}.sequences.dictionary.csv").read_bytes())
    signature = {"config": cfg, "input_digest": digest.hexdigest()}
    out = args.output / ds / args.split / f"seed{args.seed}"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with contextlib.ExitStack() as stack:
        env = lmdb.open(str(cache), readonly=True, lock=False, create=False)
        stack.callback(env.close)
        def loader(name):
            data = GraphPairs(env, pairs, labels, parts[name + "_index"])
            return DataLoader(data, batch_size=cfg["pretrain_batch_size"],
                              shuffle=name == "train", collate_fn=collate_dgl, num_workers=0)
        if args.stage == "check":
            print(ds, args.split, {k: len(v) for k, v in parts.items()})
            batch = next(iter(loader("val")))
            print("Validation batch:", batch[-1].shape, "graph nodes:", batch[1].num_nodes())
            return
        if args.stage == "train":
            out.mkdir(parents=True, exist_ok=True)
        lock = stack.enter_context((out / ".lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        set_seed(args.seed)
        model = joint_model(cfg).to(device)
        if args.stage == "train":
            if not args.resume and any((out / f).exists() for f in ["best.pt", "last.pt"]):
                p.error("Run already exists. Use --resume or choose another --output.")
            train(model, cfg, out, {k: loader(k) for k in ("train", "val")},
                  device, args.resume, signature)
            return
        ck = torch.load(out / "best.pt", map_location="cpu")
        if ck["signature"] != signature:
            raise ValueError("Checkpoint does not match configuration and data")
        model.load_state_dict(ck["model"])
        logits, truth = predict(model, loader("test"), device)
        pred = logits > 0
        score = 2 * (pred & truth.bool()).sum().item() / (pred.sum() + truth.sum()).item()
        tmp = out / "test.part.npz"
        np.savez_compressed(tmp, scores=logits.numpy(), labels=truth.numpy(),
                            predictions=pred.numpy(), pair_indices=parts["test_index"],
                            modes=MODES, kind="logits", epoch=ck["epoch"], micro_f1=score)
        os.replace(tmp, out / "test_predictions.npz")
        print(f"test_micro_f1={100*score:.4f}% epoch={ck['epoch']}")


if __name__ == "__main__":
    torch.set_num_interop_threads(1)
    main()
