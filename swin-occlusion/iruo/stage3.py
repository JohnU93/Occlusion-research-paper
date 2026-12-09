"""Stage 3 residual classifier. Frozen Swin baseline, five-epoch Mixup trial."""
import argparse
import csv
import hashlib
import json
import random
import time
from collections import Counter
from pathlib import Path

MODEL = "swin_base_patch4_window7_224.ms_in1k"
CLASSES = ["person", "bird", "cat", "dog", "horse", "sheep", "cow",
           "elephant", "bear", "zebra", "giraffe", "poultry", "giant_panda",
           "lizard", "parrot", "monkey", "rabbit", "tiger", "fish",
           "turtle", "bicycle", "motorcycle", "airplane"]
NOTES = [
    "Five-epoch exploratory trial from baseline best.pt. Only Stage 3 head is trained.",
    "Clear-only training with Mixup alpha 0.2; SGD 0.001, momentum 0.9, weight decay 0.0001.",
    "Validation selects the branch checkpoint; test lists and transforms match baseline.",
    "Existing reconstructed split and its cross-category video overlap are inherited.",
    "Frozen backbone remains in evaluation mode during branch training.",
]


def read_rows(path):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            name, label = line.rsplit(maxsplit=1)
            label = int(label)
            if label not in range(len(CLASSES)):
                raise ValueError(f"Invalid label in {path}: {line}")
            rows.append((name, label))
    if not rows or len(set(rows)) != len(rows):
        raise ValueError(f"Empty list or duplicate rows: {path}")
    return rows


def video_id(row):
    return int(Path(row[0]).name.split("_", 1)[0])


def prepare_lists(root):
    source = root / "annos_author_audit"
    train = read_rows(source / "train0.txt")
    pairs = {(label, video_id((name, label))) for name, label in train}
    train_videos = {video_id(row) for row in train}
    evaluation, audit = {}, {}
    for level in range(3):
        original = read_rows(source / f"val{level}.txt")
        kept = [row for row in original if (row[1], video_id(row)) not in pairs]
        if not kept:
            raise ValueError(f"No evaluation images remain at level {level}.")
        support = Counter(row[1] for row in kept)
        audit[str(level)] = {
            "original": len(original), "removed_same_category_video": len(original)-len(kept),
            "retained": len(kept),
            "class_counts": {name: support[i] for i, name in enumerate(CLASSES)},
            "remaining_cross_category_shared_videos": sorted(train_videos & {video_id(row) for row in kept}),
        }
        evaluation[level] = kept
    if {row[1] for row in train} != set(range(23)):
        raise ValueError("Training list does not contain all 23 classes.")
    for row in train + [r for rows in evaluation.values() for r in rows]:
        if not (root / "images" / row[0]).is_file():
            raise FileNotFoundError(root / "images" / row[0])
    return train, evaluation, audit


def split_validation(rows):
    counts = Counter(label for _, label in rows)
    videos = {}
    for row in rows:
        videos.setdefault(video_id(row), Counter())[row[1]] += 1
    ids = sorted(videos)
    random.Random(42).shuffle(ids)
    chosen = set()
    for vid in ids:
        if all(counts[label] > n for label, n in videos[vid].items()):
            chosen.add(vid)
            counts.subtract(videos[vid])
        if len(chosen) >= max(1, round(len(ids) * 0.10)):
            break
    if not chosen:
        raise ValueError("Insufficient videos for a validation split.")
    return ([row for row in rows if video_id(row) not in chosen],
            [row for row in rows if video_id(row) in chosen])


def fingerprint(rows):
    return hashlib.sha256("\n".join(f"{p} {y}" for p, y in rows).encode()).hexdigest()


def dump_json(path, data):
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


# Loaded only when executing, so split logic can be tested without PyTorch.
def load_dependencies():
    global torch, np, timm, Image, TF, Dataset, DataLoader, tqdm
    import torch
    import numpy as np
    import timm
    from PIL import Image
    from torchvision.transforms import functional as TF
    from torch.utils.data import Dataset, DataLoader
    from tqdm import tqdm


# Plain top-level class is picklable for Windows DataLoader workers.
class Crops:
    def __init__(self, root, rows, mean, std, training=False, pattern=None):
        self.root, self.rows = root, rows
        self.mean, self.std = mean, std
        self.training, self.pattern = training, pattern

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        # Spawned Windows workers import this module without running main().
        if "torch" not in globals():
            load_dependencies()
        name, label = self.rows[index]
        with Image.open(self.root / name) as source:
            image = source.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC)
        if self.training and random.random() < 0.5:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if self.pattern:
            percent, cell = self.pattern
            tiles = {25: [[1, 0], [0, 0]], 50: [[1, 0], [0, 1]], 75: [[1, 1], [0, 1]]}
            tile = np.repeat(np.repeat(np.array(tiles[percent], dtype=bool), cell, 0), cell, 1)
            repeats = (224 + 2*cell - 1) // (2*cell)
            mask = np.tile(tile, (repeats, repeats))[:224, :224]
            pixels = np.array(image)
            pixels[mask] = 127
            image = Image.fromarray(pixels)
        return TF.normalize(TF.to_tensor(image), self.mean, self.std), label


def loader(args, rows, mean, std, training=False, pattern=None):
    dataset = Crops(args.root / "images", rows, mean, std, training, pattern)
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=training,
                      num_workers=args.workers, pin_memory=True,
                      persistent_workers=False)


def evaluate(model, batches):
    model.eval()
    matrix = torch.zeros((23, 23), dtype=torch.int64, device="cuda")
    with torch.inference_mode():
        for images, labels in tqdm(batches, desc="Evaluation", leave=False):
            images, labels = images.cuda(non_blocking=True), labels.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                output = model(images)
            predictions = output.argmax(1)
            matrix += torch.bincount(labels*23+predictions, minlength=23*23).reshape(23, 23)
    matrix = matrix.cpu()
    support = matrix.sum(1)
    correct = matrix.diag()
    return {"images": int(support.sum()),
            "top1": float(correct.sum()/support.sum()),
            "macro_accuracy_present_classes": float((correct[support>0]/support[support>0]).mean()),
            "per_class": {name: {"images": int(support[i]),
                                 "accuracy": float(correct[i]/support[i]) if support[i] else None}
                          for i, name in enumerate(CLASSES)},
            "confusion_matrix": matrix.tolist()}


def attach_stage3(backbone):
    class Stage3Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.swin = backbone
            self.swin.requires_grad_(False)
            self.swin.eval()
            self.branch = torch.nn.Linear(512, 23)
            torch.nn.init.zeros_(self.branch.weight)
            torch.nn.init.zeros_(self.branch.bias)
            self.features = None
            self.swin.layers[2].blocks[-1].register_forward_hook(self.capture)

        def capture(self, module, inputs, output):
            self.features = output

        def forward(self, images):
            self.swin.eval()
            with torch.no_grad():
                original = self.swin(images)
            if self.features.shape[1:] != (14, 14, 512):
                raise ValueError(f"Unexpected Stage 3 shape: {self.features.shape}")
            pooled = self.features.mean(dim=(1, 2))
            return original + self.branch(pooled)

    return Stage3Model()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["check", "train", "eval"])
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent / "IRUO")
    parser.add_argument("--run", choices=["mixup"], default="mixup")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--accum", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--diffuse", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.accum) < 1 or args.workers < 0 or args.lr <= 0:
        parser.error("Invalid training settings.")
    args.root = args.root.resolve()
    train, evaluation, audit = prepare_lists(args.root)
    train, validation = split_validation(train)
    print("Train / validation crops:", len(train), len(validation))
    print("Natural test crops:", {k: len(v) for k, v in evaluation.items()})
    if args.mode == "check":
        print("Dataset check passed.")
        return
    load_dependencies()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Activate the occlusion environment.")
    torch.set_num_threads(4)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    baseline_dir = args.root / "runs_swin_replication" / "mixup"
    baseline_path = baseline_dir / "best.pt"
    source = torch.load(baseline_path, map_location="cpu", weights_only=True)
    baseline_protocol = json.loads((baseline_dir / "protocol.json").read_text())
    if source["train_hash"] != fingerprint(train):
        raise ValueError("Training split differs from baseline.")
    if baseline_protocol["validation_hash"] != fingerprint(validation):
        raise ValueError("Validation split differs from baseline.")
    for level, rows in evaluation.items():
        if baseline_protocol["evaluation_hashes"][str(level)] != fingerprint(rows):
            raise ValueError("Evaluation split differs from baseline.")
    source_hash = hashlib.sha256(baseline_path.read_bytes()).hexdigest()
    output = args.root / "runs_swin_stage3"
    checkpoint = output / ("best.pt" if args.mode == "eval" else "last.pt")
    if args.mode == "train" and output.exists() and not args.resume:
        raise FileExistsError(f"Run exists: {output}. Use --resume to continue it.")
    if (args.mode == "eval" or args.resume) and not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    output.mkdir(parents=True, exist_ok=True)
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    print("Clear training crops:", len(train), flush=True)
    for level, info in audit.items():
        print(f"Eval {level}: {info['retained']} retained; {info['removed_same_category_video']} overlaps removed", flush=True)
        missing = [name for name, count in info['class_counts'].items() if count == 0]
        if missing:
            print("WARNING: no remaining evaluation crops for:", ", ".join(missing))
    print("Protocol: author-informed initial run; see protocol.json for departures.", flush=True)
    model = timm.create_model(MODEL, pretrained=False, num_classes=23)
    cfg = timm.data.resolve_model_data_config(model)
    mean, std = cfg["mean"], cfg["std"]
    model.load_state_dict(source["model"])
    del source
    model = attach_stage3(model).cuda()
    with torch.no_grad():
        sample = torch.zeros(1, 3, 224, 224, device="cuda")
        combined = model(sample)
        original = model.swin(sample)
        assert torch.equal(combined, original), "Initial scores differ."
    print("Zero-branch check passed. Trainable parameters: 11799.")
    signature = fingerprint(train)
    state = None
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["train_hash"] != signature or state["model_name"] != MODEL or state["run"] != args.run:
            raise ValueError("Checkpoint does not match data/model/run.")
        if state["baseline_hash"] != source_hash:
            raise ValueError("Baseline checkpoint changed since this trial.")
        model.load_state_dict(state["model"])
    protocol = {"settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "model": MODEL, "train_hash": signature, "validation_hash": fingerprint(validation),
                "evaluation_hashes": {str(k): fingerprint(v) for k, v in evaluation.items()},
                "torch": str(torch.__version__), "timm": timm.__version__,
                "baseline_hash": source_hash, "architecture": "Frozen Swin plus pooled Stage 3 linear residual", "class_names": CLASSES, "mean": mean, "std": std, "notes": NOTES}
    if args.mode == "train":
        dump_json(output / "protocol.json", protocol)
        dump_json(output / "split_audit.json", audit)
        for name, rows in [("train", train), ("validation", validation)]:
            (output / f"{name}.txt").write_text("".join(f"{p} {y}\n" for p, y in rows), encoding="utf-8")
        for level, rows in evaluation.items():
            (output / f"eval{level}_filtered.txt").write_text("".join(f"{p} {y}\n" for p, y in rows), encoding="utf-8")
        optimizer = torch.optim.SGD(model.branch.parameters(), lr=args.lr, momentum=0.9, weight_decay=0.0001)
        scaler = torch.amp.GradScaler("cuda")
        start = 0
        history = []
        if state:
            optimizer.load_state_dict(state["optimizer"])
            scaler.load_state_dict(state["scaler"])
            start, history = state["epoch"], state["history"]
            # Re-seed resumed epoch deterministically; not bitwise continuation.
            for group in optimizer.param_groups:
                group["lr"] = args.lr
        del state
        batches = loader(args, train, mean, std, training=True)
        validation_batches = loader(args, validation, mean, std)
        best = max((item["validation_top1"] for item in history), default=-1.0)
        for epoch in range(start, args.epochs):
            random.seed(args.seed+epoch); np.random.seed(args.seed+epoch)
            torch.manual_seed(args.seed+epoch)
            model.train()
            began = time.perf_counter()
            total_loss = 0.0
            seen = 0
            optimizer.zero_grad(set_to_none=True)
            bar = tqdm(batches, desc=f"{args.run} epoch {epoch+1}/{args.epochs}")
            for step, (images, labels) in enumerate(bar):
                images, labels = images.cuda(non_blocking=True), labels.cuda(non_blocking=True)
                lam, other = 1.0, labels
                if args.run == "mixup":
                    lam = float(np.random.beta(0.2, 0.2))
                    perm = torch.randperm(images.shape[0], device="cuda")
                    images = lam*images + (1-lam)*images[perm]
                    other = labels[perm]
                group_start = (step//args.accum)*args.accum
                # Weight by examples, including the final shorter batch/group.
                group_examples = min(args.accum*args.batch_size, len(train)-group_start*args.batch_size)
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = model(images)
                    loss = lam*torch.nn.functional.cross_entropy(logits, labels)
                    if args.run == "mixup":
                        loss = loss + (1-lam)*torch.nn.functional.cross_entropy(logits, other)
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite loss; stop and report the output.")
                scaler.scale(loss * images.shape[0]/group_examples).backward()
                if (step+1) % args.accum == 0 or step+1 == len(batches):
                    scaler.step(optimizer); scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                seen += images.shape[0]
                total_loss += float(loss.detach())*images.shape[0]
                bar.set_postfix(loss=f"{total_loss/seen:.4f}")
            score = evaluate(model, validation_batches)["top1"]
            if score > best:
                best = score
                temp_best = output / "best.tmp"
                torch.save(dict(model=model.state_dict(), epoch=epoch+1, model_name=MODEL, run=args.run, train_hash=signature, baseline_hash=source_hash), temp_best)
                temp_best.replace(output / "best.pt")
            print(f"Validation top-1 {score:.2%}, best {best:.2%}")
            elapsed = time.perf_counter()-began
            history.append({"epoch": epoch+1, "validation_top1": score, "loss": total_loss/seen, "seconds": elapsed})
            temporary = output / "last.tmp"
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "scaler": scaler.state_dict(), "epoch": epoch+1, "history": history,
                        "model_name": MODEL, "run": args.run, "train_hash": signature, "baseline_hash": source_hash}, temporary)
            temporary.replace(checkpoint)
            dump_json(output / "training_history.json", history)
            print(f"Saved epoch {epoch+1}; {elapsed/60:.1f} minutes. Checkpoint: {checkpoint}", flush=True)
        print("Training finished. Run eval separately; no test results used to choose checkpoint.")
    else:
        completed_epoch = state["epoch"]
        del state
        results = {"run": args.run, "epoch": completed_epoch, "protocol": protocol, "results": {}}
        tests = [(f"natural_{level}", rows, None) for level, rows in evaluation.items()]
        if args.diffuse:
            tests += [(f"diffuse_{percent}pct_{cell}px", evaluation[0], (percent, cell))
                      for percent in (25, 50, 75) for cell in (1, 2, 4, 8, 16)]
        result_path = output / ("evaluation_diffuse.json" if args.diffuse else "evaluation_natural.json")
        for name, rows, pattern in tests:
            metrics = evaluate(model, loader(args, rows, mean, std, pattern=pattern))
            results["results"][name] = metrics
            dump_json(result_path, results)
            print(f"{name}: top-1={100*metrics['top1']:.2f}%; n={metrics['images']}", flush=True)
        csv_path = result_path.with_suffix(".csv")
        with csv_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["condition", "images", "top1_percent", "macro_percent_present_classes"])
            for name, metrics in results["results"].items():
                writer.writerow([name, metrics["images"], 100*metrics["top1"], 100*metrics["macro_accuracy_present_classes"]])
        print("Saved:", result_path, "and", csv_path)


if __name__ == "__main__":
    main()
