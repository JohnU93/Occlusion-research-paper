"""Matched five-epoch continuation: original Swin versus learned attention pooling.
Requires baseline.py beside this file. Uses the baseline's saved split lists.
"""
import argparse
import csv
import sys
import hashlib
import json
import random
from pathlib import Path
import baseline as base


def seed_everything(seed):
    random.seed(seed)
    base.np.random.seed(seed)
    base.torch.manual_seed(seed)
    base.torch.cuda.manual_seed_all(seed)


def atomic_save(value, path):
    temporary = path.with_suffix(".tmp")
    base.torch.save(value, temporary)
    temporary.replace(path)


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def data_and_source(root):
    folder = root / "runs_swin_replication" / "mixup"
    protocol = json.loads((folder / "protocol.json").read_text())
    rows = {"train": base.read_rows(folder / "train.txt"),
            "validation": base.read_rows(folder / "validation.txt")}
    for level in range(3):
        rows[f"natural_{level}"] = base.read_rows(folder / f"eval{level}_filtered.txt")
    expected = {"train": protocol["train_hash"],
                "validation": protocol["validation_hash"]}
    expected.update({f"natural_{k}": v for k, v in protocol["evaluation_hashes"].items()})
    for name, values in rows.items():
        if base.fingerprint(values) != expected[name]:
            raise ValueError(f"Changed baseline list: {name}")
        for filename, label in values:
            if not (root / "images" / filename).is_file():
                raise FileNotFoundError(root / "images" / filename)
    if {base.video_id(r) for r in rows["train"]} & {base.video_id(r) for r in rows["validation"]}:
        raise ValueError("Training and validation videos overlap.")
    return rows, folder / "best.pt", protocol


def make_attention_model(backbone):
    torch = base.torch

    class AttentionSwin(torch.nn.Module):
        def __init__(self, backbone):
            super().__init__()
            self.backbone = backbone
            channels = backbone.num_features
            self.scorer = torch.nn.Sequential(
                torch.nn.Linear(channels, 128), torch.nn.Tanh(),
                torch.nn.Linear(128, 1, bias=False))
            # Zero scores -> uniform softmax -> original average pooling.
            # First layer stays randomly initialized to permit learning.
            torch.nn.init.zeros_(self.scorer[-1].weight)

        def pool_features(self, features):
            if features.ndim != 4 or features.shape[-1] != self.backbone.num_features:
                raise RuntimeError("Expected timm Swin NHWC feature layout.")
            tokens = features.flatten(1, 2)
            scores = self.scorer(tokens).float()
            weights = scores.softmax(dim=1)
            pooled = (tokens.float() * weights).sum(dim=1)
            return pooled.to(features.dtype)[:, None, None, :]

        def forward(self, images):
            features = self.backbone.forward_features(images)
            # Retain the original head, dropout and classifier. Its average
            # pooling acts on a 1x1 grid, so it leaves our weighted sum intact.
            return self.backbone.forward_head(self.pool_features(features))

    return AttentionSwin(backbone)


def build_model(source, variant):
    if variant not in ("control", "attention"):
        raise ValueError(f"Unknown variant: {variant}")
    model = base.timm.create_model(base.MODEL, pretrained=False, num_classes=23)
    model.load_state_dict(source["model"])
    return make_attention_model(model) if variant == "attention" else model


def verify_initialization(source):
    torch = base.torch
    original = build_model(source, "control").eval()
    sample = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        expected = original(sample)
    model = make_attention_model(original).eval()
    with torch.no_grad():
        actual = model(sample)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
    assert actual.shape == (1, 23)
    features = torch.randn(2, 7, 7, original.num_features)
    pooled = model.pool_features(features)
    torch.testing.assert_close(pooled[:, 0, 0], features.mean((1, 2)), rtol=1e-4, atol=1e-6)
    model.backbone.forward_head(pooled).square().mean().backward()
    assert model.scorer[-1].weight.grad.abs().sum().item() > 0
    # Verify trained scoring affects pooling and checkpoint round-tripping.
    with torch.no_grad():
        model.scorer[-1].weight.add_(0.1 * model.scorer[-1].weight.grad)
    changed = model.pool_features(features)
    assert not torch.equal(changed, pooled)
    import io
    buffer = io.BytesIO()
    torch.save(model.scorer.state_dict(), buffer)
    buffer.seek(0)
    model.scorer.load_state_dict(torch.load(buffer, weights_only=True))
    torch.testing.assert_close(model.pool_features(features), changed)
    print("Verified: identical initial logits, uniform pooling, trainable scores, save/load.")


def train_variant(args, variant, rows, source, signature, normalization):
    torch = base.torch
    folder = args.root / "runs_swin_attention" / variant
    last = folder / "last.pt"
    if folder.exists() and not args.resume:
        raise FileExistsError(f"{folder} exists. Use --resume.")
    if args.resume and folder.exists() and not last.exists():
        raise FileNotFoundError(f"No completed epoch to resume in {folder}.")
    folder.mkdir(parents=True, exist_ok=True)
    settings = dict(variant=variant, source_hash=signature, epochs=args.epochs, lr=args.lr, seed=args.seed,
                    batch_size=args.batch_size, accum=args.accum, workers=args.workers,
                    split_hashes={k: base.fingerprint(v) for k, v in rows.items()})
    seed_everything(args.seed)
    model = build_model(source, variant).cuda()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=0.0001)
    scaler = torch.amp.GradScaler("cuda")
    history, start = [], 0
    best = -1.0
    if last.exists():
        saved = torch.load(last, map_location="cpu", weights_only=True)
        if saved["settings"] != settings:
            raise ValueError("Resume settings or data differ from saved run.")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        start, history, best = saved["epoch"], saved["history"], saved["best"]
        del saved
    mean, std = normalization
    base.dump_json(folder / "protocol.json", dict(settings=settings, epochs=args.epochs,
        model=base.MODEL, mean=mean, std=std, torch=str(torch.__version__),
        timm=base.timm.__version__, initialization="Baseline weights; attention final scoring layer zero for uniform pooling",
        selection="Highest clear validation top-1; first epoch wins ties",
        training="All parameters trainable; Mixup alpha 0.2; constant SGD learning rate",
        limitation="Inherited reconstructed split includes possible cross-category train/test video overlap"))
    validation = base.loader(args, rows["validation"], mean, std)
    for epoch in range(start, args.epochs):
        seed_everything(args.seed + epoch)
        batches = base.loader(args, rows["train"], mean, std, training=True)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total, seen = 0.0, 0
        for step, (images, labels) in enumerate(base.tqdm(batches, desc=f"{variant} {epoch+1}/{args.epochs}")):
            images, labels = images.cuda(), labels.cuda()
            lam = float(base.np.random.beta(0.2, 0.2))
            perm = torch.randperm(len(labels), device="cuda")
            mixed = lam * images + (1-lam) * images[perm]
            group_start = (step // args.accum) * args.accum * args.batch_size
            group_size = min(args.accum * args.batch_size, len(rows["train"]) - group_start)
            with torch.autocast("cuda", dtype=torch.float16):
                scores = model(mixed)
                loss = lam * torch.nn.functional.cross_entropy(scores, labels)
                loss += (1-lam) * torch.nn.functional.cross_entropy(scores, labels[perm])
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss.")
            scaler.scale(loss * len(labels) / group_size).backward()
            if (step+1) % args.accum == 0 or step+1 == len(batches):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            total += loss.item() * len(labels)
            seen += len(labels)
        score = base.evaluate(model, validation)["top1"]
        history.append(dict(epoch=epoch+1, loss=total/seen, validation_top1=score))
        state = dict(model=model.state_dict(), settings=settings, epoch=epoch+1)
        if score > best:
            best = score
            atomic_save(state, folder / "best.pt")
        state.update(optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                     history=history, best=best)
        atomic_save(state, last)
        base.dump_json(folder / "history.json", history)
        print(f"{variant}: validation {score:.2%}, best {best:.2%}", flush=True)
    del model, optimizer, scaler
    torch.cuda.empty_cache()


def train(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parent / "IRUO")
    p.add_argument("--variant", choices=["both", "control", "attention"], default="both")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=0.0001)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--self-test", action="store_true", help="CPU architecture checks; no dataset/checkpoint needed")
    args = p.parse_args(argv)
    if min(args.epochs, args.batch_size, args.accum) < 1 or args.workers < 0 or args.lr <= 0:
        p.error("Invalid training settings.")
    base.load_dependencies()
    base.torch.set_num_threads(4)
    if args.self_test:
        random_model = base.timm.create_model(base.MODEL, pretrained=False, num_classes=23)
        verify_initialization({"model": random_model.state_dict()})
        return
    rows, path, protocol = data_and_source(args.root)
    source = base.torch.load(path, map_location="cpu", weights_only=True)
    if source["model_name"] != base.MODEL or source["train_hash"] != base.fingerprint(rows["train"]):
        raise ValueError("Baseline checkpoint does not match the saved data/model.")
    verify_initialization(source)
    if args.check_only:
        return
    if not base.torch.cuda.is_available():
        raise RuntimeError("CUDA required. Activate the occlusion environment.")
    print(f"Starting from baseline best.pt, original epoch {source.get('epoch', 'unknown')}. "
          f"Running {args.epochs} ADDITIONAL epochs per model.", flush=True)
    variants = ["control", "attention"] if args.variant == "both" else [args.variant]
    signature = file_hash(path)
    for variant in variants:
        train_variant(args, variant, rows, source, signature, (protocol["mean"], protocol["std"]))


def evaluate(argv):
    parser = argparse.ArgumentParser(description="Evaluate the baseline, control, and attention checkpoints.")
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent / 'IRUO')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.workers < 0:
        parser.error('Invalid batch size or worker count.')
    base.load_dependencies()
    torch = base.torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required. Activate the occlusion environment.')
    rows, source_path, protocol = data_and_source(args.root)
    source = torch.load(source_path, map_location='cpu', weights_only=True)
    signature = file_hash(source_path)
    output = args.root / 'runs_swin_attention'
    checkpoints = {}
    for variant in ('control', 'attention'):
        path = output / variant / 'best.pt'
        saved = torch.load(path, map_location='cpu', weights_only=True)
        settings = saved['settings']
        if settings['source_hash'] != signature or settings['variant'] != variant:
            raise ValueError(f'Wrong checkpoint source or variant: {path}')
        if settings['split_hashes'] != {k: base.fingerprint(v) for k, v in rows.items()}:
            raise ValueError(f'Checkpoint data differ: {path}')
        checkpoints[variant] = saved
    a, b = [checkpoints[v]['settings'] for v in ('control', 'attention')]
    if {k: v for k, v in a.items() if k != 'variant'} != {k: v for k, v in b.items() if k != 'variant'}:
        raise ValueError('Control and attention training settings differ.')
    tests = [(f'natural_{k}', rows[f'natural_{k}'], None) for k in range(3)]
    tests += [(f'diffuse_{percent}pct_{cell}px', rows['natural_0'], (percent, cell))
              for percent in (25, 50, 75) for cell in (1, 2, 4, 8, 16)]
    results = {}
    for variant in ('baseline', 'control', 'attention'):
        model = build_model(source, 'attention' if variant == 'attention' else 'control')
        if variant != 'baseline':
            model.load_state_dict(checkpoints[variant]['model'])
        model = model.cuda().eval()
        results[variant] = {}
        for name, test_rows, pattern in tests:
            metrics = base.evaluate(model, base.loader(args, test_rows, protocol['mean'], protocol['std'], pattern=pattern))
            results[variant][name] = metrics
            print(f'{variant}: {name}: {metrics["top1"]:.2%}', flush=True)
            base.dump_json(output / f'evaluation_{variant}.json', results[variant])
        del model
        torch.cuda.empty_cache()
    records = []
    for name, _, _ in tests:
        scores = {v: 100 * results[v][name]['top1'] for v in results}
        records.append(dict(condition=name, images=results['baseline'][name]['images'],
                            baseline_top1_pct=scores['baseline'], control_top1_pct=scores['control'],
                            attention_top1_pct=scores['attention'],
                            attention_minus_control_pp=scores['attention']-scores['control'],
                            attention_minus_baseline_pp=scores['attention']-scores['baseline']))
    with (output / 'comparison.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    base.dump_json(output / 'evaluation_protocol.json', dict(
        source_sha256=signature, selected_epochs={v: c['epoch'] for v, c in checkpoints.items()},
        selection='Best clear validation top-1 for each model',
        diffuse='Gray 127 periodic masks on natural_0; coverage 25/50/75%, cells 1/2/4/8/16 pixels',
        comparison='Primary architectural comparison: attention minus matched control, percentage points',
        note='Single seed; descriptive differences do not establish statistical significance'))
    print(f'Saved comparison: {output / "comparison.csv"}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["train", "eval"])
    args = parser.parse_args(sys.argv[1:2])
    if args.action == "train":
        train(sys.argv[2:])
    else:
        evaluate(sys.argv[2:])


if __name__ == "__main__":
    main()
