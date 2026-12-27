"""TimeFreqNet offline experiments and optional model export for 256-Hz MAT inputs."""
import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch
from scipy.io import loadmat
from scipy.signal import butter, filtfilt
from torch.utils.data import DataLoader, TensorDataset

from mymodel import TimeFreqNet

SEED = 3407
FS = 256
WINDOWS = (0.5, 0.75, 1.0, 1.25)
STARTS = (128, 192, 256, 320, 384)
SUBJECTS = range(1, 11)
MANIFEST = Path(__file__).with_name("splits.csv")


def seed_run():
    """Seed once per experiment, keeping a continuous torch stream across folds."""
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def read_subject(path, dataset, seconds=1.0, *, jitter=False, blocks=15):
    """Filter complete trials, then cut five consecutive windows from each trial."""
    if dataset == 1:
        raw = loadmat(path, variable_names=["eeg"])["eeg"].transpose(3, 0, 1, 2)
        if jitter:
            raw = raw.astype(np.float32)  # The separate Table 5 pipeline cast earlier.
        expected = (15, 12, 8, 1114)
        y = np.tile(np.arange(12), (15, 1))
        low = 8.
    else:
        mat = loadmat(path, variable_names=["data_struct", "label_struct"])
        raw = mat["data_struct"]
        expected = (blocks, 20, 9, 1024)
        labels = mat["label_struct"].reshape(blocks, 20)
        if not np.all(np.sort(labels, axis=1) == np.arange(1, 21)):
            raise ValueError(f"{path.name} requires one trial per label 1..20 per block")
        y = labels.astype(np.int64) - 1
        low = 5.

    if raw.shape != expected or not np.isfinite(raw).all():
        raise ValueError(f"{path.name} requires finite data of shape {expected}")
    b, a = butter(4, np.array([low, 80.]) / (FS / 2), btype="bandpass")
    filtered = filtfilt(b, a, raw, axis=-1)
    blocks, targets, channels, _ = raw.shape
    samples = int(FS * seconds)
    x = np.empty((blocks, targets, len(STARTS), channels, samples), dtype=np.float32)
    for i, start in enumerate(STARTS):
        x[:, :, i] = filtered[..., start:start + samples]
    y = np.repeat(y, len(STARTS), axis=1)
    if dataset == 1:
        return x.reshape(-1, channels, samples), y.ravel()
    # Dataset 2 only. Normalize each channel within its own window.
    x = x - x.mean(axis=-1, keepdims=True)
    x = x / (x.std(axis=-1, keepdims=True) + 1e-6)
    return x.reshape(blocks, -1, channels, samples), y


def read_dataset(folder, dataset, seconds=1.0, *, jitter=False):
    pairs = [read_subject(folder / f"s{s}.mat", dataset, seconds, jitter=jitter)
             for s in SUBJECTS]
    x, y = zip(*pairs)
    return np.array(x, dtype=np.float32, order="F"), np.array(y, dtype=np.int64)


def split_rows():
    """Reconstruct Table 4 from the original shuffle order. All CSV IDs are one-based."""
    rng = random.Random(SEED)
    yield ["Seed", "SubjectID", "NBlocks", "RepeatID", "AdaptationBlocks", "TestBlocks"]
    for subject in SUBJECTS:
        for n in range(6):
            for repeat in range(1, 4):
                # Even at n=0, three permutations of all test blocks were drawn.
                blocks = list(range(1, 16))
                rng.shuffle(blocks)
                yield [str(SEED), str(subject), str(n), str(repeat),
                       " ".join(map(str, blocks[:n])), " ".join(map(str, blocks[n:]))]


def load_splits():
    with MANIFEST.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.reader(stream))
    if rows != list(split_rows()):
        raise ValueError("splits.csv differs from the seed-3407 reconstruction")
    splits = {s: [] for s in SUBJECTS}
    for _, subject, n, repeat, adapt, test in rows[1:]:
        train_ids = [int(i) - 1 for i in adapt.split()]
        test_ids = [int(i) - 1 for i in test.split()]
        splits[int(subject)].append((int(n), int(repeat), train_ids, test_ids))
    return splits


def loso_train(x, y, held_out):
    indices = [s - 1 for s in SUBJECTS if s != held_out]
    return np.concatenate([x[i] for i in indices]), np.concatenate([y[i] for i in indices])


def loader(x, y, batch_size, shuffle):
    windows = torch.tensor(x.reshape(-1, *x.shape[-2:]), dtype=torch.float32)
    labels = torch.tensor(y.reshape(-1), dtype=torch.long)
    return DataLoader(TensorDataset(windows, labels), batch_size=batch_size, shuffle=shuffle)


def fit(model, x, y, device, epochs, batch_size):
    batches = loader(x, y, batch_size, shuffle=True)
    model.to(device).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0001)
    criterion = torch.nn.CrossEntropyLoss()
    for _ in range(epochs):
        for xb, yb in batches:
            optimizer.zero_grad()
            loss = criterion(model(xb.to(device)), yb.to(device))
            loss.backward()
            optimizer.step()


@torch.no_grad()
def count_correct(model, x, y, device, *, shuffle):
    model.to(device).eval()
    correct = 0
    for xb, yb in loader(x, y, 128, shuffle):
        correct += (model(xb.to(device)).argmax(1).cpu() == yb).sum().item()
    return correct


@torch.no_grad()
def score_jitter(model, x, y, device):
    # Table 5 used ordered slices without creating a test DataLoader iterator.
    model.eval()
    x = np.ascontiguousarray(x)
    preds = []
    for i in range(0, len(x), 128):
        xb = torch.tensor(x[i:i + 128], dtype=torch.float32, device=device)
        preds.append(model(xb).argmax(1).cpu().numpy())
    pred = np.concatenate(preds)
    trials = pred.reshape(-1, len(STARTS))
    switches = np.count_nonzero(np.diff(trials, axis=1))
    span = (STARTS[-1] - STARTS[0]) / FS
    return np.count_nonzero(pred == y), switches, switches / (len(trials) * span)


def dataset1_rows(args):
    jitter = args.command == "table5"
    durations = (1.0,) if jitter else ((args.window,) if args.window else WINDOWS)
    for seconds in durations:
        seed_run()  # Each length and Table 5 were separate training runs.
        x, y = read_dataset(args.data, 1, seconds, jitter=jitter)
        for s in SUBJECTS:
            print(f"{args.command}  {seconds:.2f} s  subject {s}", flush=True)
            model = TimeFreqNet(T=int(seconds * FS))
            fit(model, *loso_train(x, y, s), args.device, epochs=150, batch_size=128)
            xt, yt = x[s - 1], y[s - 1]
            row = dict(WindowSeconds=seconds, SubjectID=s, TestWindows=yt.size)
            if jitter:
                hits, switches, rate = score_jitter(model, xt, yt, args.device)
                row.update(Correct=hits, AccuracyPct=f"{hits / yt.size * 100:.2f}",
                           Switches=switches, RawJitter=f"{rate:.3f}")
            else:
                # Test shuffling affects the RNG stream used by later folds.
                hits = count_correct(model, xt, yt, args.device, shuffle=True)
                row.update(Correct=hits, AccuracyPct=f"{hits / yt.size * 100:.4f}")
            yield row


def dataset2_model():
    return TimeFreqNet(num_channels=9, T=256, num_classes=20, sample_rate=256,
                       freq_res=0.2, freq_low=5., freq_high=64.)


def table4_rows(args):
    seed_run()
    splits = load_splits()
    x, y = read_dataset(args.data, 2)
    for s in SUBJECTS:
        print(f"table4  subject {s}  pretraining", flush=True)
        source = dataset2_model()
        fit(source, *loso_train(x, y, s), args.device, epochs=100, batch_size=128)
        xt, yt = x[s - 1], y[s - 1]
        for n, repeat, adapt, test in splits[s]:
            print(f"table4  subject {s}  blocks {n}  repeat {repeat}", flush=True)
            # Each repeat starts from the same source weights, including n=0.
            model = dataset2_model()
            model.load_state_dict(source.state_dict())
            if n:
                fit(model, xt[adapt], yt[adapt], args.device, epochs=30, batch_size=16)
            hits = count_correct(model, xt[test], yt[test], args.device, shuffle=False)
            total = yt[test].size
            yield dict(NBlocks=n, SubjectID=s, RepeatID=repeat, TestWindows=total,
                       Correct=hits, AccuracyPct=f"{hits / total * 100:.2f}")


def export_model(args):
    """Separate all-subject pretraining and single-block calibration, without inference."""
    seed_run()
    model = dataset2_model()
    if args.command == "pretrain":
        x, y = read_dataset(args.data, 2)
        fit(model, x, y, args.device, epochs=100, batch_size=256)
        name = "pretrained.pth"
    else:
        x, y = read_subject(args.data, 2, blocks=1)
        model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
        fit(model, x, y, args.device, epochs=30, batch_size=8)
        name = "calibrated.pth"
    torch.save(model.cpu().state_dict(), args.output / name)
    print(f"Saved {args.output / name}")


def summaries(rows):
    """Use the logged precision. Average repeats within each subject before computing SD."""
    group = "NBlocks" if "NBlocks" in rows[0] else "WindowSeconds"
    metrics = ["AccuracyPct"]
    if "RawJitter" in rows[0]:
        metrics.append("RawJitter")
    for key in sorted({r[group] for r in rows}):
        subset = [r for r in rows if r[group] == key]
        summary = {group: key, "Subjects": len(SUBJECTS)}
        for metric in metrics:
            values = [np.mean([float(r[metric]) for r in subset if r["SubjectID"] == s])
                      for s in SUBJECTS]
            summary[metric + "Mean"] = np.mean(values)
            summary[metric + "SD"] = np.std(values, ddof=1)
        yield summary


def save_csv(path, records):
    rows = []
    with path.open("w", newline="", encoding="utf-8") as stream:
        for row in records:
            if not rows:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            rows.append(row)
    print(f"Saved {path}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("table2", "table5", "table4", "pretrain", "calibrate"):
        command = commands.add_parser(name)
        command.add_argument("--data", type=Path, required=True,
                             help="One calibration MAT file" if name == "calibrate"
                             else "Directory with s1.mat through s10.mat")
        command.add_argument("--output", type=Path, default=Path("results"))
        command.add_argument("--device", choices=("cpu", "cuda"),
                             default="cuda" if torch.cuda.is_available() else "cpu")
        if name == "table2":
            command.add_argument("--window", type=float, choices=WINDOWS,
                                 help="Run one duration in seconds (default: all four)")
        if name == "calibrate":
            command.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.command in ("pretrain", "calibrate"):
        export_model(args)
        return
    name = args.command
    if name == "table2" and args.window:
        name += f"_{args.window:.2f}s"
    records = table4_rows(args) if name == "table4" else dataset1_rows(args)
    rows = save_csv(args.output / f"{name}.csv", records)
    save_csv(args.output / f"{name}_summary.csv", summaries(rows))


if __name__ == "__main__":
    main()
