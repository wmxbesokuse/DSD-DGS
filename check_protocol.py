"""Check the Table 4 split manifest and optionally validate the offline MAT inputs."""
import argparse
from pathlib import Path

import numpy as np

from experiment import STARTS, SUBJECTS, WINDOWS, load_splits, read_dataset


def check_splits():
    splits = load_splits()
    for s in SUBJECTS:
        pairs = [(n, r) for n, r, _, _ in splits[s]]
        assert pairs == [(n, r) for n in range(6) for r in range(1, 4)]
        for n, _, adapt, test in splits[s]:
            assert len(adapt) == n and len(test) == 15 - n
            assert sorted(adapt + test) == list(range(15))
    print("Table 4 verified 180 ordered splits, including 30 zero-block permutations")


def check_data(folder, dataset, seconds, *, jitter=False):
    x, y = read_dataset(folder, dataset, seconds, jitter=jitter)
    k = 12 if dataset == 1 else 20
    shape = (10, 900, 8, int(256 * seconds)) if dataset == 1 else (10, 15, 100, 9, 256)
    assert x.shape == shape and x.dtype == np.float32 and np.isfinite(x).all()
    assert y.shape == shape[:-2]
    labels = y.reshape(10, 15, k, 5)
    assert np.all(labels == labels[..., :1])
    assert np.all(np.sort(labels[..., 0], axis=-1) == np.arange(k))
    if dataset == 1:
        assert np.all(labels[..., 0] == np.arange(k))
        # Adjacent windows share all but 64 samples.
        trials = x.reshape(10, 180, 5, 8, -1)
        assert np.array_equal(trials[:, :, 1:, :, :-64], trials[:, :, :-1, :, 64:])
    else:
        assert np.max(np.abs(x.mean(axis=-1))) < 1e-5
        assert np.allclose(x.std(axis=-1), 1., atol=1e-4)
    table = 4 if dataset == 2 else (5 if jitter else 2)
    print(f"Table {table}  {seconds:.2f} s  windows {x.shape}  labels {y.shape}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset1", type=Path)
    parser.add_argument("--dataset2", type=Path)
    args = parser.parse_args()
    assert STARTS == (128, 192, 256, 320, 384)
    check_splits()
    if args.dataset1:
        for duration in WINDOWS:
            check_data(args.dataset1, 1, duration)
        check_data(args.dataset1, 1, 1., jitter=True)
    if args.dataset2:
        check_data(args.dataset2, 2, 1.)
