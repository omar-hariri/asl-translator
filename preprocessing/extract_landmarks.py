import argparse
import csv
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from preprocessing.crop_hand import find_landmarks
from preprocessing.process_dataset import BORDER, list_images

HEADER = ["Class", "Filename"] + [f"{axis}{i}" for i in range(21) for axis in "xyz"]


def process(job):
    src, label = job
    img = cv2.imread(src)
    if img is None:
        return label, Path(src).name, None
    img = cv2.cvtColor(img[BORDER:-BORDER, BORDER:-BORDER], cv2.COLOR_BGR2RGB)
    points = find_landmarks(img)
    if points is None:
        return label, Path(src).name, None
    h, w = img.shape[:2]
    points[:, 0] /= w
    points[:, 1] /= h
    points[:, 2] /= w
    return label, Path(src).name, [round(float(v), 5) for v in points.flatten()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="train", choices=["train", "test"])
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=max(1, os.cpu_count() - 2))
    args = parser.parse_args()

    raw = args.raw or ROOT / "data" / "raw" / f"asl_alphabet_{args.split}"
    out = args.out or ROOT / "data" / "processed" / f"landmarks_{args.split}.csv"

    jobs = [(str(f), label) for f, label in list_images(raw, args.limit)]
    print(f"{len(jobs)} images, {args.workers} workers")

    rows, failed = [], 0
    start = time.time()
    with Pool(args.workers) as pool:
        for i, (label, name, values) in enumerate(pool.imap_unordered(process, jobs, chunksize=16), 1):
            if values is None:
                failed += 1
            else:
                rows.append([label, name] + values)
            if i % 500 == 0 or i == len(jobs):
                speed = i / (time.time() - start)
                print(f"{i}/{len(jobs)}  {speed:.1f} img/s  ~{(len(jobs) - i) / speed / 60:.0f} min left", flush=True)

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)
        writer.writerows(sorted(rows))

    print(f"\n{len(rows)} saved to {out}, {failed} without a hand ({100 * failed / max(len(jobs), 1):.2f}%)")


if __name__ == "__main__":
    main()
