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

from preprocessing.crop_hand import crop_hand

CLASSES = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
BORDER = 3


def list_images(raw, limit=0):
    exts = (".jpg", ".jpeg", ".png")
    class_dirs = sorted(p for p in raw.iterdir() if p.is_dir() and p.name in CLASSES)
    if not class_dirs:
        files = [(f, f.stem.split("_")[0]) for f in sorted(raw.iterdir()) if f.suffix.lower() in exts]
        return [(f, label) for f, label in files if label in CLASSES]
    images = []
    for class_dir in class_dirs:
        files = sorted(f for f in class_dir.iterdir() if f.suffix.lower() in exts)
        images += [(f, class_dir.name) for f in (files[:limit] if limit else files)]
    return images


def process(job):
    src, dst, label = job
    img = cv2.imread(src)
    if img is None:
        return label, Path(src).name, "unreadable"
    img = cv2.cvtColor(img[BORDER:-BORDER, BORDER:-BORDER], cv2.COLOR_BGR2RGB)
    crop = crop_hand(img)
    if crop is None:
        return label, Path(src).name, "no hand"

    os.makedirs(os.path.dirname(dst), exist_ok=True)
    cv2.imwrite(dst, cv2.cvtColor(crop, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
    return label, Path(src).name, "ok"


def save_reports(results, folder, split):
    folder.mkdir(parents=True, exist_ok=True)

    with open(folder / f"crop_failures_{split}.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Class", "Filename", "Reason"])
        writer.writerows(sorted(r for r in results if r[2] != "ok"))

    counts = {}
    for label, _, status in results:
        total, failed = counts.get(label, (0, 0))
        counts[label] = (total + 1, failed + (status != "ok"))

    with open(folder / f"crop_summary_{split}.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Class", "Total", "Saved", "Failed", "Failure_Rate_%"])
        for label in sorted(counts):
            total, failed = counts[label]
            writer.writerow([label, total, total - failed, failed, round(100 * failed / total, 2)])

    total = sum(t for t, _ in counts.values())
    failed = sum(f for _, f in counts.values())
    print(f"\n{total} images, {failed} failed ({100 * failed / max(total, 1):.2f}%)")
    worst = sorted(counts, key=lambda c: counts[c][1] / counts[c][0], reverse=True)[:5]
    print("worst classes:", ", ".join(f"{c} {100 * counts[c][1] / counts[c][0]:.1f}%" for c in worst))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="train", choices=["train", "test"])
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--reports", type=Path, default=ROOT / "reports")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=max(1, os.cpu_count() - 2))
    args = parser.parse_args()

    raw = args.raw or ROOT / "data" / "raw" / f"asl_alphabet_{args.split}"
    out = args.out or ROOT / "data" / "cropped" / args.split

    jobs, results = [], []
    for f, label in list_images(raw, args.limit):
        dst = out / label / (f.stem + ".jpg")
        if dst.exists():
            results.append((label, f.name, "ok"))
        else:
            jobs.append((str(f), str(dst), label))

    print(f"{len(jobs)} to process, {len(results)} already done, {args.workers} workers")
    start = time.time()
    with Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(process, jobs, chunksize=16), 1):
            results.append(r)
            if i % 500 == 0 or i == len(jobs):
                speed = i / (time.time() - start)
                print(f"{i}/{len(jobs)}  {speed:.1f} img/s  ~{(len(jobs) - i) / speed / 60:.0f} min left", flush=True)

    save_reports(results, args.reports, args.split)


if __name__ == "__main__":
    main()
