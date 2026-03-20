import os
import sys

DATA_ROOT = "extracted_data/LibriSpeech"
SUBSETS = ["train-clean-100", "train-clean-360", "train-other-500"]


def get_human_size(bytes_size):
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if bytes_size < 1024.0:
            return f"{bytes_size:.2f} {unit}"
        bytes_size /= 1024.0
    return f"{bytes_size:.2f} PB"


def compute_size(root_dir, include_exts=None):
    total = 0
    for dirpath, _, filenames in os.walk(root_dir):
        for f in filenames:
            if include_exts is not None and not f.lower().endswith(include_exts):
                continue
            path = os.path.join(dirpath, f)
            try:
                total += os.path.getsize(path)
            except OSError:
                pass
    return total


def main():
    if not os.path.isdir(DATA_ROOT):
        print(f"Dataset root not found: {DATA_ROOT}")
        sys.exit(1)

    print("Source root:", os.path.abspath(DATA_ROOT))
    report = {}
    grand_total = 0

    for subset in SUBSETS:
        subset_dir = os.path.join(DATA_ROOT, subset)
        if os.path.isdir(subset_dir):
            subset_size = compute_size(subset_dir)
            report[subset] = subset_size
            grand_total += subset_size
        else:
            report[subset] = None

    print("\nSubset size report:")
    for subset, size in report.items():
        if size is None:
            print(f" - {subset}: not found")
        else:
            print(f" - {subset}: {get_human_size(size)} ({size} bytes)")

    print(f"\nTotal LibriSpeech size: {get_human_size(grand_total)} ({grand_total} bytes)")

    retention_subsets = [s for s in SUBSETS if report[s] is not None]
    if retention_subsets:
        approx_csv = sum(
            compute_size(os.path.join(DATA_ROOT, s), include_exts=(".csv",))
            for s in retention_subsets
        )
        print(f"Estimated (FLAC+TXT; no filter) total size: {get_human_size(grand_total)}")


if __name__ == "__main__":
    main()
