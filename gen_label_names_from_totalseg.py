import json
import sys
from pathlib import Path


def normalize_map(m):
    """Normalize dict with int-like keys to {"1": "name", ...}, excluding 0."""
    out = {}
    for k, v in (m or {}).items():
        try:
            ki = int(k)
        except Exception:
            continue
        if ki == 0:
            continue
        out[str(ki)] = str(v)
    return out


def try_extract_from_totalseg(task_id: int):
    """Best-effort extractor for label id -> name from TotalSegmentator.

    TotalSegmentator's internal API can change. We therefore:
    - import totalsegmentator.map_to_binary
    - scan module globals for dicts that look like label maps
    - if there is a dict keyed by task_id, use it
    - otherwise, if we find a single plausible label map, return it

    If this fails, you can still generate the mapping manually.
    """
    try:
        import totalsegmentator.map_to_binary as m2b
    except Exception as e:
        raise RuntimeError(
            "TotalSegmentator is not installed in this Python environment. "
            "Run: pip install -U TotalSegmentator\n" + str(e)
        )

    candidates = []
    for name, val in vars(m2b).items():
        if not isinstance(val, dict):
            continue
        # case 1: task->labelmap
        if task_id in val and isinstance(val[task_id], dict):
            lm = normalize_map(val[task_id])
            if lm:
                return lm
        # case 2: direct labelmap
        lm = normalize_map(val)
        if lm:
            candidates.append((name, lm))

    # choose the largest label map if multiple found
    if candidates:
        candidates.sort(key=lambda x: len(x[1]), reverse=True)
        return candidates[0][1]

    raise RuntimeError(
        "Could not extract a label map from TotalSegmentator. "
        "Its internal mapping layout may have changed. "
        "Please generate label_names JSON manually or provide your own mapping."
    )


def main():
    if len(sys.argv) < 3:
        print(
            "Usage: python gen_label_names_from_totalseg.py <task_id> <output_json>\n"
            "Example: python gen_label_names_from_totalseg.py 291 label_names_291.json"
        )
        sys.exit(2)

    task_id = int(sys.argv[1])
    out_path = Path(sys.argv[2])

    lm = try_extract_from_totalseg(task_id)
    out_path.write_text(json.dumps(lm, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {out_path} with {len(lm)} labels")


if __name__ == "__main__":
    main()
