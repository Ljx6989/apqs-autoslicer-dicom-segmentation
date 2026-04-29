import os
import re
import json
import shutil
import subprocess
import time
import hashlib
import argparse
from pathlib import Path
import csv

import pydicom
import sys
import os

# --- executables ---
ENV_DEFAULT_SLICER = os.environ.get(
    "SLICER_EXE",
    r"C:/Program Files/Slicer 5.6.2/Slicer.exe",
)

ENV_DEFAULT_DCM2NIIX = os.environ.get(
    "DCM2NIIX_EXE",
    "dcm2niix",
)
ENV_NNUNET_PREDICT = os.environ.get("NNUNET_PREDICT_EXE", "nnUNetv2_predict")

# --- nnUNet model folds ---
ENV_DEFAULT_CT_FOLD = os.environ.get(
    "CT_MODEL_FOLD",
    "",
)

ENV_DEFAULT_MR_FOLD = os.environ.get(
    "MR_MODEL_FOLD",
    "",
)

# --- device ---
ENV_DEFAULT_DEVICE = os.environ.get(
    "NNUNET_DEVICE",
    "cuda",   # 或 "cpu"
)

# --- behavior flags ---
ENV_DISABLE_TTA = os.environ.get("NNUNET_DISABLE_TTA", "1") == "1"
def _parse_bool_01(val, default=False):
    if val is None:
        return default
    s = str(val).strip().lower()
    if s in ("1", "true", "yes", "y", "on"):
        return True
    if s in ("0", "false", "no", "n", "off", ""):
        return False
    return default

ENV_KEEP_TMP_DICOM = _parse_bool_01(os.environ.get("KEEP_TMP_DICOM", "0"))
ENV_KEEP_TMP_NNUNET = _parse_bool_01(os.environ.get("KEEP_TMP_NNUNET", "0"))
ENV_KEEP_ONLY_NRRD = _parse_bool_01(os.environ.get("KEEP_ONLY_NRRD", "0"))
ENV_CT_FOLD_INDEX = os.environ.get("CT_FOLD_INDEX", "").strip()
ENV_MR_FOLD_INDEX = os.environ.get("MR_FOLD_INDEX", "").strip()
ENV_MODALITY_FILTER = os.environ.get("MODALITY_FILTER", "all").strip()

# --- Force all temporary files/caches away from C: (Windows TEMP/TMP/AppData caches) ---
def _ensure_dir(p: str):
    try:
        os.makedirs(p, exist_ok=True)
    except Exception:
        pass

def configure_runtime_temp(output_root: str):
    # Put temp under output_root so C: won't explode
    base = os.path.join(output_root, "_runtime_tmp")
    cache = os.path.join(base, "cache")
    _ensure_dir(base); _ensure_dir(cache)
    # Windows temp for all subprocesses (dcm2niix, nnU-Net, Slicer)
    os.environ["TEMP"] = base
    os.environ["TMP"] = base
    # Common ML caches
    os.environ.setdefault("XDG_CACHE_HOME", cache)
    os.environ.setdefault("TORCH_HOME", os.path.join(cache, "torch"))
    os.environ.setdefault("CUDA_CACHE_PATH", os.path.join(cache, "cuda"))
    os.environ.setdefault("HF_HOME", os.path.join(cache, "hf"))
    os.environ.setdefault("TRANSFORMERS_CACHE", os.path.join(cache, "hf", "transformers"))
    return base


# Ensure console can print UTF-8 safely on Windows (avoid GBK encoding crash when output contains \ufffd etc.)
try:
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    if hasattr(sys.stderr, 'reconfigure'):
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass
# Make child Python processes use UTF-8 too (best-effort)
os.environ.setdefault('PYTHONIOENCODING', 'utf-8')



def build_label_names_from_dataset_json(dataset_json_path: str, out_json_path: Path) -> str:
    """Read nnU-Net dataset.json and write mapping {'1':'organ',...}. Returns out_json_path str or ''."""
    if not dataset_json_path:
        return ""
    p = Path(dataset_json_path)
    if not p.exists():
        return ""
    try:
        with p.open("r", encoding="utf-8") as f:
            d = json.load(f)
        labels = d.get("labels", {})
        mapping = {}
        # labels can be name->id (int) or id->name (str)
        for k, v in labels.items():
            if isinstance(v, int):
                if v != 0:
                    mapping[str(v)] = str(k)
            else:
                try:
                    ki = int(k)
                    if ki != 0:
                        mapping[str(ki)] = str(v)
                except Exception:
                    pass
        if not mapping:
            return ""
        out_json_path.parent.mkdir(parents=True, exist_ok=True)
        with out_json_path.open("w", encoding="utf-8") as f:
            json.dump(mapping, f, ensure_ascii=False, indent=2)
        return str(out_json_path)
    except Exception:
        return ""


r"""Batch pipeline: DICOM -> NIfTI (dcm2niix) -> nnU-Net v2 -> 3D Slicer (.seg.nrrd)

IMPORTANT
---------
This script supports BOTH:
1) GUI/CLI arguments (preferred)
2) Environment variables (backward compatible with run.bat)

The GUI passes arguments like --dicom-root/--dcm2niix etc. Older versions ignored them and
fell back to the default BATCH_ROOT, which is why you may have seen it run into a folder
you did not set.
"""


# -------------------------
# Defaults (env fallback)
# -------------------------
ENV_DEFAULT_ROOT = os.environ.get("BATCH_ROOT", "")
ENV_DEFAULT_OUTPUT = os.environ.get("OUTPUT_ROOT", "").strip()
ENV_DEFAULT_SLICER = os.environ.get("SLICER_EXE", r"C:\Program Files\Slicer 5.6.2\Slicer.exe")
ENV_DEFAULT_DCM2NIIX = os.environ.get("DCM2NIIX_EXE", "dcm2niix")

ENV_DEFAULT_CT_FOLD = os.environ.get(
    "CT_MODEL_FOLD",
    "",
)

ENV_DEFAULT_MR_FOLD = os.environ.get(
    "MR_MODEL_FOLD",
    "",
)
ENV_DISABLE_TTA = os.environ.get("NNUNET_DISABLE_TTA", "1") == "1"
ENV_KEEP_TMP_DICOM = _parse_bool_01(os.environ.get("KEEP_TMP_DICOM", "0"))
ENV_KEEP_TMP_NNUNET = _parse_bool_01(os.environ.get("KEEP_TMP_NNUNET", "0"))
ENV_KEEP_ONLY_NRRD = _parse_bool_01(os.environ.get("KEEP_ONLY_NRRD", "0"))

ENV_CT_LABEL_JSON = os.environ.get("CT_LABEL_NAMES_JSON", os.environ.get("CT_LABELS", ""))
ENV_MR_LABEL_JSON = os.environ.get("MR_LABEL_NAMES_JSON", os.environ.get("MR_LABELS", ""))
ENV_CT_DATASET_JSON = os.environ.get("CT_DATASET_JSON", "").strip()
ENV_MR_DATASET_JSON = os.environ.get("MR_DATASET_JSON", "").strip()

ENV_NN_RAW = os.environ.get("nnUNet_raw", os.environ.get("NNUNET_RAW", ""))
ENV_NN_PRE = os.environ.get("nnUNet_preprocessed", os.environ.get("NNUNET_PREPROCESSED", ""))
ENV_NN_RESULTS = os.environ.get("nnUNet_results", os.environ.get("NNUNET_RESULTS", ""))


# These globals will be overridden by parse_args()
ROOT = Path(ENV_DEFAULT_ROOT)
OUTPUT_ROOT = ENV_DEFAULT_OUTPUT
SLICER_EXE = ENV_DEFAULT_SLICER
DCM2NIIX_EXE = ENV_DEFAULT_DCM2NIIX
CT_MODEL_FOLD = ENV_DEFAULT_CT_FOLD
MR_MODEL_FOLD = ENV_DEFAULT_MR_FOLD
DEVICE = ENV_DEFAULT_DEVICE
DISABLE_TTA = ENV_DISABLE_TTA
KEEP_TMP_DICOM = ENV_KEEP_TMP_DICOM
KEEP_TMP_NNUNET = ENV_KEEP_TMP_NNUNET
CT_LABEL_NAMES_JSON = ENV_CT_LABEL_JSON
MR_LABEL_NAMES_JSON = ENV_MR_LABEL_JSON
CT_DATASET_JSON = ENV_CT_DATASET_JSON
MR_DATASET_JSON = ENV_MR_DATASET_JSON
NNUNET_RAW = ENV_NN_RAW
NNUNET_PREPROCESSED = ENV_NN_PRE
NNUNET_RESULTS = ENV_NN_RESULTS
CT_FOLD_INDEX = ENV_CT_FOLD_INDEX
MR_FOLD_INDEX = ENV_MR_FOLD_INDEX
NNUNET_PREDICT_EXE = ENV_NNUNET_PREDICT
MODALITY_FILTER = ENV_MODALITY_FILTER

STATS_CSV_NAME = "segment_statistics.csv"
SUMMARY_CSV_PATH = ""
PATIENT_INFO_PATH = ""
PATIENT_INFO_NAME_COL = ""
PATIENT_INFO_ID_COL = ""
PATIENT_INFO_SEQ_COL = ""
PATIENT_RANGE = ""
PATIENT_START = ""
PATIENT_END = ""
PAUSE_FLAG_PATH = ""


def cleanup_series_outputs(out_dir: Path, keep_only_nrrd: bool, extra_keep=None):
    """After a successful run, optionally remove intermediate files in a series output folder.

    We KEEP:
      - image.nrrd
      - mask.seg.nrrd
      - run_meta.json   (small, useful for traceability)

    We DELETE (if present):
      - image.nii / image.nii.gz (and other dcm2niix sidecars .json, .bval, .bvec)
      - mask.nii / mask.nii.gz
      - nnU-Net temp folders: _nnunet_in, _nnunet_pred
      - temp dicom folder is handled elsewhere
    """
    if not keep_only_nrrd:
        return

    keep = {
        (out_dir / "image.nrrd").resolve(),
        (out_dir / "mask.seg.nrrd").resolve(),
        (out_dir / "run_meta.json").resolve(),
    }
    if extra_keep:
        for p in extra_keep:
            try:
                keep.add(Path(p).resolve())
            except Exception:
                pass

    # Only clean if the two target outputs exist (avoid nuking debug artifacts on failure)
    if not (out_dir / "image.nrrd").exists() or not (out_dir / "mask.seg.nrrd").exists():
        return

    # Delete known temp folders first
    for d in [out_dir / "_nnunet_in", out_dir / "_nnunet_pred"]:
        shutil.rmtree(d, ignore_errors=True)

    for p in out_dir.iterdir():
        try:
            rp = p.resolve()
        except Exception:
            rp = p

        if rp in keep:
            continue

        # Keep subfolders only if they are in keep set (we don't have any), else delete
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
            continue

        # Remove everything else
        try:
            p.unlink(missing_ok=True)  # py3.8+? actually 3.10 supports
        except TypeError:
            if p.exists():
                p.unlink()
        except Exception:
            pass
def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Batch: DICOM -> dcm2niix -> nnU-Net v2 -> 3D Slicer (.seg.nrrd)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--dicom-root", default=str(ROOT), help="Root folder: each patient is one subfolder")
    p.add_argument("--output-root", default=str(OUTPUT_ROOT), help="Output root (empty=write into patient/nnunet_out)")
    p.add_argument("--slicer", dest="slicer_exe", default=str(SLICER_EXE), help="Path to Slicer.exe")
    p.add_argument("--dcm2niix", dest="dcm2niix_exe", default=str(DCM2NIIX_EXE), help="Path to dcm2niix.exe")

    p.add_argument("--nn-raw", default=str(NNUNET_RAW), help="nnUNet_raw")
    p.add_argument("--nn-preprocessed", default=str(NNUNET_PREPROCESSED), help="nnUNet_preprocessed")
    p.add_argument("--nn-results", default=str(NNUNET_RESULTS), help="nnUNet_results")
    p.add_argument("--nnunet-predict-exe", default=str(NNUNET_PREDICT_EXE), help="Path to nnUNetv2_predict (exe or script)")

    p.add_argument("--ct-fold", default=str(CT_MODEL_FOLD), help="CT model fold_0 folder (empty=skip CT)")
    p.add_argument("--mr-fold", default=str(MR_MODEL_FOLD), help="MR model fold_0 folder (empty=skip MR)")
    p.add_argument("--ct-fold-index", default=str(CT_FOLD_INDEX), help="CT fold index (e.g. 4) to override fold in --ct-fold")
    p.add_argument("--mr-fold-index", default=str(MR_FOLD_INDEX), help="MR fold index (e.g. 4) to override fold in --mr-fold")
    p.add_argument("--device", default=str(DEVICE), help="cuda / cpu")

    p.add_argument("--ct-dataset-json", default=str(CT_DATASET_JSON), help="CT dataset.json (optional, for label names)")
    p.add_argument("--mr-dataset-json", default=str(MR_DATASET_JSON), help="MR dataset.json (optional, for label names)")
    p.add_argument("--ct-label-json", default=str(CT_LABEL_NAMES_JSON), help="CT label mapping json (optional)")
    p.add_argument("--mr-label-json", default=str(MR_LABEL_NAMES_JSON), help="MR label mapping json (optional)")
    p.add_argument("--stats-csv-name", default="segment_statistics.csv", help="Per-series segment statistics CSV filename")
    p.add_argument("--summary-csv", default="", help="Summary CSV path (empty=write to output root)")
    p.add_argument("--patient-info", default="", help="Patient info table (csv/tsv). Optional")
    p.add_argument("--patient-info-name-col", default="", help="Patient name column in info table (optional)")
    p.add_argument("--patient-info-id-col", default="", help="Patient id/影像号 column in info table (optional)")
    p.add_argument("--patient-info-seq-col", default="", help="Folder sequence/序号 column in info table (optional)")

    p.add_argument("--patient-range", default="", help="Patient index range, e.g. 200-400 (1-based, inclusive)")
    p.add_argument("--patient-start", default="", help="Patient start index (1-based)")
    p.add_argument("--patient-end", default="", help="Patient end index (1-based)")
    p.add_argument("--modality-filter", default=str(MODALITY_FILTER), choices=["all", "CT", "MR"], help="Process all supported modalities, or only CT / only MR")
    p.add_argument("--pause-flag", default="", help="Pause flag file path (if exists, pause between steps)")


    p.add_argument("--keep-tmp-dicom", default="1" if KEEP_TMP_DICOM else "0", help="0/1")
    p.add_argument("--keep-tmp-nnunet", default="1" if KEEP_TMP_NNUNET else "0", help="0/1")
    p.add_argument("--keep-only-nrrd", default="1" if ENV_KEEP_ONLY_NRRD else "0", help="0/1 (after success, keep only image.nrrd and mask.seg.nrrd in each series output folder)")
    p.add_argument("--disable-tta", action="store_true", default=DISABLE_TTA, help="Disable test-time augmentation")
    return p.parse_args(argv)


def apply_args(args):
    """Override globals with GUI/CLI args (still keeps env fallback as defaults)."""
    global ROOT, OUTPUT_ROOT, SLICER_EXE, DCM2NIIX_EXE
    global CT_MODEL_FOLD, MR_MODEL_FOLD, DEVICE, DISABLE_TTA
    global KEEP_TMP_DICOM, KEEP_TMP_NNUNET, KEEP_ONLY_NRRD
    global CT_LABEL_NAMES_JSON, MR_LABEL_NAMES_JSON, CT_DATASET_JSON, MR_DATASET_JSON
    global NNUNET_RAW, NNUNET_PREPROCESSED, NNUNET_RESULTS
    global CT_FOLD_INDEX, MR_FOLD_INDEX
    global NNUNET_PREDICT_EXE, MODALITY_FILTER
    global STATS_CSV_NAME, SUMMARY_CSV_PATH
    global PATIENT_INFO_PATH, PATIENT_INFO_NAME_COL, PATIENT_INFO_ID_COL, PATIENT_INFO_SEQ_COL
    global PATIENT_RANGE, PATIENT_START, PATIENT_END, PAUSE_FLAG_PATH

    ROOT = Path(args.dicom_root)
    OUTPUT_ROOT = (args.output_root or "").strip()
    SLICER_EXE = (args.slicer_exe or "").strip()
    DCM2NIIX_EXE = (args.dcm2niix_exe or "").strip()

    NNUNET_RAW = (args.nn_raw or "").strip()
    NNUNET_PREPROCESSED = (args.nn_preprocessed or "").strip()
    NNUNET_RESULTS = (args.nn_results or "").strip()
    NNUNET_PREDICT_EXE = (args.nnunet_predict_exe or "nnUNetv2_predict").strip()

    CT_MODEL_FOLD = (args.ct_fold or "").strip()
    MR_MODEL_FOLD = (args.mr_fold or "").strip()
    CT_FOLD_INDEX = str(args.ct_fold_index or "").strip()
    MR_FOLD_INDEX = str(args.mr_fold_index or "").strip()
    DEVICE = (args.device or "cuda").strip()
    DISABLE_TTA = bool(args.disable_tta)
    KEEP_TMP_DICOM = _parse_bool_01(args.keep_tmp_dicom)
    KEEP_TMP_NNUNET = _parse_bool_01(args.keep_tmp_nnunet)
    KEEP_ONLY_NRRD = _parse_bool_01(args.keep_only_nrrd)

    CT_DATASET_JSON = (args.ct_dataset_json or "").strip()
    MR_DATASET_JSON = (args.mr_dataset_json or "").strip()
    CT_LABEL_NAMES_JSON = (args.ct_label_json or "").strip()
    MR_LABEL_NAMES_JSON = (args.mr_label_json or "").strip()

    STATS_CSV_NAME = (args.stats_csv_name or "segment_statistics.csv").strip()
    SUMMARY_CSV_PATH = (args.summary_csv or "").strip()
    PATIENT_INFO_PATH = (args.patient_info or "").strip()
    PATIENT_INFO_NAME_COL = (args.patient_info_name_col or "").strip()
    PATIENT_INFO_ID_COL = (args.patient_info_id_col or "").strip()
    PATIENT_INFO_SEQ_COL = (args.patient_info_seq_col or "").strip()
    PATIENT_RANGE = (args.patient_range or "").strip()
    PATIENT_START = (args.patient_start or "").strip()
    PATIENT_END = (args.patient_end or "").strip()
    MODALITY_FILTER = normalize_modality_filter(args.modality_filter)
    PAUSE_FLAG_PATH = (args.pause_flag or "").strip()


def run(cmd, check=True, env=None):
    """Run a command and stream output line-by-line.

    之前用 subprocess.run 把整段输出憋到结束才一次性打印，GUI 看起来像“卡住”。
    这里改成实时回显，方便定位到底停在哪一步。
    """
    print("\n[CMD]", " ".join(cmd), flush=True)
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=env,
    )
    # 实时打印
    for line in proc.stdout:
        if line:
            print(line.replace('\ufffd','?').rstrip("\n"), flush=True)
    rc = proc.wait()
    if check and rc != 0:
        raise RuntimeError(f"Command failed ({rc}): {' '.join(cmd)}")
    return rc


def _resolve_executable(exe: str):
    if not exe:
        return exe
    p = Path(exe)
    if p.exists():
        return str(p)
    found = shutil.which(exe)
    return found or exe


def safe_name(s: str) -> str:
    s = (s or "").strip()
    s = re.sub(r'[\\/:*?"<>|]', "_", s)
    s = re.sub(r"\s+", " ", s)
    return s[:120] if len(s) > 120 else s


def _norm_key(s: str) -> str:
    return re.sub(r"[\s_\-]", "", (s or "").strip().lower())


def _norm_name(s: str) -> str:
    s = (s or "").strip()
    s = s.replace("^", " ")
    s = re.sub(r"\s+", "", s)
    return s.lower()


def _adjust_fold_path(base_path: str, fold_index: str):
    if not base_path or fold_index == "":
        return base_path
    try:
        idx = int(str(fold_index).strip())
    except Exception:
        return base_path
    p = Path(base_path)
    if p.name.startswith("fold_"):
        return str(p.parent / f"fold_{idx}")
    return str(p / f"fold_{idx}")


def _parse_range(range_str: str):
    if not range_str:
        return (None, None)
    s = str(range_str).strip()
    if not s:
        return (None, None)
    if '-' not in s:
        try:
            v = int(s)
            return (v, v)
        except Exception:
            return (None, None)
    a, b = s.split('-', 1)
    try:
        start = int(a.strip()) if a.strip() else None
    except Exception:
        start = None
    try:
        end = int(b.strip()) if b.strip() else None
    except Exception:
        end = None
    return (start, end)

def _parse_int_folder_name(name: str):
    try:
        return int(str(name).strip())
    except Exception:
        return None

def _wait_if_paused(pause_flag_path: str):
    if not pause_flag_path:
        return
    flag = Path(pause_flag_path)
    announced = False
    while flag.exists():
        if not announced:
            print(f"[PAUSE] Waiting for resume: {flag}", flush=True)
            announced = True
        time.sleep(1.0)
    if announced:
        print("[PAUSE] Resumed", flush=True)


def _read_table_rows(path: str):
    if not path:
        return [], []
    p = Path(path)
    if not p.exists():
        return [], []

    if p.suffix.lower() in [".xlsx", ".xlsm", ".xltx", ".xltm"]:
        try:
            import openpyxl
            wb = openpyxl.load_workbook(str(p), read_only=True, data_only=True)
            ws = wb.active
            all_rows = list(ws.iter_rows(values_only=True))
            if not all_rows:
                return [], []
            # find header row in first 5 rows by keyword hits
            header_idx = 0
            best_hits = -1
            for i in range(min(5, len(all_rows))):
                row = all_rows[i]
                hits = 0
                for cell in row:
                    s = "" if cell is None else str(cell)
                    if "序号" in s or "姓名" in s or "影像号" in s:
                        hits += 1
                if hits > best_hits:
                    best_hits = hits
                    header_idx = i
            headers = [str(x).strip() if x is not None else "" for x in all_rows[header_idx]]
            rows = []
            for r in all_rows[header_idx + 1 :]:
                row = {}
                for i, h in enumerate(headers):
                    if not h:
                        continue
                    val = r[i] if i < len(r) else None
                    row[h] = "" if val is None else str(val).strip()
                if row:
                    rows.append(row)
            return headers, rows
        except Exception:
            return [], []

    delimiter = ","
    if p.suffix.lower() in [".tsv", ".tab"]:
        delimiter = "\t"
    elif p.suffix.lower() in [".csv"]:
        delimiter = ","
    else:
        # attempt sniff for txt-like files
        try:
            sample = p.read_text(encoding="utf-8", errors="ignore")[:2048]
            dialect = csv.Sniffer().sniff(sample)
            delimiter = dialect.delimiter
        except Exception:
            delimiter = ","

    with p.open("r", encoding="utf-8", errors="ignore", newline="") as f:
        reader = csv.DictReader(f, delimiter=delimiter)
        rows = [row for row in reader]
        headers = reader.fieldnames or []
        return headers, rows


def _infer_info_cols(headers):
    if not headers:
        return {"name": "", "id": "", "seq": ""}
    norm_map = {_norm_key(h): h for h in headers}
    def _pick(cands):
        for c in cands:
            if _norm_key(c) in norm_map:
                return norm_map[_norm_key(c)]
        # fallback: substring match (handles merged/multiline header like "姓名\nMRI:...")
        for h in headers:
            for c in cands:
                if c in h:
                    return h
        return ""
    name_col = _pick(["name", "patientname", "patient_name", "姓名", "患者姓名", "病人姓名"])
    id_col = _pick(["patientid", "patient_id", "id", "影像号", "患者id", "病历号", "病人号", "患者编号"])
    seq_col = _pick(["seq", "sequence", "index", "序号", "编号", "no", "number", "folder", "folderid", "folder_id"])
    return {"name": name_col, "id": id_col, "seq": seq_col}


def _match_info_row(rows, cols, folder_name, patient_name, imaging_no):
    if not rows:
        return None, "no_info"
    best = None
    best_score = -1
    best_count = 0
    for row in rows:
        score = 0
        if cols.get("seq"):
            if _norm_key(row.get(cols["seq"], "")) == _norm_key(folder_name):
                score += 2
        if cols.get("name"):
            if _norm_name(row.get(cols["name"], "")) == _norm_name(patient_name):
                score += 1
        if cols.get("id"):
            if _norm_key(row.get(cols["id"], "")) == _norm_key(imaging_no):
                score += 1
        if score > best_score:
            best = row
            best_score = score
            best_count = 1
        elif score == best_score:
            best_count += 1
    if best_score <= 0:
        return None, "no_match"
    if best_count > 1:
        return best, "ambiguous"
    return best, "matched"


def _pick_segment_name_col(headers):
    if not headers:
        return ""
    for h in headers:
        n = _norm_key(h)
        if n in ["segment", "segmentname", "label", "segmentid"]:
            return h
    return headers[0]


def _stats_to_fields(stats_csv_path: Path):
    if not stats_csv_path or not stats_csv_path.exists():
        return {}, set()
    try:
        with stats_csv_path.open("r", encoding="utf-8", errors="ignore", newline="") as f:
            reader = csv.DictReader(f)
            headers = reader.fieldnames or []
            seg_col = _pick_segment_name_col(headers)
            keep_cols = []
            for h in headers:
                hn = _norm_key(h)
                if "volume" in hn or "surface" in hn or "area" in hn:
                    keep_cols.append(h)
            if not keep_cols:
                return {}, set()
            out = {}
            keys = set()
            for row in reader:
                seg = (row.get(seg_col, "") or "").strip()
                if not seg:
                    continue
                seg_safe = safe_name(seg).replace(" ", "_")
                for h in keep_cols:
                    val = (row.get(h, "") or "").strip()
                    key = f"{seg_safe}__{_norm_key(h)}"
                    out[key] = val
                    keys.add(key)
            return out, keys
    except Exception:
        return {}, set()


def _write_summary(path: Path, rows, fieldnames):
    if not rows:
        return
    if path.suffix.lower() in [".xlsx", ".xlsm", ".xltx", ".xltm"]:
        try:
            import openpyxl
            wb = openpyxl.Workbook()
            ws = wb.active
            ws.append(fieldnames)
            for row in rows:
                ws.append([row.get(fn, "") for fn in fieldnames])
            wb.save(str(path))
            return
        except Exception:
            pass
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def parse_model_path(model_fold_path: str):
    r"""
    model_fold_path example:
    ...\Dataset291_xxx\Trainer__Plans__3d_fullres\fold_0
    return dict(dataset_id, trainer, plans, config, fold, results_root)
    """
    p = Path(model_fold_path)
    fold = p.name.replace("fold_", "")
    config = p.parent.name.split("__")[-1]
    trainer = p.parent.name.split("__")[0]
    plans = p.parent.name.split("__")[1] if len(p.parent.name.split("__")) >= 2 else "nnUNetPlans"
    dataset_folder = p.parent.parent.name  # Dataset291_...
    m = re.match(r"Dataset(\d+)_", dataset_folder)
    if not m:
        raise ValueError(f"Cannot parse dataset id from {dataset_folder}")
    dataset_id = m.group(1)
    results_root = str(p.parent.parent.parent)  # ...\results
    return {
        "dataset_id": dataset_id,
        "trainer": trainer,
        "plans": plans,
        "config": config,
        "fold": fold,
        "results_root": results_root,
    }


CT_MODEL = None
MR_MODEL = None


def collect_series_by_uid(patient_dir: Path):
    """Return {SeriesInstanceUID: {'files': [paths], 'modality':..., 'desc':...}}"""
    series = {}
    # IMPORTANT: ignore our own outputs to avoid re-processing generated _dicom files
    out_dir = patient_dir / "nnunet_out"
    for p in patient_dir.rglob("*"):
        # skip anything under patient/nnunet_out
        try:
            if out_dir in p.parents:
                continue
        except Exception:
            pass
        if not p.is_file():
            continue
        if p.suffix.lower() not in [".dcm", ""]:  # some dicom have no suffix
            continue
        try:
            ds = pydicom.dcmread(str(p), stop_before_pixels=True, force=True)
            uid = str(getattr(ds, "SeriesInstanceUID", "")).strip()
            if not uid:
                continue
            modality = str(getattr(ds, "Modality", "")).upper()
            desc = str(getattr(ds, "SeriesDescription", "")).strip()
            patient_name = str(getattr(ds, "PatientName", "")).strip()
            patient_id = str(getattr(ds, "PatientID", "")).strip()
            accession = str(getattr(ds, "AccessionNumber", "")).strip()
            study_id = str(getattr(ds, "StudyID", "")).strip()
            if uid not in series:
                series[uid] = {
                    "files": [],
                    "modality": modality,
                    "desc": desc,
                    "patient_name": patient_name,
                    "patient_id": patient_id,
                    "accession": accession,
                    "study_id": study_id,
                    "imaging_no_file": "",
                }
            series[uid]["files"].append(p)
            if not series[uid].get("imaging_no_file"):
                series[uid]["imaging_no_file"] = p.stem
        except Exception:
            continue
    return series


def normalize_modality_filter(value: str) -> str:
    value = (value or "all").strip()
    upper = value.upper()
    if upper in ("CT", "MR"):
        return upper
    return "all"


def modality_allowed(modality: str) -> bool:
    modality = (modality or "").upper()
    if modality not in ("CT", "MR"):
        return False
    filter_value = normalize_modality_filter(MODALITY_FILTER)
    if filter_value == "all":
        return True
    return modality == filter_value


def dcm2niix_convert(dcm_dir: Path, out_dir: Path, out_prefix: str) -> Path:
    """Run dcm2niix and pick ONE best NIfTI.

    注意：同一个输入文件夹如果混了多个 series，dcm2niix 可能输出
    out_prefix, out_prefixa, out_prefixb... 多个 NIfTI。
    这里默认选择 *文件大小最大* 的那一个（通常对应主序列）。
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    run([str(DCM2NIIX_EXE), "-z", "y", "-f", out_prefix, "-o", str(out_dir), str(dcm_dir)])

    nii_files = sorted(list(out_dir.glob(out_prefix + "*.nii.gz")) + list(out_dir.glob(out_prefix + "*.nii")))
    if not nii_files:
        raise FileNotFoundError(f"dcm2niix produced no NIfTI in {out_dir}")

    best = max(nii_files, key=lambda p: p.stat().st_size)
    return best


def nnunet_predict(image_nifti: Path, out_dir: Path, modality: str, case_id: str) -> Path:
    model = CT_MODEL if modality == "CT" else MR_MODEL
    if not model:
        raise RuntimeError(f"No nnU-Net model fold configured for modality={modality}. Please set --{modality.lower()}-fold")

    # nnU-Net v2 依赖环境变量来找到训练结果/预处理目录
    env = os.environ.copy()
    # Limit thread/process explosion on Windows (can cause pthread_create errors / worker deaths)
    env.setdefault('OMP_NUM_THREADS', '1')
    env.setdefault('MKL_NUM_THREADS', '1')
    env.setdefault('NUMEXPR_NUM_THREADS', '1')
    env.setdefault('ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS', '1')

    # nnUNet_results should point to the root folder that contains Datasetxxx result folders.
    # 这里同时写多个名字，避免大小写/命名差异导致找不到
    env["nnUNet_raw"] = NNUNET_RAW
    env["nnUNet_preprocessed"] = NNUNET_PREPROCESSED
    env["nnUNet_results"] = NNUNET_RESULTS
    env["NNUNET_RAW"] = NNUNET_RAW
    env["NNUNET_PREPROCESSED"] = NNUNET_PREPROCESSED
    env["NNUNET_RESULTS"] = NNUNET_RESULTS

    nn_in = out_dir / "_nnunet_in"
    nn_out = out_dir / "_nnunet_pred"
    nn_in.mkdir(exist_ok=True)
    nn_out.mkdir(exist_ok=True)

    # nnU-Net 输入命名必须是 *_0000.nii.gz（单模态）
    in_case = nn_in / f"{case_id}_0000.nii.gz"
    shutil.copy2(image_nifti, in_case)

    nnunet_exe = _resolve_executable(NNUNET_PREDICT_EXE)
    cmd = [
        nnunet_exe,
        "-i", str(nn_in),
        "-o", str(nn_out),
        "-d", str(model["dataset_id"]),
        "-c", str(model["config"]),
        "-f", str(model["fold"]),
        "-tr", str(model["trainer"]),
        "-p", str(model["plans"]),
        # 注意：你的 nnUNetv2_predict 帮助里是 -device（单横杠），不是 --device
        "-device", DEVICE,
        "-npp", "1",
        "-nps", "1",
    ]
    if DISABLE_TTA:
        cmd.append("--disable_tta")

    run(cmd, env=env)

    # prediction file (case.nii.gz)
    pred = None
    for p in nn_out.glob("*.nii*"):
        pred = p
        break
    if pred is None:
        raise FileNotFoundError(f"nnU-Net produced no prediction in {nn_out}")

    final_pred = out_dir / "mask.nii.gz"
    shutil.copy2(pred, final_pred)

    # cleanup nnU-Net temp
    if not KEEP_TMP_NNUNET:
        shutil.rmtree(nn_in, ignore_errors=True)
        shutil.rmtree(nn_out, ignore_errors=True)

    return final_pred


def slicer_convert_to_seg(
    image_nifti: Path,
    mask_nifti: Path,
    out_image_nrrd: Path,
    out_seg_nrrd: Path,
    label_names_json: str = "",
    out_stats_csv: Path = None,
):
    if not SLICER_EXE or not Path(SLICER_EXE).exists():
        raise FileNotFoundError(
            "SLICER_EXE not set or not found. Please set SLICER_EXE in run.bat to your Slicer.exe path."
        )

    script = Path(__file__).with_name("slicer_nifti_to_seg.py")
    cmd = [
        SLICER_EXE,
        "--no-splash",
        "--no-main-window",
        "--python-script", str(script),
        "--",
        str(image_nifti),
        str(mask_nifti),
        str(out_image_nrrd),
        str(out_seg_nrrd),
    ]
    if label_names_json and Path(label_names_json).exists():
        cmd.append(str(label_names_json))
    if out_stats_csv:
        cmd.append(str(out_stats_csv))
    run(cmd)


def main(argv=None):
    # Parse GUI/CLI args first (so ROOT / executables / folds are not silently using env defaults)
    args = parse_args(argv)
    apply_args(args)

    global CT_MODEL_FOLD, MR_MODEL_FOLD
    global PAUSE_FLAG_PATH
    if CT_FOLD_INDEX != "":
        CT_MODEL_FOLD = _adjust_fold_path(CT_MODEL_FOLD, CT_FOLD_INDEX)
    if MR_FOLD_INDEX != "":
        MR_MODEL_FOLD = _adjust_fold_path(MR_MODEL_FOLD, MR_FOLD_INDEX)

    # parse model folds (allow empty to skip that modality)
    global CT_MODEL, MR_MODEL
    CT_MODEL = parse_model_path(CT_MODEL_FOLD) if CT_MODEL_FOLD else None
    MR_MODEL = parse_model_path(MR_MODEL_FOLD) if MR_MODEL_FOLD else None

    if not ROOT.exists():
        raise FileNotFoundError(f"DICOM root not found: {ROOT}")

    # basic executable checks early (so errors are readable)
    if not DCM2NIIX_EXE or not Path(DCM2NIIX_EXE).exists():
        raise FileNotFoundError(f"dcm2niix.exe not found: {DCM2NIIX_EXE}")
    if SLICER_EXE and not Path(SLICER_EXE).exists():
        raise FileNotFoundError(f"Slicer.exe not found: {SLICER_EXE}")
    if NNUNET_PREDICT_EXE:
        nn_exe = _resolve_executable(NNUNET_PREDICT_EXE)
        if not (Path(nn_exe).exists() or shutil.which(nn_exe)):
            raise FileNotFoundError(f"nnUNetv2_predict not found: {NNUNET_PREDICT_EXE}")

    patient_dirs = [p for p in ROOT.iterdir() if p.is_dir()]
    # If output root is inside DICOM root, exclude it from being treated as a patient folder
    try:
        out_root_resolved = Path(OUTPUT_ROOT).resolve() if OUTPUT_ROOT else None
    except Exception:
        out_root_resolved = None
    if out_root_resolved:
        patient_dirs = [p for p in patient_dirs if p.resolve() != out_root_resolved]
    # Also skip common non-patient folders
    patient_dirs = [p for p in patient_dirs if p.name.lower() not in ('output',)]

    # Sort for deterministic range selection (prefer numeric folder names)
    parsed_dirs = [(p, _parse_int_folder_name(p.name)) for p in patient_dirs]
    has_numeric = any(n is not None for _, n in parsed_dirs)
    if has_numeric:
        parsed_dirs.sort(key=lambda t: (t[1] is None, t[1] if t[1] is not None else 0, t[0].name))
        patient_dirs = [p for p, _ in parsed_dirs]
    else:
        patient_dirs = sorted(patient_dirs, key=lambda p: p.name)

    # Apply patient range selection (numeric folder names preferred)
    range_start, range_end = _parse_range(PATIENT_RANGE)
    if PATIENT_START:
        try:
            range_start = int(PATIENT_START)
        except Exception:
            range_start = range_start
    if PATIENT_END:
        try:
            range_end = int(PATIENT_END)
        except Exception:
            range_end = range_end

    if range_start is not None or range_end is not None:
        if has_numeric:
            numeric_list = [n for _, n in parsed_dirs if n is not None]
            if numeric_list:
                start = min(numeric_list) if range_start is None else range_start
                end = max(numeric_list) if range_end is None else range_end
                if end < start:
                    patient_dirs = []
                else:
                    patient_dirs = [p for p, n in parsed_dirs if n is not None and start <= n <= end]
                print(
                    f"Patient range (folder number): {start}-{end} (numeric folders {len(numeric_list)} -> {len(patient_dirs)})",
                    flush=True,
                )
            else:
                print("[WARN] Patient range provided but no numeric folder names found. Using index-based range.", flush=True)
                total_patients = len(patient_dirs)
                start = 1 if (range_start is None or range_start < 1) else range_start
                end = total_patients if (range_end is None or range_end < 1) else range_end
                if end > total_patients:
                    end = total_patients
                if end < start:
                    patient_dirs = []
                else:
                    patient_dirs = patient_dirs[start - 1:end]
                print(f"Patient range: {start}-{end} (total {total_patients} -> {len(patient_dirs)})", flush=True)
        else:
            total_patients = len(patient_dirs)
            start = 1 if (range_start is None or range_start < 1) else range_start
            end = total_patients if (range_end is None or range_end < 1) else range_end
            if end > total_patients:
                end = total_patients
            if end < start:
                patient_dirs = []
            else:
                patient_dirs = patient_dirs[start - 1:end]
            print(f"Patient range: {start}-{end} (total {total_patients} -> {len(patient_dirs)})", flush=True)

    # Resolve pause flag path
    if not PAUSE_FLAG_PATH:
        base = OUTPUT_ROOT if OUTPUT_ROOT else str(ROOT)
        if base:
            PAUSE_FLAG_PATH = str(Path(base) / "_pause.flag")

    print(f"Found {len(patient_dirs)} patient folders under {ROOT}")
    print(f"Modality filter: {normalize_modality_filter(MODALITY_FILTER)}", flush=True)

    info_path = PATIENT_INFO_PATH
    if not info_path:
        default_info = Path(__file__).with_name("勾图病人信息表.xlsx")
        if default_info.exists():
            info_path = str(default_info)
    info_headers, info_rows = _read_table_rows(info_path)
    inferred_cols = _infer_info_cols(info_headers)
    info_cols = {
        "name": PATIENT_INFO_NAME_COL or inferred_cols.get("name", ""),
        "id": PATIENT_INFO_ID_COL or inferred_cols.get("id", ""),
        "seq": PATIENT_INFO_SEQ_COL or inferred_cols.get("seq", ""),
    }
    summary_rows = []
    summary_dynamic_keys = set()

    # Pre-scan to compute total series for progress (CT/MR only)
    series_tasks = []
    total_series = 0
    for patient in patient_dirs:
        series_map = collect_series_by_uid(patient)
        series_tasks.append((patient, series_map))
        if not series_map:
            continue
        for uid, info in series_map.items():
            modality = (info.get("modality") or "").upper()
            if not modality_allowed(modality):
                continue
            if modality == "CT" and not CT_MODEL:
                continue
            if modality == "MR" and not MR_MODEL:
                continue
            total_series += 1

    done_series = 0
    for patient, series_map in series_tasks:
        print("\n==============================", flush=True)
        print("Patient:", patient.name, flush=True)

        if not series_map:
            print("No DICOM series found, skip.", flush=True)
            continue

        out_base = (Path(OUTPUT_ROOT) / patient.name / "nnunet_out") if OUTPUT_ROOT else (patient / "nnunet_out")
        out_base.mkdir(parents=True, exist_ok=True)

        for uid, info in series_map.items():
            modality = (info.get("modality") or "").upper()
            desc = info.get("desc") or ""
            patient_name = info.get("patient_name") or ""
            patient_id = info.get("patient_id") or ""
            accession = info.get("accession") or ""
            study_id = info.get("study_id") or ""
            imaging_no_file = info.get("imaging_no_file") or ""
            imaging_no = accession or study_id or patient_id or imaging_no_file
            series_name = safe_name(desc if desc else uid)

            if modality not in ("CT", "MR"):
                continue

            if not modality_allowed(modality):
                print(f"[SKIP] {modality} series filtered by modality filter: {normalize_modality_filter(MODALITY_FILTER)}", flush=True)
                continue

            if modality == "CT" and not CT_MODEL:
                print("[SKIP] CT series found but CT model fold is empty. Set --ct-fold to enable.", flush=True)
                continue
            if modality == "MR" and not MR_MODEL:
                print("[SKIP] MR series found but MR model fold is empty. Set --mr-fold to enable.", flush=True)
                continue

            done_series += 1
            if total_series > 0:
                print(f"[PROGRESS] {done_series}/{total_series} patient={patient.name} series={series_name} modality={modality}", flush=True)

            out_dir = out_base / f"{modality}_{series_name}"
            out_dir.mkdir(parents=True, exist_ok=True)

            # collect DICOMs of this series to a temp dir (more robust for dcm2niix)
            tmp_dcm = out_dir / "_dicom"
            if tmp_dcm.exists():
                shutil.rmtree(tmp_dcm)
            tmp_dcm.mkdir(parents=True)

            # copy all dicoms in this series
            # 说明：原始文件名经常重复（IM0001.dcm 等），直接 copy 会覆盖。
            # 所以统一改名为 000000.dcm, 000001.dcm...
            for i, f in enumerate(sorted(info["files"], key=lambda x: str(x))):
                shutil.copy2(f, tmp_dcm / f"{i:06d}.dcm")

            try:
                # 1) DICOM -> NIfTI
                _wait_if_paused(PAUSE_FLAG_PATH)
                print(f"[STEP] dcm2niix: {modality} {series_name}", flush=True)
                image_nifti = dcm2niix_convert(tmp_dcm, out_dir, out_prefix="image")
                # 统一保存一份固定文件名，方便后续查看
                image_nifti_fixed = out_dir / "image.nii.gz"
                if image_nifti != image_nifti_fixed:
                    shutil.copy2(image_nifti, image_nifti_fixed)
                image_nifti = image_nifti_fixed

                # 2) nnU-Net predict
                _wait_if_paused(PAUSE_FLAG_PATH)
                print(f"[STEP] nnU-Net predict: {modality} {series_name}", flush=True)
                uid_hash = hashlib.md5(uid.encode("utf-8")).hexdigest()[:8]
                case_id = f"case_{patient.name}_{uid_hash}"
                mask_nifti = nnunet_predict(image_nifti, out_dir, modality, case_id=case_id)
                print(f"[STEP] nnU-Net done, mask at: {mask_nifti}", flush=True)

                # 3) Slicer convert to .nrrd + .seg.nrrd
                _wait_if_paused(PAUSE_FLAG_PATH)
                print(f"[STEP] Slicer convert to .seg.nrrd: {modality} {series_name}", flush=True)
                out_image_nrrd = out_dir / "image.nrrd"
                out_seg_nrrd = out_dir / "mask.seg.nrrd"
                out_stats_csv = out_dir / STATS_CSV_NAME if STATS_CSV_NAME else None
                # Decide label-name mapping
                if modality == "CT":
                    label_json = CT_LABEL_NAMES_JSON
                    if not label_json:
                        label_json = build_label_names_from_dataset_json(CT_DATASET_JSON, out_dir / "label_names_ct.json") if (CT_DATASET_JSON and Path(CT_DATASET_JSON).exists()) else ""
                else:
                    label_json = MR_LABEL_NAMES_JSON
                    if not label_json:
                        label_json = build_label_names_from_dataset_json(MR_DATASET_JSON, out_dir / "label_names_mr.json")
                
                slicer_convert_to_seg(image_nifti, mask_nifti, out_image_nrrd, out_seg_nrrd, label_json, out_stats_csv)
                print(f"[STEP] Slicer done, seg at: {out_seg_nrrd}", flush=True)

                # 4) metadata
                meta = {
                    "patient": patient.name,
                    "series_uid": uid,
                    "series_desc": desc,
                    "modality": modality,
                    "ct_model": CT_MODEL,
                    "mr_model": MR_MODEL,
                    "device": DEVICE,
                    "image_nifti": str(image_nifti),
                    "mask_nifti": str(mask_nifti),
                    "image_nrrd": str(out_image_nrrd),
                    "seg_nrrd": str(out_seg_nrrd),
                }
                (out_dir / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

                print(f"[SUCCESS] patient={patient.name} series={series_name} modality={modality} out={out_dir}", flush=True)

                extra_keep = []
                if out_stats_csv:
                    extra_keep.append(out_stats_csv)
                if label_json:
                    try:
                        lp = Path(label_json)
                        if lp.exists() and lp.parent == out_dir:
                            extra_keep.append(lp)
                    except Exception:
                        pass
                cleanup_series_outputs(out_dir, KEEP_ONLY_NRRD, extra_keep=extra_keep)

                matched_row, match_status = _match_info_row(
                    info_rows,
                    info_cols,
                    folder_name=patient.name,
                    patient_name=patient_name,
                    imaging_no=imaging_no,
                )
                info_name = (matched_row.get(info_cols["name"], "") if (matched_row and info_cols.get("name")) else "")
                info_id = (matched_row.get(info_cols["id"], "") if (matched_row and info_cols.get("id")) else "")
                info_seq = (matched_row.get(info_cols["seq"], "") if (matched_row and info_cols.get("seq")) else "")
                final_name = info_name or patient_name
                final_id = info_id or imaging_no
                final_seq = info_seq or patient.name

                vol_fields, vol_keys = _stats_to_fields(out_stats_csv) if out_stats_csv else ({}, set())
                summary_dynamic_keys.update(vol_keys)
                row = {
                    "patient_name": final_name,
                    "seq": final_seq,
                    "imaging_no": final_id,
                    "series_name": series_name,
                    "series_desc": desc,
                }
                row.update(vol_fields)
                summary_rows.append(row)

            except Exception as e:
                print(f"[FAIL] patient={patient.name} series={series_name} modality={modality} error={e}", flush=True)

            finally:
                if KEEP_TMP_DICOM:
                    print(f"Keep tmp dicom at {tmp_dcm}", flush=True)
                else:
                    shutil.rmtree(tmp_dcm, ignore_errors=True)

    if summary_rows:
        if SUMMARY_CSV_PATH:
            summary_path = Path(SUMMARY_CSV_PATH)
        else:
            summary_root = Path(OUTPUT_ROOT) if OUTPUT_ROOT else ROOT
            summary_path = summary_root / "summary.csv"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = ["patient_name", "seq", "imaging_no", "series_name", "series_desc"] + sorted(summary_dynamic_keys)
        _write_summary(summary_path, summary_rows, fieldnames)
        print(f"[OK] Summary saved: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
