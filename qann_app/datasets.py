"""QANN dataset layer — detection, profiling, split preview, preprocessing.

Covers the proposal's first three workflow steps without a UI dependency:
  1. upload + type detection (tabular CSV/TSV, ZIP image archive, plain text)
  2. automatic profiling: shape, dtypes, missing values, class balance
  3. preprocessing pipeline + train/val/test split (default 70/15/15)

Everything numeric returned through json-safe conversion. NaN/Inf never reach Jinja.
"""

import csv
import io
import json
import random
import re
import shutil
import zipfile
from collections import Counter
from pathlib import Path

# Only the Python standard library is used here: the hosted Worker has no
# pandas, Pillow or NumPy. Image sizes come from file headers; CSV work uses
# the csv module; per-channel standardization still needs local NumPy+Pillow.

ALLOWED_EXT = {".csv", ".tsv", ".zip", ".txt"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
CAP = 512 * 1024 * 1024  # per-file cap; detection archives need more than classification ZIPs
PROFILE_ROW_LIMIT = 200_000
PREVIEW_ROWS = 5
MAX_ZIP_ENTRIES = 200_000
MAX_EXPANDED_BYTES = 2 * 1024 * 1024 * 1024

STEPS = ("drop_missing", "impute", "minmax", "onehot")


def _image_info(blob):
    """(width, height, mode) read from PNG/JPEG/GIF/BMP/WebP headers."""
    try:
        if blob[:8] == b"\x89PNG\r\n\x1a\n" and blob[12:16] == b"IHDR":
            width = int.from_bytes(blob[16:20], "big")
            height = int.from_bytes(blob[20:24], "big")
            color = blob[25]
            mode = {0: "L", 2: "RGB", 3: "P", 4: "LA", 6: "RGBA"}.get(color, "RGB")
            return width, height, mode
        if blob[:2] == b"\xff\xd8":
            index, size = 2, len(blob)
            while index + 9 < size:
                if blob[index] != 0xFF:
                    index += 1
                    continue
                marker = blob[index + 1]
                if marker in (0xD8, 0xD9) or 0xD0 <= marker <= 0xD7:
                    index += 2
                    continue
                segment = int.from_bytes(blob[index + 2:index + 4], "big")
                if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
                              0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                    height = int.from_bytes(blob[index + 5:index + 7], "big")
                    width = int.from_bytes(blob[index + 7:index + 9], "big")
                    comps = blob[index + 9]
                    return width, height, {1: "L", 3: "RGB", 4: "CMYK"}.get(comps, "RGB")
                if segment < 2:
                    break
                index += 2 + segment
            return None
        if blob[:6] in (b"GIF87a", b"GIF89a"):
            return (int.from_bytes(blob[6:8], "little"),
                    int.from_bytes(blob[8:10], "little"), "P")
        if blob[:2] == b"BM":
            width = int.from_bytes(blob[18:22], "little", signed=True)
            height = abs(int.from_bytes(blob[22:26], "little", signed=True))
            depth = int.from_bytes(blob[28:30], "little")
            return width, height, ("L" if depth <= 8 else "RGB")
        if blob[:4] == b"RIFF" and blob[8:12] == b"WEBP":
            chunk = blob[12:16]
            if chunk == b"VP8X":
                return (1 + int.from_bytes(blob[24:27], "little"),
                        1 + int.from_bytes(blob[27:30], "little"), "RGB")
            if chunk == b"VP8 ":
                return (int.from_bytes(blob[26:28], "little") & 0x3FFF,
                        int.from_bytes(blob[28:30], "little") & 0x3FFF, "RGB")
            if chunk == b"VP8L":
                bits = int.from_bytes(blob[21:25], "little")
                return ((bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1, "RGBA")
    except Exception:  # noqa: BLE001 - a corrupt header just means no dims
        return None
    return None


def _dims_label(blob):
    info = _image_info(blob)
    if not info:
        return None
    width, height, mode = info
    if not width or not height:
        return None
    return f"{width}\u00d7{height} \u00b7 {mode}"


def _open_text(path, encoding="utf-8-sig"):
    return io.TextIOWrapper(path.open("rb"), encoding=encoding, errors="replace", newline="")


def _rows_from_csv(text_or_handle, sep, limit=None):
    reader = csv.reader(text_or_handle, delimiter=sep)
    columns, rows = None, []
    for raw in reader:
        if not raw or (len(raw) == 1 and raw[0] == ""):
            continue
        if columns is None:
            columns = [str(cell).strip() for cell in raw]
            continue
        if limit is not None and len(rows) >= limit:
            break
        row = [str(cell) for cell in raw[:len(columns)]]
        if len(row) < len(columns):
            row += [""] * (len(columns) - len(row))
        rows.append(row)
    return columns or [], rows


def _read_table(path, limit=None):
    sep = "\t" if path.suffix.lower() == ".tsv" else ","
    with _open_text(path) as handle:
        return _rows_from_csv(handle, sep, limit)


def _rmtree(path):
    from .storage import cloud
    cloud.rmtree(path, ignore_errors=True)


# ---------------------------------------------------------------- json safety

def _json_safe(value):
    """Convert numpy/pandas scalars and NaN/Inf into JSON-legal Python."""
    try:
        if value != value or value in (float("inf"), float("-inf")):
            return None
    except TypeError:
        pass
    if hasattr(value, "item"):
        return _json_safe(value.item())
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def dumps_json(obj):
    return json.dumps(_json_safe(obj), ensure_ascii=False, separators=(",", ":"))


# ------------------------------------------------------------------- detection

def detect_kind(path: Path):
    ext = path.suffix.lower()
    if ext in (".csv", ".tsv"):
        return "tabular"
    if ext == ".txt":
        return "text"
    if ext == ".zip":
        try:
            with zipfile.ZipFile(path) as zf:
                names = zf.namelist()
        except zipfile.BadZipFile:
            return None
        if has_detection_layout(names):
            return "detection_yolo"
        if has_train_test_layout(names):
            return "image_train_test"
        if any(Path(n).suffix.lower() in IMAGE_EXTS for n in names):
            return "image_archive"
        if any(n.lower().endswith((".csv", ".tsv")) for n in names):
            return "tabular"  # a CSV shipped inside an archive still profiles as tabular
        if has_text_folder_layout(names):
            return "text_folders"
        return "archived"
    return None


SPLITS = ("train", "test", "val")
SPLIT_ORDER = ("train", "val", "test")
SPLIT_LABEL = {"train": "Train", "val": "Validation", "test": "Test"}

# Folder names people actually ship. Aliases fold onto one canonical split.
SPLIT_ALIASES = {
    "train": "train", "training": "train",
    "val": "val", "valid": "val", "validation": "val", "dev": "val",
    "test": "test", "testing": "test",
}


def _split_and_class(filename):
    """Read split + class out of a ZIP member path.

    Accepts train/<class>/img.png with an optional wrapper folder above it
    (train/<class>/img.png), and treats the folder directly inside the split as
    the class, so train/<class>/<any subfolder>/img.png still counts. Hidden and
    macOS resource-fork entries are skipped.
    """
    parts = [p for p in filename.split("/") if p]
    if len(parts) < 3 or "__MACOSX" in parts:
        return None, None
    if Path(parts[-1]).suffix.lower() not in IMAGE_EXTS:
        return None, None
    if any(Path(p).name.startswith(".") for p in parts):
        return None, None
    for i, part in enumerate(parts[:-2]):
        split = SPLIT_ALIASES.get(part.lower())
        if split:
            return split, parts[i + 1]
    return None, None


def has_train_test_layout(names):
    """True when a ZIP carries split folders — train/…/class/image — with test/
    and/or val/ alongside. Classes are always read from folder names."""
    seen = {_split_and_class(name)[0] for name in names}
    return "train" in seen


# ------------------------------------------------------- detection (YOLO) data

DETECT_AUGMENTATION = {
    "standard": "YOLO defaults — mosaic, hflip, HSV, scale",
    "light": "light — mosaic 0.5, hflip 0.5, HSV, no mixup",
    "none": "none — no augmentation",
}


def _yaml_names(text):
    """Read `nc` and `names` from a data.yaml without a YAML dependency."""
    nc = None
    match = re.search(r"^\s*nc\s*:\s*(\d+)\s*$", text, re.MULTILINE)
    if match:
        nc = int(match.group(1))
    names = []
    inline = re.search(r"^\s*names\s*:\s*\[(.*?)\]\s*$", text, re.MULTILINE)
    if inline:
        names = [item.strip().strip("'\"") for item in inline.group(1).split(",") if item.strip()]
    else:
        block = re.search(r"^\s*names\s*:\s*\n((?:\s+[^\n]*\n?)+)", text, re.MULTILINE)
        if block:
            entries = {}
            for line in block.group(1).splitlines():
                item = re.match(r"\s*(\d+)\s*:\s*(.+?)\s*$", line)
                if item:
                    entries[int(item.group(1))] = item.group(2).strip().strip("'\"")
            names = [entries[index] for index in sorted(entries)]
    return names, nc


def _detection_entry(filename):
    """Classify a ZIP member as image/label/yaml inside a split folder.

    Accepts both `images/train/a.jpg` and `train/images/a.jpg`; the split is
    whichever path segment matches a split alias, and the tail below it is the
    file's key inside that split.
    """
    parts = [p for p in filename.split("/") if p]
    if not parts or "__MACOSX" in parts:
        return None
    if any(Path(p).name.startswith(".") for p in parts):
        return None
    name = parts[-1].lower()
    ext = Path(name).suffix.lower()
    if ext in IMAGE_EXTS:
        kind = "image"
    elif ext == ".txt":
        kind = "label"
    elif name in ("data.yaml", "data.yml"):
        return "yaml", None, parts
    else:
        return None
    split, index = None, None
    for position, part in enumerate(parts[:-1]):
        split = SPLIT_ALIASES.get(part.lower())
        if split:
            index = position
            break
    if split is None or index is None:
        return None
    return kind, split, parts[index + 1:]


def has_detection_layout(names):
    images = labels = 0
    for member in names:
        entry = _detection_entry(member)
        if entry is None:
            continue
        if entry[0] == "image":
            images += 1
        elif entry[0] == "label":
            labels += 1
        if images and labels:
            return True
    return False


def _relative_key(tail, folder):
    """Strip an optional images/ or labels/ folder from a member tail."""
    parts = [p for p in tail if p]
    if parts and parts[0].lower() == folder:
        parts = parts[1:]
    return "/".join(parts)


def _read_label(blob, n_classes):
    """Validate one YOLO label file. Returns (valid_lines, dropped)."""
    try:
        text = blob.decode("utf-8", errors="replace")
    except Exception:
        return [], 1
    valid, dropped = [], 0
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        fields = line.split()
        if len(fields) < 5:
            dropped += 1
            continue
        try:
            index = int(float(fields[0]))
            values = [float(value) for value in fields[1:5]]
        except ValueError:
            dropped += 1
            continue
        if index < 0 or (n_classes and index >= n_classes):
            dropped += 1
            continue
        if any(value < 0.0 or value > 1.0 for value in values) or values[2] <= 0 or values[3] <= 0:
            dropped += 1
            continue
        valid.append((index, values))
    return valid, dropped


def profile_detection(path: Path):
    """Profile a YOLO-format ZIP: splits, classes, boxes and label warnings."""
    with zipfile.ZipFile(path) as zf:
        infos = [zi for zi in zf.infolist() if not zi.is_dir()]
        images = {split: {} for split in SPLITS}
        labels = {split: {} for split in SPLITS}
        names = []
        declared_nc = None
        first_dims = None
        dropped = 0

        for zi in infos:
            entry = _detection_entry(zi.filename)
            if entry is None:
                continue
            kind, split, tail = entry
            if kind == "yaml":
                try:
                    names, declared_nc = _yaml_names(zf.read(zi).decode("utf-8", errors="replace"))
                except Exception:
                    names, declared_nc = [], None
            elif kind == "image":
                images[split][_relative_key(tail, "images")] = zi.filename
            else:
                labels[split][_relative_key(tail, "labels")] = zi.filename

        # Labels are read after the YAML so out-of-range classes can be checked.
        n_classes = max(len(names), declared_nc or 0)
        for split in SPLITS:
            for key in list(labels[split].keys()):
                member = labels[split][key]
                try:
                    blob = zf.read(member)
                except KeyError:
                    continue
                valid, bad = _read_label(blob, n_classes)
                dropped += bad
                labels[split][key] = valid

        if not names:
            maximum = -1
            for split in SPLITS:
                for valid in labels[split].values():
                    for index, _ in valid:
                        maximum = max(maximum, index)
            n_classes = max(n_classes, maximum + 1)
            names = [f"class_{index}" for index in range(n_classes)]
        while len(names) < n_classes:
            names.append(f"class_{len(names)}")

        sample_paths = []
        for split in SPLIT_ORDER:
            for key, member in images[split].items():
                if len(sample_paths) < 6:
                    sample_paths.append(member)
                if first_dims is None:
                    try:
                        with zf.open(member) as handle:
                            first_dims = _dims_label(handle.read())
                    except Exception:
                        pass

        counts = {split: len(images[split]) for split in SPLIT_ORDER}
        class_rows = []
        for index, name in enumerate(names):
            row = {"index": index, "name": name, "train": 0, "val": 0, "test": 0,
                   "instances": 0, "total": 0}
            for split in SPLIT_ORDER:
                for key, member in images[split].items():
                    label_key = str(Path(key).with_suffix(".txt"))
                    valid = labels[split].get(label_key) or []
                    hits = sum(1 for cls, _ in valid if cls == index)
                    if hits:
                        row[split] += 1
                        row["instances"] += hits
            row["total"] = row["train"] + row["val"] + row["test"]
            class_rows.append(row)

        labelled = {split: 0 for split in SPLITS}
        negatives = {split: 0 for split in SPLITS}
        missing = {split: 0 for split in SPLITS}
        empty = 0
        for split in SPLITS:
            for key in images[split]:
                label_key = str(Path(key).with_suffix(".txt"))
                if label_key not in labels[split]:
                    missing[split] += 1
                    continue
                labelled[split] += 1
                if not labels[split][label_key]:
                    negatives[split] += 1
                    empty += 1
        orphans = 0
        for split in SPLITS:
            image_labels = {str(Path(image).with_suffix(".txt")) for image in images[split]}
            orphans += sum(1 for key in labels[split] if key not in image_labels)

        warnings = []
        if not counts["train"]:
            warnings.append("no images in the train split")
        if not counts["val"]:
            warnings.append("no val/ split — 15% of train/ is held back when a version is frozen")
        if not counts["test"]:
            warnings.append("no test/ split — held-out metrics use the val split")
        if dropped:
            warnings.append(f"{dropped:,} malformed label line(s) will be dropped")
        if missing["train"]:
            warnings.append(f"{missing['train']:,} train image(s) have no label file (kept as negatives)")
        if orphans:
            warnings.append(f"{orphans:,} label file(s) have no matching image")
        if counts["train"] and class_rows:
            thin = [row["name"] for row in class_rows if row["train"] == 0]
            if thin:
                warnings.append("no train examples for: " + ", ".join(thin[:6]))

    return {
        "layout": "yolo",
        "classes": class_rows,
        "class_labels": names,
        "n_classes": len(names),
        "counts": counts,
        "split": counts,
        "total_images": sum(counts.values()),
        "labelled": labelled,
        "negative_images": negatives,
        "empty_labels": empty,
        "missing_labels": missing,
        "orphan_labels": orphans,
        "dropped_labels": dropped,
        "instances": sum(row["instances"] for row in class_rows),
        "first_dims": first_dims,
        "sample_paths": sample_paths,
        "warnings": warnings,
        "preview": [Path(p).name for p in sample_paths],
        "columns_info": [],
        "preview_cols": [],
        "class_balance": None,
    }


def _safe_part(name):
    keep = [c for c in Path(name).name if c.isalnum() or c in "._-"]
    return "".join(keep).strip(".") or "file"


def _write_detection_yaml(dst_root: Path, names):
    lines = [f"path: {dst_root}", "train: images/train", "val: images/val"]
    test_dir = dst_root / "images" / "test"
    if test_dir.is_dir() and any(test_dir.iterdir()):
        lines.append("test: images/test")
    lines.append(f"nc: {len(names)}")
    lines.append("names:")
    for index, name in enumerate(names):
        safe = str(name).replace("'", "''")
        lines.append(f"  {index}: '{safe}'")
    (dst_root / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _carve_detection_val(dst_root: Path, fraction=0.15):
    """Hold back a deterministic slice of train/ as val/ when none was shipped."""
    train_images = dst_root / "images" / "train"
    train_labels = dst_root / "labels" / "train"
    if not train_images.is_dir():
        return 0
    images = sorted(path for path in train_images.iterdir() if path.suffix.lower() in IMAGE_EXTS)
    take = max(1, int(round(len(images) * fraction))) if len(images) > 4 else 0
    take = min(take, max(0, len(images) - 1))
    if not take:
        return 0
    step = max(1, len(images) // take)
    picked = images[::step][:take]
    (dst_root / "images" / "val").mkdir(parents=True, exist_ok=True)
    (dst_root / "labels" / "val").mkdir(parents=True, exist_ok=True)
    for image in picked:
        shutil.move(str(image), str(dst_root / "images" / "val" / image.name))
        label = train_labels / (image.stem + ".txt")
        if label.exists():
            shutil.move(str(label), str(dst_root / "labels" / "val" / label.name))
    return len(picked)


def prepare_detection(src: Path, dst_root: Path, dst_meta: Path, cfg: dict,
                      extract: bool = True):
    """Extract a YOLO ZIP into an immutable, canonical version directory.

    Output layout is always `images|labels/{train,val,test}` plus a generated
    `data.yaml`, so the trainer never has to guess the archive's layout.
    """
    try:
        imgsz = int(str(cfg.get("imgsz") or "640").strip())
    except (TypeError, ValueError):
        raise ValueError("Image size must be a whole number.")
    if imgsz < 64 or imgsz > 1280 or imgsz % 32:
        raise ValueError("Image size must be between 64 and 1280 and a multiple of 32.")
    augment = cfg.get("augment") or "standard"
    if augment not in DETECT_AUGMENTATION:
        raise ValueError("Choose an augmentation preset.")
    try:
        val_pct = float(str(cfg.get("val_pct") or "15").strip())
    except (TypeError, ValueError):
        raise ValueError("Validation percentage must be a number.")
    val_pct = max(5.0, min(40.0, val_pct))

    if extract:
        _rmtree(dst_root)
        for split in SPLIT_ORDER:
            (dst_root / "images" / split).mkdir(parents=True, exist_ok=True)
            (dst_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(src) as zf:
        infos = [zi for zi in zf.infolist() if not zi.is_dir()]
        if len(infos) > MAX_ZIP_ENTRIES:
            raise ValueError("That archive has too many entries — split it into smaller datasets.")
        expanded = sum(zi.file_size for zi in infos)
        if expanded > MAX_EXPANDED_BYTES:
            raise ValueError("That archive expands beyond 2 GB — split it into smaller datasets.")

        images = {split: {} for split in SPLITS}
        labels = {split: {} for split in SPLITS}
        names = []
        declared_nc = None
        for zi in infos:
            entry = _detection_entry(zi.filename)
            if entry is None:
                continue
            kind, split, tail = entry
            if kind == "yaml":
                names, declared_nc = _yaml_names(zf.read(zi).decode("utf-8", errors="replace"))
            elif kind == "image":
                images[split][_relative_key(tail, "images")] = zi
            else:
                labels[split][_relative_key(tail, "labels")] = zi

        if not any(images[split] for split in SPLITS):
            raise ValueError("No images were found in a train/ or val/ folder inside the archive.")
        if not images["train"]:
            raise ValueError("The archive has no train/ images — YOLO needs labels/train alongside.")

        n_classes = max(len(names), declared_nc or 0)
        valid_labels = {}
        dropped = 0
        for split in SPLITS:
            for key, zi in labels[split].items():
                valid, bad = _read_label(zf.read(zi), n_classes)
                dropped += bad
                valid_labels[(split, key)] = valid

        if not names:
            maximum = -1
            for (split, _), valid in valid_labels.items():
                for index, _ in valid:
                    maximum = max(maximum, index)
            n_classes = max(n_classes, maximum + 1)
            names = [f"class_{index}" for index in range(n_classes)]
        while len(names) < n_classes:
            names.append(f"class_{len(names)}")

        counts = {split: 0 for split in SPLIT_ORDER}
        written = {split: 0 for split in SPLIT_ORDER}
        for split in SPLIT_ORDER:
            for key in sorted(images[split]):
                base = _safe_part(key)
                stem = Path(base).stem or "image"
                ext = Path(base).suffix.lower() or ".jpg"
                if ext not in IMAGE_EXTS:
                    ext = ".jpg"
                candidate = stem
                serial = 1
                while extract and (dst_root / "images" / split / f"{candidate}{ext}").exists():
                    serial += 1
                    candidate = f"{stem}_{serial}"
                if extract:
                    image_path = dst_root / "images" / split / f"{candidate}{ext}"
                    image_path.write_bytes(zf.read(images[split][key]))
                counts[split] += 1

                label_key = str(Path(key).with_suffix(".txt"))
                valid = valid_labels.get((split, label_key)) or []
                if extract:
                    label_path = dst_root / "labels" / split / f"{candidate}.txt"
                    label_path.write_text(
                        "".join(
                            f"{index} {values[0]:.6f} {values[1]:.6f} {values[2]:.6f} {values[3]:.6f}\n"
                            for index, values in valid
                        ),
                        encoding="utf-8",
                    )
            written[split] += 1

    carved = 0
    if counts["val"] == 0 and counts["train"] > 4:
        if extract:
            carved = _carve_detection_val(dst_root, val_pct / 100.0)
        else:
            carved = max(1, int(round(counts["train"] * val_pct / 100.0)))
            carved = min(carved, max(0, counts["train"] - 1))
        counts["train"] -= carved
        counts["val"] += carved
    if counts["val"] == 0:
        raise ValueError("The archive has no validation images and too few train images to hold any back.")

    if extract:
        _write_detection_yaml(dst_root, names)
    stats = {
        "kind": "detection",
        "imgsz": imgsz,
        "counts": counts,
        "classes": len(names),
        "class_labels": names,
        "augmentation": [DETECT_AUGMENTATION[augment]],
        "augment": augment,
        "val_pct": val_pct,
        "carved_val": carved,
        "dropped_labels": dropped,
        "instances": sum(len(valid) for valid in valid_labels.values()),
    }
    meta = {
        "stats": stats,
        "meta": {
            "detection": {
                "imgsz": imgsz,
                "augment": augment,
                "val_pct": val_pct,
                "root": "dataset",
                "class_labels": names,
                "counts": counts,
            }
        },
    }
    dst_meta.write_text(dumps_json(meta))
    return stats


# ------------------------------------------------------------------- profiling

def _is_image_archive(path: Path) -> bool:
    return detect_kind(path) == "image_archive"


def dataset_kind_label(kind: str) -> str:
    return {
        "tabular": "Tabular",
        "image_archive": "Image archive",
        "image_train_test": "Image splits",
        "image_generation": "Image dataset",
        "detection_yolo": "YOLO detection",
        "text": "Text",
        "text_folders": "Text folders",
        "archived": "Archive",
    }.get(kind, kind)


def split_counts(n, fracs=(0.70, 0.15, 0.15)):
    train = round(n * fracs[0])
    val = round(n * fracs[1])
    test = max(0, n - train - val)
    return {"train": train, "val": val, "test": test}


NA_TOKENS = {"", "na", "n/a", "nan", "null", "none", "#n/a"}


def _cell_missing(value):
    return value is None or str(value).strip().lower() in NA_TOKENS


def _parse_number(value):
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        number = float(text)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def _fmt_num(value):
    if value == int(value) and abs(value) < 1e15:
        return str(int(value))
    return format(value, ".10g")


def _class_balance(values, max_items=8):
    counts = Counter(str(value) for value in values if not _cell_missing(value))
    if len(counts) < 2 or len(counts) > 30:
        return None
    total = sum(counts.values())
    return [
        {"value": str(value), "count": int(count), "pct": round(100 * count / total, 1)}
        for value, count in counts.most_common(max_items)
    ]


def _column_kinds(columns, rows):
    """Per-column dtype guess: numeric when every present cell is a number."""
    kinds = {}
    for index, name in enumerate(columns):
        present = [row[index] for row in rows if not _cell_missing(row[index])]
        numbers = [_parse_number(value) for value in present]
        numeric = bool(present) and all(number is not None for number in numbers)
        if numeric:
            integral = all(number == int(number) and abs(number) < 1e15 for number in numbers)
            dtype = "int64" if integral else "float64"
        else:
            dtype = "object"
        kinds[name] = {"index": index, "numeric": numeric, "dtype": dtype}
    return kinds


def _columns_info(columns, rows, kinds):
    infos = []
    for name in columns:
        index = kinds[name]["index"]
        values = [row[index] for row in rows]
        missing = sum(1 for value in values if _cell_missing(value))
        unique = len({str(value) for value in values if not _cell_missing(value)})
        infos.append({
            "column": name,
            "missing": int(missing),
            "dtype": kinds[name]["dtype"],
            "unique": int(unique),
            "_order": index,
        })
    infos.sort(key=lambda item: (-item["missing"], item["_order"]))
    return [{key: value for key, value in item.items() if key != "_order"} for item in infos]


def profile_tabular(path: Path):
    columns, rows = _read_table(path, PROFILE_ROW_LIMIT)
    kinds = _column_kinds(columns, rows)
    numeric = [name for name in columns if kinds[name]["numeric"]]
    categorical = [name for name in columns if not kinds[name]["numeric"]]
    total_cells = len(rows) * max(len(columns), 1)
    miss = sum(1 for row in rows for value in row if _cell_missing(value))

    label_col = next(
        (c for c in columns if c.lower() in ("label", "target", "class", "diagnosis", "y")),
        None,
    )
    balance = None
    if label_col:
        index = kinds[label_col]["index"]
        balance = _class_balance([row[index] for row in rows])

    preview = []
    for row in rows[:PREVIEW_ROWS]:
        record = {}
        for name in columns:
            index = kinds[name]["index"]
            value = row[index]
            if _cell_missing(value):
                record[name] = None
            elif kinds[name]["numeric"]:
                number = _parse_number(value)
                record[name] = int(number) if kinds[name]["dtype"] == "int64" and number is not None else number
            else:
                record[name] = value
        preview.append(record)

    return {
        "rows": len(rows),
        "cols": len(columns),
        "columns_info": _columns_info(columns, rows, kinds)[:12],
        "numeric_cols": len(numeric),
        "categorical_cols": len(categorical),
        "missing_cells": miss,
        "missing_pct": round(100 * miss / max(total_cells, 1), 2),
        "split": split_counts(len(rows)),
        "class_balance": balance,
        "class_balance_col": label_col if balance else None,
        "preview": preview,
        "preview_cols": list(columns),
    }


TEXT_COLUMN_NAMES = (
    "text", "sentence", "review", "document", "content", "comment", "message",
    "tweet", "body", "title", "description", "input", "prompt", "abstract",
)
LABEL_COLUMN_NAMES = (
    "label", "target", "class", "category", "sentiment", "diagnosis", "y",
    "output", "intent", "topic", "label_name", "class_name",
)
SPLIT_COLUMN_NAMES = ("split", "set", "partition", "subset", "fold", "phase")

# Word pieces plus punctuation. Lowercasing is optional so cased text remains
# available, but the vocabulary is always built with the frozen setting.
TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?|[^\sa-z0-9]", re.IGNORECASE)
MAX_VOCAB = 50_000


def tokenize_text(text, lowercase=True):
    """The RNN tokenizer. BERT uses its own WordPiece tokenizer instead."""
    value = str(text or "")
    if lowercase:
        value = value.lower()
    return TOKEN_RE.findall(value)


def _text_folder_entry(filename):
    """Classify a ZIP member as a labelled text file inside a split folder."""
    parts = [p for p in filename.split("/") if p]
    if len(parts) < 3 or "__MACOSX" in parts:
        return None
    if Path(parts[-1]).suffix.lower() != ".txt":
        return None
    if any(Path(p).name.startswith(".") for p in parts):
        return None
    for index, part in enumerate(parts[:-2]):
        split = SPLIT_ALIASES.get(part.lower())
        if split:
            return split, parts[index + 1]
    return None


def has_text_folder_layout(names):
    return any(_text_folder_entry(name) for name in names)


def _text_column_pick(columns, rows):
    """Find the text, label and optional split columns of a table."""
    by_lower = {str(column).strip().lower(): column for column in columns}
    text_col = next((by_lower[name] for name in TEXT_COLUMN_NAMES if name in by_lower), None)
    split_col = next((by_lower[name] for name in SPLIT_COLUMN_NAMES if name in by_lower), None)
    label_col = next(
        (by_lower[name] for name in LABEL_COLUMN_NAMES
         if name in by_lower and by_lower[name] not in (text_col, split_col)),
        None,
    )
    index_of = {column: index for index, column in enumerate(columns)}
    count = max(len(rows), 1)

    def cells(column):
        index = index_of[column]
        return [str(row[index]) for row in rows]

    remaining = [column for column in columns if column not in (text_col, split_col)]
    if text_col is None and remaining:
        lengths = {column: sum(len(value) for value in cells(column)) / count
                   for column in remaining}
        text_col = max(remaining, key=lambda column: lengths[column])

    if label_col is None:
        candidates = []
        for column in remaining:
            if column == text_col:
                continue
            values = cells(column)
            unique = len({value for value in values if value.strip()})
            average = sum(len(value) for value in values) / count
            if 2 <= unique <= 30 and average <= 40:
                candidates.append((unique, column))
        if candidates:
            label_col = min(candidates)[1]

    return text_col, label_col, split_col


def _text_balance(labels):
    counts = Counter(labels)
    if len(counts) < 2 or len(counts) > 30:
        return None
    total = sum(counts.values())
    return [
        {"value": str(value), "count": int(count), "pct": round(100 * count / total, 1)}
        for value, count in counts.most_common(30)
    ]


def _text_shape(texts, lowercase=True):
    chars = [len(str(text)) for text in texts] or [0]
    words = [len(str(text).split()) for text in texts] or [0]
    tokens = [len(tokenize_text(text, lowercase)) for text in texts] or [0]
    return {
        "chars": int(sum(chars)),
        "avg_chars": round(sum(chars) / max(len(chars), 1)),
        "max_chars": int(max(chars)),
        "avg_words": round(sum(words) / max(len(words), 1)),
        "avg_tokens": round(sum(tokens) / max(len(tokens), 1)),
        "max_tokens": int(max(tokens)),
    }


def _text_profile_from_rows(rows, layout, columns=(), text_column=None,
                            label_column=None, split_column=None, dropped=0,
                            warnings=None):
    texts = [row["text"] for row in rows]
    labels = [row["label"] for row in rows if row.get("label")]
    unique_labels = sorted(set(labels))
    counts = {split: 0 for split in SPLIT_ORDER}
    for row in rows:
        split = row.get("split")
        if split in counts:
            counts[split] += 1
    if not any(counts.values()):
        counts = split_counts(len(rows))
    shape = _text_shape(texts)
    duplicates = len(texts) - len({str(text).strip() for text in texts})
    return {
        "layout": layout,
        "labelled": bool(text_column and label_column and len(unique_labels) >= 2),
        "rows": len(rows),
        "lines": len(rows),
        "cols": len(columns),
        "columns": list(columns),
        "text_column": text_column,
        "label_column": label_column,
        "split_column": split_column,
        "class_labels": unique_labels,
        "n_classes": len(unique_labels),
        "class_balance": _text_balance(labels),
        "counts": counts,
        "split": counts,
        "dropped": int(dropped),
        "duplicates": int(duplicates),
        "samples": [
            {"text": str(row["text"])[:240], "label": row.get("label") or None}
            for row in rows[:5]
        ],
        "warnings": list(warnings or []),
        **shape,
    }


def _read_text_table(path: Path, limit=None):
    """Read a labelled CSV/TSV into rows, using the same column detection as profiling."""
    columns, raw_rows = _read_table(path, limit)
    if not columns:
        raise ValueError("The file has no columns.")
    text_col, label_col, split_col = _text_column_pick(columns, raw_rows)
    index_of = {column: index for index, column in enumerate(columns)}
    rows, dropped = [], 0
    for raw in raw_rows:
        def cell(column):
            if column is None:
                return ""
            value = raw[index_of[column]]
            return "" if value is None else str(value)

        text = cell(text_col).strip() if text_col else ""
        label = cell(label_col).strip() if label_col else ""
        raw_split = cell(split_col).strip().lower() if split_col else ""
        if not text or (label_col and not label):
            dropped += 1
            continue
        rows.append({
            "text": text,
            "label": label,
            "split": SPLIT_ALIASES.get(raw_split),
        })
    return {
        "rows": rows,
        "dropped": dropped,
        "columns": list(columns),
        "text_column": text_col,
        "label_column": label_col,
        "split_column": split_col,
    }


def profile_text_table(path: Path):
    """Profile a labelled CSV/TSV: text column, label column, optional split."""
    parsed = _read_text_table(path, PROFILE_ROW_LIMIT)
    rows, dropped = parsed["rows"], parsed["dropped"]
    text_col, label_col = parsed["text_column"], parsed["label_column"]
    split_col = parsed["split_column"]

    warnings = []
    if not text_col:
        warnings.append("No text column could be detected — name it text, sentence, "
                        "review, content or similar.")
    if not label_col:
        warnings.append("No label column could be detected — text classification needs "
                        "one label per row.")
    if label_col and len({row['label'] for row in rows if row.get('label')}) < 2:
        warnings.append("Fewer than two labels were found, so there is nothing to separate.")
    if dropped:
        warnings.append(f"{dropped:,} row(s) with an empty text or label were skipped.")
    if split_col:
        warnings.append(f"Split column “{split_col}” is used when a version is frozen.")
    else:
        warnings.append("No split column — a version freezes a stratified 70/15/15 split.")

    return _text_profile_from_rows(
        rows, "csv", parsed["columns"], text_col, label_col, split_col,
        dropped, warnings,
    )


def _read_text_lines(path: Path, limit=None):
    """Parse a .txt corpus: label<TAB>text lines, or bare unlabelled lines."""
    raw = path.read_bytes().decode("utf-8", errors="replace")
    lines = [line for line in raw.splitlines() if line.strip()]
    if limit is not None:
        lines = lines[:limit]
    if not lines:
        raise ValueError("The text file is empty.")

    tabbed = [line for line in lines if "\t" in line]
    if not tabbed:
        return {
            "rows": [{"text": line.strip(), "label": "", "split": None} for line in lines],
            "labelled": False,
            "dropped": 0,
            "text_first": False,
            "columns": [],
        }

    split_rows, missing_tab = [], 0
    for line in lines:
        if "\t" not in line:
            missing_tab += 1
            continue
        split_rows.append(line.split("\t", 1))
    if not split_rows:
        return {
            "rows": [{"text": line.strip(), "label": "", "split": None} for line in lines],
            "labelled": False,
            "dropped": 0,
            "text_first": False,
            "columns": [],
        }

    first = [part.strip().lower() for part in split_rows[0]]
    label_first = first[0] in LABEL_COLUMN_NAMES and first[1] in TEXT_COLUMN_NAMES
    text_first = first[0] in TEXT_COLUMN_NAMES and first[1] in LABEL_COLUMN_NAMES
    if label_first or text_first:
        split_rows = split_rows[1:]
    elif len({part[0].strip() for part in split_rows}) > min(30, len(split_rows) // 2):
        # The first field is far more varied than a label column should be.
        text_first = True
    rows, dropped = [], missing_tab
    for left, right in split_rows:
        label, text = (right, left) if text_first else (left, right)
        label, text = label.strip(), text.strip()
        if not text or not label:
            dropped += 1
            continue
        rows.append({"text": text, "label": label, "split": None})
    return {
        "rows": rows,
        "labelled": bool(rows),
        "dropped": dropped,
        "text_first": text_first,
        "columns": ("text", "label") if text_first else ("label", "text"),
    }


def profile_text_lines(path: Path):
    """Profile a .txt corpus: either ``label<TAB>text`` lines or bare text.

    A bare-text file is profiled but marked unlabelled; the upload page rejects
    it for a text-classification project because no model can learn a label
    that is not there.
    """
    parsed = _read_text_lines(path, PROFILE_ROW_LIMIT)
    rows = parsed["rows"]
    if not parsed["labelled"]:
        lines = [row["text"] for row in rows]
        shape = _text_shape(lines)
        return {
            "layout": "lines",
            "labelled": False,
            "rows": len(lines),
            "lines": len(lines),
            "cols": 1,
            "columns": [],
            "text_column": None,
            "label_column": None,
            "split_column": None,
            "class_labels": [],
            "n_classes": 0,
            "class_balance": None,
            "counts": split_counts(len(lines)),
            "split": split_counts(len(lines)),
            "dropped": 0,
            "duplicates": len(lines) - len({line.strip() for line in lines}),
            "samples": [{"text": line.strip()[:240], "label": None} for line in lines[:5]],
            "warnings": ["No labels found — upload label<TAB>text lines, a labelled CSV, "
                         "or a ZIP of train/<class>/*.txt."],
            **shape,
        }

    warnings = ["No split column in a .txt corpus — a version freezes a stratified "
                "70/15/15 split."]
    if parsed["dropped"]:
        warnings.append(f"{parsed['dropped']:,} line(s) with an empty text or label "
                        "were skipped.")
    return _text_profile_from_rows(
        rows, "lines", parsed["columns"],
        "text", "label", None, parsed["dropped"], warnings,
    )


def _read_text_folders(path: Path):
    """Read every .txt member of a train/<class>/ ZIP into labelled rows."""
    rows = []
    with zipfile.ZipFile(path) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            entry = _text_folder_entry(info.filename)
            if entry is None:
                continue
            split, cls = entry
            try:
                text = zf.read(info).decode("utf-8", errors="replace").strip()
            except Exception:
                continue
            if not text:
                continue
            rows.append({"text": text, "label": cls, "split": split})
    return rows


def profile_text_folders(path: Path):
    """Profile a ZIP laid out as train/<class>/*.txt, with optional val/test."""
    class_files = {split: {} for split in SPLITS}
    samples = []
    shape_texts = []
    total_chars = 0
    with zipfile.ZipFile(path) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            entry = _text_folder_entry(info.filename)
            if entry is None:
                continue
            split, cls = entry
            try:
                text = zf.read(info).decode("utf-8", errors="replace").strip()
            except Exception:
                text = ""
            if not text:
                continue
            class_files[split][cls] = class_files[split].get(cls, 0) + 1
            total_chars += len(text)
            if len(shape_texts) < 5000:
                shape_texts.append(text)
            if len(samples) < 5:
                samples.append({"text": text[:240], "label": cls})

    classes = sorted(set(class_files["train"]) | set(class_files["val"]) | set(class_files["test"]))
    counts = {split: sum(class_files[split].values()) for split in SPLIT_ORDER}
    rows_total = sum(counts.values())
    class_balance = []
    for cls in classes:
        n = sum(class_files[split].get(cls, 0) for split in SPLIT_ORDER)
        class_balance.append({"value": cls, "count": n,
                              "pct": round(100 * n / rows_total, 1) if rows_total else 0})
    warnings = []
    if not counts["val"]:
        warnings.append("No val/ split — a version holds back 15% of train/.")
    if not counts["test"]:
        warnings.append("No test/ split — a version holds back 15% of train/ for testing.")
    if not counts["train"]:
        warnings.append("No train/ split — the archive cannot be used for training.")
    shape = _text_shape(shape_texts)

    return {
        "layout": "folders",
        "labelled": bool(counts["train"] and len(classes) >= 2),
        "rows": rows_total,
        "lines": rows_total,
        "cols": 0,
        "columns": [],
        "text_column": None,
        "label_column": None,
        "split_column": None,
        "class_labels": classes,
        "n_classes": len(classes),
        "class_balance": class_balance or None,
        "counts": counts,
        "split": counts,
        "dropped": 0,
        "duplicates": 0,
        "samples": samples,
        "chars": total_chars,
        "avg_chars": shape["avg_chars"],
        "max_chars": shape["max_chars"],
        "avg_words": shape["avg_words"],
        "avg_tokens": shape["avg_tokens"],
        "max_tokens": shape["max_tokens"],
        "warnings": warnings,
    }


def profile_text(path: Path):
    """Backward-compatible entry point for a plain .txt corpus."""
    return profile_text_lines(path)


def profile_image_train_test(path: Path):
    """Profile a ZIP laid out as train/<class>/img.png with test/ and/or val/
    alongside. Returns per-split totals plus a class × split table and the
    cross-split consistency warnings the dataset page shows."""
    with zipfile.ZipFile(path) as zf:
        infos = [zi for zi in zf.infolist() if not zi.is_dir()]
        class_files = {split: {} for split in SPLITS}
        other_files = 0
        sample_paths = []
        first_dims = None
        for zi in infos:
            split, cls = _split_and_class(zi.filename)
            if split is None:
                other_files += 1
                continue
            class_files[split][cls] = class_files[split].get(cls, 0) + 1
            if len(sample_paths) < 6:
                sample_paths.append(zi.filename)
            if first_dims is None:
                try:
                    with zf.open(zi) as f:
                        first_dims = _dims_label(f.read())
                except Exception:
                    pass

    train, test, val = class_files["train"], class_files["test"], class_files["val"]
    # classes = union across every split folder present
    classes = sorted(set(train) | set(test) | set(val))
    class_rows = []
    for c in classes:
        counts = {"train": train.get(c, 0), "val": val.get(c, 0), "test": test.get(c, 0)}
        class_rows.append({"name": c, **counts, "total": sum(counts.values())})

    counts = {s: sum(class_files[s].values()) for s in SPLIT_ORDER}
    total = sum(counts.values())

    warnings = []
    for split_name, split_files in (("test", test), ("val", val)):
        if not split_files:
            continue
        missing = [c for c in classes if train.get(c) and c not in split_files]
        extra = [c for c in classes if split_files.get(c) and c not in train]
        if missing:
            warnings.append(f"no {split_name} images for: " + ", ".join(missing))
        if extra:
            warnings.append(f"classes only in {split_name}: " + ", ".join(extra))
    if not test and not val:
        warnings.append("no test/ or val/ folders in this archive — classes read from train/ only")
    if other_files:
        warnings.append(f"{other_files:,} non-image file(s) were ignored")

    return {
        "layout": "train/test",
        "classes": class_rows,
        "counts": counts,
        "split": counts,
        "total_images": total,
        "n_classes": len(class_rows),
        "class_labels": classes,
        "other_files": other_files,
        "first_dims": first_dims,
        "sample_paths": sample_paths,
        "warnings": warnings,
        "preview": [Path(p).name for p in sample_paths],
        "columns_info": [],
        "preview_cols": [],
        "class_balance": None,
    }


def profile_image_archive(path: Path):
    with zipfile.ZipFile(path) as zf:
        infos = [zi for zi in zf.infolist() if not zi.is_dir()]
        counts, sample_names = {}, []
        for zi in infos:
            ext = Path(zi.filename).suffix.lower()
            if ext in IMAGE_EXTS:
                counts[ext] = counts.get(ext, 0) + 1
                if len(sample_names) < 5:
                    sample_names.append(Path(zi.filename).name)
        first_dims = None
        try:
            for zi in infos:
                if Path(zi.filename).suffix.lower() in IMAGE_EXTS:
                    with zf.open(zi) as f:
                        first_dims = _dims_label(f.read())
                    break
        except Exception:
            first_dims = None
    return {
        "files": len(infos),
        "image_counts": counts,
        "other_files": sum(1 for zi in infos if Path(zi.filename).suffix.lower() not in IMAGE_EXTS),
        "sample_names": sample_names,
        "first_dims": first_dims,
        "split": split_counts(sum(counts.values())),
    }


def generation_members(names):
    """Image members of a ZIP for image generation — folder names are ignored."""
    members = []
    for name in names:
        if not name or name.endswith("/") or "__MACOSX" in name:
            continue
        parts = [part for part in name.split("/") if part]
        if not parts or any(Path(part).name.startswith(".") for part in parts):
            continue
        if Path(parts[-1]).suffix.lower() not in IMAGE_EXTS:
            continue
        members.append(name)
    return sorted(members)


def generation_split(n):
    """Deterministic 80/10/10 train/val/test counts for an unlabelled image pool."""
    n = max(0, int(n))
    if n < 4:
        return {"train": n, "val": 0, "test": 0}
    test = max(1, int(round(n * 0.10)))
    val = max(1, int(round(n * 0.10)))
    while n - val - test < 1 and (val > 0 or test > 0):
        if val >= test and val > 0:
            val -= 1
        elif test > 0:
            test -= 1
        else:
            break
    return {"train": n - val - test, "val": val, "test": test}


def profile_generation(path: Path):
    """Profile an unlabelled image ZIP for a GAN: counts, formats and first dims."""
    with zipfile.ZipFile(path) as zf:
        infos = [zi for zi in zf.infolist() if not zi.is_dir()]
        names = generation_members([zi.filename for zi in infos])
        counts_ext = {}
        first_dims = None
        sample_paths = []
        for name in names:
            ext = Path(name).suffix.lower()
            counts_ext[ext] = counts_ext.get(ext, 0) + 1
            if len(sample_paths) < 6:
                sample_paths.append(name)
            if first_dims is None:
                try:
                    with zf.open(name) as handle:
                        first_dims = _dims_label(handle.read())
                except Exception:
                    pass
    total = len(names)
    counts = generation_split(total)
    warnings = []
    if total < 10:
        warnings.append(f"only {total} image(s) found — image generation needs at least 10")
    if not total:
        warnings.append("no PNG, JPG, BMP or WebP images inside this archive")
    return {
        "layout": "images",
        "classes": [],
        "class_labels": [],
        "n_classes": 0,
        "counts": counts,
        "split": counts,
        "total_images": total,
        "image_counts": counts_ext,
        "first_dims": first_dims,
        "sample_paths": sample_paths,
        "preview": [Path(p).name for p in sample_paths],
        "warnings": warnings,
        "columns_info": [],
        "preview_cols": [],
        "class_balance": None,
    }


def prepare_generation(src: Path, dst_meta: Path, cfg: dict):
    """Freeze the GAN image contract: square size, channels and split counts."""
    try:
        size = int(str(cfg.get("image_size") or "64").strip())
    except (TypeError, ValueError):
        raise ValueError("Image size must be a whole number.")
    if size not in (16, 32, 64, 128, 256):
        raise ValueError("Image size must be 16, 32, 64, 128 or 256.")
    try:
        channels = int(str(cfg.get("channels") or "3").strip())
    except (TypeError, ValueError):
        raise ValueError("Channels must be 1 or 3.")
    if channels not in (1, 3):
        raise ValueError("Channels must be 1 (grayscale) or 3 (RGB).")

    with zipfile.ZipFile(src) as zf:
        infos = [zi for zi in zf.infolist() if not zi.is_dir()]
        names = generation_members([zi.filename for zi in infos])
    total = len(names)
    if total < 10:
        raise ValueError(
            f"Image generation needs at least 10 images to build train, validation "
            f"and test splits — this archive has {total}.")
    counts = generation_split(total)
    stats = {
        "kind": "gan",
        "resize": f"{size}\u00d7{size}",
        "image_size": size,
        "channels": channels,
        "counts": counts,
        "images": total,
        "normalize": "tanh [-1, 1]",
        "augmentation": [],
        "class_labels": [],
    }
    meta = {
        "stats": stats,
        "meta": {
            "gan": {
                "image_size": size,
                "resize": {"width": size, "height": size},
                "channels": channels,
                "counts": counts,
            }
        },
    }
    dst_meta.write_text(dumps_json(meta), encoding="utf-8")
    return stats


def profile_dataset(path: Path, task=None):
    kind = detect_kind(path)
    if kind is None:
        return None, None
    if task == "image_generation":
        if path.suffix.lower() != ".zip":
            return None, None
        try:
            profile = profile_generation(path)
        except Exception:
            return None, None
        if not profile.get("total_images"):
            return None, None
        return "image_generation", profile
    if task == "object_detection":
        try:
            return "detection_yolo", profile_detection(path)
        except Exception:
            return None, None
    if task == "text_classification":
        ext = path.suffix.lower()
        try:
            if ext in (".csv", ".tsv"):
                return "text", profile_text_table(path)
            if ext == ".txt":
                return "text", profile_text_lines(path)
            if ext == ".zip":
                with zipfile.ZipFile(path) as zf:
                    names = zf.namelist()
                if has_text_folder_layout(names):
                    return "text", profile_text_folders(path)
        except Exception:
            return None, None
        return None, None
    if kind == "tabular":
        try:
            return "tabular", profile_tabular(path)
        except Exception:
            return None, None
    if kind == "text":
        return "text", profile_text(path)
    if kind == "image_archive":
        return "image_archive", profile_image_archive(path)
    if kind == "image_train_test":
        try:
            return "image_train_test", profile_image_train_test(path)
        except Exception:
            return None, None
    return "archived", {"files": 0, "split": {"train": 0, "val": 0, "test": 0}}


def summarize(profile, kind):
    """One-line, human summary for list rows."""
    if kind == "tabular":
        return (f"{profile['rows']:,} rows × {profile['cols']} cols · "
                f"{profile['missing_pct']}% missing")
    if kind == "image_train_test":
        c = profile["counts"]
        parts = [f"train {c['train']:,}"]
        if c["val"]:
            parts.append(f"val {c['val']:,}")
        if c["test"]:
            parts.append(f"test {c['test']:,}")
        if profile["n_classes"]:
            n = profile["n_classes"]
            parts.append(f"{n} class" + ("" if n == 1 else "es"))
        return " · ".join(parts)
    if kind == "detection_yolo":
        c = profile["counts"]
        parts = [f"train {c['train']:,}", f"val {c['val']:,}"]
        if c["test"]:
            parts.append(f"test {c['test']:,}")
        parts.append(f"{profile['n_classes']} classes")
        parts.append(f"{profile['instances']:,} boxes")
        return " · ".join(parts)
    if kind == "text":
        rows = int(profile.get("rows", profile.get("lines", 0)) or 0)
        parts = [f"{rows:,} examples"]
        if not profile.get("labelled", True):
            parts.append("unlabelled")
        n_classes = profile.get("n_classes") or len(profile.get("class_labels") or [])
        if n_classes:
            parts.append(f"{n_classes} class" + ("" if n_classes == 1 else "es"))
        if profile.get("avg_tokens") is not None:
            parts.append(f"avg {profile['avg_tokens']} tokens")
        return " · ".join(parts)
    if kind == "image_generation":
        n_imgs = int(profile.get("total_images") or 0)
        exts = ", ".join(f"{v} {k}" for k, v in
                         (profile.get("image_counts") or {}).items()) or "no images"
        return f"{n_imgs:,} images · {exts}"
    if kind == "image_archive":
        n_imgs = sum(profile["image_counts"].values())
        exts = ", ".join(f"{v} {k}" for k, v in profile["image_counts"].items()) or "no images"
        return f"{n_imgs:,} images · {exts}"
    return f"{profile.get('files', 0):,} files"


def split_str(profile):
    s = profile["split"]
    return f"{s['train']:,}/{s['val']:,}/{s['test']:,}"


# ------------------------------------------------------------------ preprocessing

def load_tabular(path: Path):
    """Return (columns, rows) as strings from a CSV/TSV file or archive."""
    if path.suffix.lower() == ".zip" or detect_kind(path) == "image_archive":
        with zipfile.ZipFile(path) as zf:
            for name in zf.namelist():
                if name.lower().endswith((".csv", ".tsv")):
                    text = zf.read(name).decode("utf-8-sig", errors="replace")
                    sep = "\t" if name.lower().endswith(".tsv") else ","
                    return _rows_from_csv(io.StringIO(text, newline=""), sep)
        raise ValueError("No CSV found inside the archive.")
    return _read_table(path, None)


def prepare_tabular(src: Path, dst_csv: Path, dst_meta: Path, steps):
    """Apply the selected pipeline; persist the cleaned CSV + a JSON meta file
    carrying the scaler ranges and encoder output (what inference will need)."""
    unknown = [s for s in steps if s not in STEPS]
    if unknown:
        raise ValueError(f"Unknown pipeline step(s): {', '.join(unknown)}.")

    columns, rows = load_tabular(src)
    rows = [list(row) for row in rows]
    stats = {"rows_before": len(rows), "cols_before": len(columns), "steps": list(steps)}
    meta = {}
    kinds = _column_kinds(columns, rows)
    numeric_idx = [kinds[name]["index"] for name in columns if kinds[name]["numeric"]]
    missing_any = any(_cell_missing(value) for row in rows for value in row)

    if rows and missing_any:
        if "drop_missing" in steps:
            before = len(rows)
            rows = [row for row in rows if not any(_cell_missing(value) for value in row)]
            stats["rows_dropped"] = before - len(rows)
        elif "impute" in steps:
            for index in range(len(columns)):
                gaps = [r for r, row in enumerate(rows) if _cell_missing(row[index])]
                if not gaps:
                    continue
                if index in numeric_idx:
                    numbers = [_parse_number(row[index]) for row in rows
                               if not _cell_missing(row[index])]
                    numbers = [number for number in numbers if number is not None]
                    fill = sum(numbers) / len(numbers) if numbers else 0.0
                    for r in gaps:
                        rows[r][index] = _fmt_num(fill)
                else:
                    present = [str(row[index]) for row in rows
                               if not _cell_missing(row[index])]
                    fill = Counter(present).most_common(1)[0][0] if present else ""
                    for r in gaps:
                        rows[r][index] = fill
            stats["imputed"] = True
    else:
        stats["rows_dropped"] = 0

    if "minmax" in steps:
        ranges = {}
        for index in numeric_idx:
            numbers = [_parse_number(row[index]) for row in rows]
            numbers = [number for number in numbers if number is not None]
            if not numbers:
                continue
            lo, hi = min(numbers), max(numbers)
            ranges[columns[index]] = {"min": float(lo), "max": float(hi)}
            for row in rows:
                number = _parse_number(row[index])
                if number is None:
                    continue
                row[index] = _fmt_num((number - lo) / (hi - lo) if hi > lo else 0.0)
        meta["minmax"] = ranges

    if "onehot" in steps:
        obj = []
        for index in range(len(columns)):
            if index in numeric_idx:
                continue
            distinct = {str(row[index]) for row in rows
                        if not _cell_missing(row[index])}
            if distinct and len(distinct) <= 12:
                obj.append(columns[index])
        if obj:
            extras = []
            for index, name in enumerate(columns):
                if name not in obj:
                    continue
                distinct = sorted({str(row[index]) for row in rows
                                   if not _cell_missing(row[index])})
                for value in distinct:
                    extras.append((f"{name}_{value}", index, value))
            keep = [index for index, name in enumerate(columns) if name not in obj]
            encoded = []
            for row in rows:
                new_row = [row[index] for index in keep]
                new_row += ["1" if str(row[index]) == value else "0"
                            for _header, index, value in extras]
                encoded.append(new_row)
            rows = encoded
            columns = [columns[index] for index in keep] + [item[0] for item in extras]
            meta["onehot_cols"] = obj

    stats["rows_after"] = len(rows)
    stats["cols_after"] = len(columns)
    stats["missing_after"] = sum(1 for row in rows for value in row
                                 if _cell_missing(value))

    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(columns)
    for row in rows:
        writer.writerow(["" if _cell_missing(value) else value for value in row])
    dst_csv.write_text(out.getvalue(), encoding="utf-8")
    dst_meta.write_text(dumps_json({"stats": stats, "meta": meta}), encoding="utf-8")
    return stats


# ------------------------------------------------- image preprocessing pipeline

AUGMENTATIONS = {
    "fliph": "horizontal flip",
    "rot15": "rotate ±15°",
    "shift10": "shift ±10%",
}


def _positive_int(value, label, lo, hi):
    try:
        n = int(str(value).strip())
    except (TypeError, ValueError):
        raise ValueError(f"{label} must be a whole number.")
    if n < lo or n > hi:
        raise ValueError(f"{label} must be between {lo} and {hi}.")
    return n


def _channel_stats(src: Path, sample_limit=256):
    """Per-channel mean/std (0–1 floats) over a train-split sample.

    Uses Pillow thumbnails: statistics, not pixel-perfect reproduction."""
    try:
        import numpy as np
        from PIL import Image
    except ImportError:
        raise ValueError(
            "Per-channel standardization needs Pillow and NumPy, which the hosted "
            "app does not include. Pick min-max or none."
        )

    paths = []
    with zipfile.ZipFile(src) as zf:
        for name in zf.namelist():
            parts = name.split("/")
            if len(parts) >= 3 and parts[0].lower() == "train" \
                    and Path(name).suffix.lower() in IMAGE_EXTS:
                paths.append(name)
    if not paths:
        raise ValueError("No images found under train/ to compute statistics from.")

    acc_sum = np.zeros(3, dtype=np.float64)
    acc_sq = np.zeros(3, dtype=np.float64)
    n_pixels = 0
    used = 0
    with zipfile.ZipFile(src) as zf:
        for name in sorted(paths)[:sample_limit]:
            try:
                with zf.open(name) as f, Image.open(io.BytesIO(f.read())) as im:
                    im = im.convert("RGB")
                    if im.width > 128 or im.height > 128:
                        im.thumbnail((128, 128))
                    arr = np.asarray(im, dtype=np.float64) / 255.0
                acc_sum += arr.sum(axis=(0, 1))
                acc_sq += (arr ** 2).sum(axis=(0, 1))
                n_pixels += arr.shape[0] * arr.shape[1]
                used += 1
            except Exception:
                continue
    if n_pixels == 0:
        raise ValueError("Could not read any image from the train split.")
    mean = acc_sum / n_pixels
    std = np.sqrt(np.maximum(acc_sq / n_pixels - mean ** 2, 0.0))
    return (
        [round(v, 4) for v in mean.tolist()],
        [round(v, 4) for v in std.tolist()],
        used,
    )


def prepare_image(src: Path, dst_meta: Path, cfg: dict):
    """Validate and persist the image pipeline as trainer config (meta.json).

    Standardization statistics are computed here from a train-split sample;
    resize/normalize/augmentation are applied by the trainer's data loader.
    """
    width = _positive_int(cfg.get("resize_width"), "Resize width", 8, 1024)
    height = _positive_int(cfg.get("resize_height"), "Resize height", 8, 1024)
    normalize = cfg.get("normalize") or "none"
    if normalize not in ("none", "minmax", "standard"):
        raise ValueError("Normalize must be none, minmax, or standard.")
    aug = [key for key in AUGMENTATIONS if cfg.get(f"aug_{key}")]

    meta = {
        "resize": {"width": width, "height": height},
        "normalize": normalize,
        "augmentation": aug,
        "applied": "at training time, by the data loader",
    }
    stats = {
        "kind": "image",
        "resize": f"{width}×{height}",
        "normalize": {"none": "none", "minmax": "min-max 0–1", 
                       "standard": "per-channel μ/σ"}[normalize],
        "augmentation": [AUGMENTATIONS[k] for k in aug],
    }
    if normalize == "standard":
        mean, std, used = _channel_stats(src)
        meta["standardize"] = {"mean": mean, "std": std, "sample": used}
        stats["standardize_sample"] = used

    dst_meta.write_text(dumps_json({"stats": stats, "meta": {"image": meta}}))
    return stats


# ------------------------------------------------------ text preprocessing

def _carve_text_rows(train_rows, fraction, seed):
    """Hold back a deterministic, class-balanced slice of the text train split."""
    if len(train_rows) <= 1:
        return list(train_rows), []
    groups = {}
    for row in train_rows:
        groups.setdefault(row["label"], []).append(row)
    rng = random.Random(seed)
    for label in sorted(groups):
        rng.shuffle(groups[label])
    labels = sorted(groups)
    target = max(1, int(round(len(train_rows) * fraction)))
    # Keep at least one example of every class in train when possible.
    target = min(target, len(train_rows) - len(labels))
    if target <= 0:
        return list(train_rows), []
    picked = []
    while len(picked) < target:
        moved = False
        for label in labels:
            if len(picked) >= target:
                break
            if len(groups[label]) > 1:
                picked.append(groups[label].pop())
                moved = True
        if not moved:
            break
    kept = [row for label in labels for row in groups[label]]
    return kept, picked


def _assign_text_splits(rows):
    """Freeze deterministic, class-stratified train/val/test text lists."""
    rows = list(rows)
    if not rows:
        raise ValueError("The corpus has no text examples.")
    if any(not str(row.get("label") or "").strip() for row in rows):
        raise ValueError("Every text example needs a label — fill the label column "
                         "or upload label<TAB>text lines.")
    classes = sorted({row["label"] for row in rows})
    if len(classes) < 2:
        raise ValueError("Text classification needs at least two distinct labels.")

    explicit = {row.get("split") for row in rows if row.get("split") in SPLIT_ORDER}
    splits = {split: [] for split in SPLIT_ORDER}
    if explicit:
        for row in rows:
            if row.get("split") in SPLIT_ORDER:
                splits[row["split"]].append(row)
        unsplit = [row for row in rows if row.get("split") not in SPLIT_ORDER]
    else:
        unsplit = rows

    rng = random.Random(2026)
    by_label = {}
    for row in unsplit:
        by_label.setdefault(row["label"], []).append(row)
    for label in sorted(by_label):
        group = by_label[label]
        rng.shuffle(group)
        n = len(group)
        if n >= 3:
            n_val = max(1, int(round(n * 0.15)))
            n_test = max(1, int(round(n * 0.15)))
            while n - n_val - n_test < 1:
                if n_val >= n_test and n_val > 1:
                    n_val -= 1
                elif n_test > 1:
                    n_test -= 1
                else:
                    break
        else:
            n_val = n_test = 0
        splits["test"].extend(group[:n_test])
        splits["val"].extend(group[n_test:n_test + n_val])
        splits["train"].extend(group[n_test + n_val:])

    carved_val = carved_test = 0
    if not splits["val"]:
        splits["train"], picked = _carve_text_rows(splits["train"], 0.15, 1301)
        splits["val"] = picked
        carved_val = len(picked)
    if not splits["test"]:
        splits["train"], picked = _carve_text_rows(splits["train"], 0.15, 1302)
        splits["test"] = picked
        carved_test = len(picked)

    totals = {split: len(splits[split]) for split in SPLIT_ORDER}
    if not totals["train"] or not totals["val"] or not totals["test"]:
        raise ValueError("Not enough labelled examples to build train, validation and "
                         "test splits — upload at least four examples across two classes.")
    missing = [label for label in classes
               if not any(row["label"] == label for row in splits["train"])]
    if missing:
        raise ValueError("These classes have no training examples: "
                         + ", ".join(missing[:6]) + ".")
    return classes, splits["train"], splits["val"], splits["test"], {
        "carved_val": carved_val,
        "carved_test": carved_test,
        "used_split_column": bool(explicit),
    }


def prepare_text(src: Path, dst_meta: Path, cfg: dict):
    """Freeze a text dataset into a version: examples, splits, classes and vocab.

    The snapshot keeps the deterministic splits and class order, plus the
    word-level vocabulary built from the training split only. RNN models embed
    from this vocabulary; BERT uses its own WordPiece tokenizer and ignores it.
    """
    max_length = _positive_int(
        cfg.get("max_length") if cfg.get("max_length") not in (None, "") else 128,
        "Max sequence length", 8, 512,
    )
    min_freq = _positive_int(
        cfg.get("min_freq") if cfg.get("min_freq") not in (None, "") else 1,
        "Minimum token frequency", 1, 100,
    )
    vocab_limit = _positive_int(
        cfg.get("vocab_size") if cfg.get("vocab_size") not in (None, "") else 30000,
        "Vocabulary size", 100, MAX_VOCAB,
    )
    lowercase = str(cfg.get("lowercase") or "").lower() in ("1", "true", "on", "yes")

    ext = src.suffix.lower()
    columns, text_col, label_col, split_col = [], None, None, None
    if ext in (".csv", ".tsv"):
        parsed = _read_text_table(src)
        rows, dropped, layout = parsed["rows"], parsed["dropped"], "csv"
        columns = parsed["columns"]
        text_col, label_col = parsed["text_column"], parsed["label_column"]
        split_col = parsed["split_column"]
        if not text_col:
            raise ValueError("No text column could be found — name it text, sentence, "
                             "review, content or similar.")
        if not label_col:
            raise ValueError("No label column could be found — text classification "
                             "needs one label per row.")
    elif ext == ".txt":
        parsed = _read_text_lines(src)
        if not parsed["labelled"]:
            raise ValueError("The .txt corpus has no labels — use label<TAB>text lines "
                             "or upload a labelled CSV.")
        rows, dropped, layout = parsed["rows"], parsed["dropped"], "lines"
        columns, text_col, label_col = list(parsed["columns"]), "text", "label"
    elif ext == ".zip":
        rows, dropped, layout = _read_text_folders(src), 0, "folders"
        if not rows:
            raise ValueError("The archive has no train/<class>/*.txt files.")
    else:
        raise ValueError("Text versions accept CSV, TSV, TXT or a ZIP of "
                         "train/<class>/*.txt.")

    classes, train_rows, val_rows, test_rows, split_stats = _assign_text_splits(rows)
    index_of = {label: index for index, label in enumerate(classes)}

    token_counts = Counter()
    for row in train_rows:
        token_counts.update(tokenize_text(row["text"], lowercase))
    ranked = sorted(
        ((token, count) for token, count in token_counts.items() if count >= min_freq),
        key=lambda item: (-item[1], item[0]),
    )
    vocab = {"<pad>": 0, "<unk>": 1}
    for token, _ in ranked[:max(0, vocab_limit - 2)]:
        vocab[token] = len(vocab)

    token_lengths = [len(tokenize_text(row["text"], lowercase)) for row in rows]
    counts = {"train": len(train_rows), "val": len(val_rows), "test": len(test_rows)}

    version_dir = dst_meta.parent / dst_meta.stem
    _rmtree(version_dir)
    version_dir.mkdir(parents=True, exist_ok=True)
    (version_dir / "vocab.json").write_text(dumps_json(vocab), encoding="utf-8")
    with (version_dir / "examples.jsonl").open("w", encoding="utf-8") as handle:
        for split_name, split_rows in (("train", train_rows), ("val", val_rows),
                                       ("test", test_rows)):
            for row in split_rows:
                handle.write(json.dumps({
                    "split": split_name,
                    "label": index_of[row["label"]],
                    "text": row["text"],
                }, ensure_ascii=False) + "\n")

    stats = {
        "kind": "text",
        "layout": layout,
        "rows": len(rows),
        "lines": len(rows),
        "chars": sum(len(row["text"]) for row in rows),
        "classes": len(classes),
        "class_labels": classes,
        "counts": counts,
        "vocab_size": len(vocab),
        "max_length": max_length,
        "lowercase": lowercase,
        "min_freq": min_freq,
        "vocab_limit": vocab_limit,
        "avg_tokens": round(sum(token_lengths) / max(1, len(token_lengths))),
        "max_tokens": max(token_lengths, default=0),
        "dropped": int(dropped),
        "carved_val": split_stats["carved_val"],
        "carved_test": split_stats["carved_test"],
        "used_split_column": split_stats["used_split_column"],
    }
    meta = {
        "stats": stats,
        "meta": {
            "text": {
                "layout": layout,
                "tokenizer": "regex-word",
                "lowercase": lowercase,
                "max_length": max_length,
                "min_freq": min_freq,
                "vocab_limit": vocab_limit,
                "vocab_size": len(vocab),
                "vocab_path": "vocab.json",
                "examples_path": "examples.jsonl",
                "class_labels": classes,
                "counts": counts,
                "columns": columns,
                "text_column": text_col,
                "label_column": label_col,
                "split_column": split_col,
            }
        },
    }
    dst_meta.write_text(dumps_json(meta), encoding="utf-8")
    return stats
