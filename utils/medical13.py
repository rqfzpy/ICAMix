"""Local-first loading for 256px single-operation groups."""
import csv
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from zipfile import ZipFile

from PIL import Image
from torch.utils.data import Dataset

NAMES = {"IDRID": "idrid", "APTOS": "aptos2019", "ISIC": "isic2017"}
GROUPS = tuple(f"g{i:02d}" for i in range(13))
REQUIRED = {"labels.csv", "train", "test"}
PROJECT_DATA = Path(__file__).resolve().parents[1] / "data"
DEFAULT_RELEASES = PROJECT_DATA.parent / "meddata-github-releases.json"
APTOS_ARCHIVE = "aptos2019-blindness-detection.zip"


def uses_medical13(args):
    return args.dataset in NAMES


def data_cache():
    return Path(os.environ.get("ICAMIX_DATA_ROOT") or Path.home() / ".cache" / "icamix").expanduser()


def add_arguments(parser):
    parser.add_argument("--medical-13", action="store_true", help="Compatibility flag; medical datasets always use the 256px groups")
    parser.add_argument("--medical-train-group", choices=GROUPS + ("all",), default="all")
    parser.add_argument("--medical-test-group", choices=GROUPS + ("all",), default="all")
    parser.add_argument("--medical-releases", type=Path, help="JSON mapping dataset keys to ZIP URLs and SHA-256")
    parser.add_argument("--aptos-source", type=Path,
                        help="Generate groups from a local official APTOS ZIP or extracted directory")


def read_index(root, classes):
    if not (root / "labels.csv").is_file() or not all((root / s).is_dir() for s in ("train", "test")):
        raise FileNotFoundError(f"Incomplete medical 13-group dataset: {root}")
    rows = {"train": [], "test": []}
    seen = set()
    files = {split: {p.name for p in (root / split).iterdir() if p.is_file()} for split in rows}
    with (root / "labels.csv").open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"path", "label", "split", "group"}.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing label columns: {root / 'labels.csv'}")
        for row in reader:
            relative = PurePosixPath(row["path"])
            split, group, label = row["split"], row["group"], int(row["label"])
            if (split not in rows or len(relative.parts) != 2 or relative.parts[0] != split
                    or relative.name not in files[split] or group not in GROUPS
                    or not relative.name.startswith(group + "_") or not 0 <= label < classes
                    or relative in seen):
                raise ValueError(f"Invalid medical 13-group row: {row}")
            seen.add(relative)
            rows[split].append((root / relative, label, group))
    for split in rows:
        if {group for _, _, group in rows[split]} != set(GROUPS):
            raise ValueError(f"Missing augmentation groups in {root / split}")
    return rows


def split_training_sources(rows, fraction, seed):
    """Keep every view of an original on the same side of a stratified split."""
    root = rows[0][0].parent.parent
    originals = {}
    with (root / "labels.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["split"] == "train":
                source = row.get("source_id")
                if not source:
                    raise ValueError("Medical validation requires a source_id for every training image")
                originals[root / row["path"]] = source

    labels_by_source = {}
    for path, label, _ in rows:
        source = originals[path]
        if labels_by_source.setdefault(source, label) != label:
            raise ValueError(f"Conflicting labels for medical source: {source}")
    by_class = {}
    for source, label in labels_by_source.items():
        by_class.setdefault(label, []).append(source)

    rng = random.Random(seed)
    validation = set()
    for label in sorted(by_class):
        sources = sorted(by_class[label])
        if len(sources) > 1:
            count = max(1, min(len(sources) - 1, round(len(sources) * fraction)))
            validation.update(rng.sample(sources, count))
    if not validation:
        raise ValueError("Medical validation requires at least two originals in one class")
    train, val = [], []
    for row in rows:
        (val if originals[row[0]] in validation else train).append(row)
    return train, val


def extract_archive(archive, staging):
    """Read the documented root layout into a fresh directory."""
    seen = set()
    with ZipFile(archive) as bundle:
        for member in bundle.infolist():
            name = member.filename
            path = PurePosixPath(name)
            if (chr(92) in name or ":" in name or path.is_absolute() or ".." in path.parts
                    or not path.parts or len(path.parts) > 2):
                raise ValueError(f"Invalid archive path: {name}")
            if member.is_dir():
                if path.parts not in (("train",), ("test",)):
                    raise ValueError(f"Unexpected directory in archive: {name}")
                continue
            allowed = (path.parts in (("README.md",), ("labels.csv",))
                       or (len(path.parts) == 2 and path.parts[0] in ("train", "test")
                           and path.suffix.lower() in (".jpg", ".jpeg", ".png")))
            key = path.as_posix().casefold()
            if not allowed or key in seen:
                raise ValueError(f"Unexpected or duplicate ZIP entry: {name}")
            seen.add(key)
            destination = staging / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(member) as source, destination.open("xb") as target:
                shutil.copyfileobj(source, target)


def commit_prepared(staging, destination, classes):
    read_index(staging, classes)
    try:
        staging.rename(destination)
    except OSError:
        # A concurrent run may already have installed the same dataset.
        if not destination.is_dir():
            raise
    return read_index(destination, classes)


def local_zip(archive, destination, classes):
    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"Preparing {destination.name} from local ZIP: {archive}", flush=True)
    with tempfile.TemporaryDirectory(prefix=".medical13-", dir=destination.parent) as temporary:
        staging = Path(temporary) / "dataset"
        staging.mkdir()
        extract_archive(archive, staging)
        return commit_prepared(staging, destination, classes)


def generate_aptos(args, root, destination, classes):
    source = getattr(args, "aptos_source", None)
    if source is None:
        for base in dict.fromkeys((root, PROJECT_DATA)):
            if (base / APTOS_ARCHIVE).is_file():
                source = base / APTOS_ARCHIVE
                break
            if (base / "train.csv").is_file() and (base / "train_images").is_dir():
                source = base
                break
    if source is None:
        raise FileNotFoundError(
            f"Missing {destination}. Use --aptos-source with the official local ZIP or extracted directory."
        )
    source = Path(source).expanduser()
    if not source.exists():
        raise FileNotFoundError(f"APTOS source does not exist: {source}")
    generator = Path(__file__).with_name("generate_aptos13.py")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".medical13-", dir=destination.parent) as temporary:
        staging = Path(temporary) / "dataset"
        subprocess.run([sys.executable, str(generator), "--input", str(source),
                        "--output", str(staging)], check=True)
        return commit_prepared(staging, destination, classes)


def resolve(args, classes):
    if args.dataset not in NAMES:
        raise ValueError("--medical-13 requires --dataset IDRID, APTOS, or ISIC")
    root = Path(args.data_path).expanduser() if args.data_path else data_cache()
    if all((root / part).exists() for part in REQUIRED):
        return read_index(root, classes)
    destination = root / NAMES[args.dataset]
    if destination.exists():
        return read_index(destination, classes)
    if args.dataset == "APTOS":
        return generate_aptos(args, root, destination, classes)
    archive_name = f"{NAMES[args.dataset]}_256_13groups.zip"
    for folder in dict.fromkeys((root, PROJECT_DATA)):
        archive = folder / archive_name
        if archive.is_file():
            return local_zip(archive, destination, classes)
    config = getattr(args, "medical_releases", None) or DEFAULT_RELEASES
    if not Path(config).is_file():
        raise FileNotFoundError(f"Missing {destination}; provide --medical-releases for download")
    releases = json.loads(Path(config).read_text(encoding="utf-8-sig"))
    release = releases.get(args.dataset)
    if not release:
        raise FileNotFoundError(f"No download entry for {args.dataset} in {config}")
    url, expected = release["url"], release["sha256"].lower()
    if urlsplit(url).scheme != "https" or len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
        raise ValueError("An HTTPS ZIP URL and a SHA-256 checksum are required")
    root.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {args.dataset} to {destination}", flush=True)
    with tempfile.TemporaryDirectory(prefix=".medical13-", dir=root) as temporary:
        folder = Path(temporary)
        archive = folder / "dataset.zip"
        digest = hashlib.sha256()
        request = Request(url, headers={"User-Agent": "ICAMix-dataset/1.0"})
        with urlopen(request, timeout=60) as response, archive.open("wb") as output:
            if urlsplit(response.geturl()).scheme != "https":
                raise ValueError("Dataset download redirected away from HTTPS")
            while block := response.read(1024 * 1024):
                output.write(block)
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {args.dataset} download")
        staging = folder / "dataset"
        staging.mkdir()
        extract_archive(archive, staging)
        return commit_prepared(staging, destination, classes)


class MedicalGroupDataset(Dataset):
    def __init__(self, rows, group, transform):
        self.samples = [(path, label) for path, label, style in rows if group == "all" or group == style]
        self.targets = [label for _, label in self.samples]
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as image:
            rgb = image.convert("RGB")
        return (self.transform(rgb) if self.transform else rgb), label
