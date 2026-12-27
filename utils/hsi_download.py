"""Optional downloads of the verified Indian Pines and Pavia University MAT files."""
import hashlib
import os
from pathlib import Path
import tempfile
from urllib.request import Request, urlopen


MIRROR = ("https://huggingface.co/datasets/wefab/Hyperspectral_Image_Dataset/"
          "resolve/0e288376b6b310b70039d6224a8db3b4dd8ad757")
CHECKSUMS = {
    "Indian_pines_corrected.mat": "ec2f8808710919d566f70f0d4aa885aae1ddfd42b734aba71c5e12ca65450939",
    "Indian_pines_gt.mat": "65c4687a8ab04f6da4789799bc3bc4f6e88bccac3ed6a2e6ae367e5e6b9e429c",
    "PaviaU.mat": "28447fa87f7a5797845e9a189c0da85e23b1d06a4ba7361e5ff44efbf834d2fb",
    "PaviaU_gt.mat": "23f6a426928f9b32984adffe659e29f554f9fb6c93b5a107528d308d5087a829",
}


def ensure_hsi_files(paths, download=False):
    missing = [Path(path) for path in paths if not Path(path).is_file()]
    if missing and not download:
        raise FileNotFoundError(
            "Missing hyperspectral files: " + ", ".join(map(str, missing))
            + ". Supply the original MAT files or pass --hsi-download to use the verified mirror."
        )
    for target in missing:
        target.parent.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256()
        url = f"{MIRROR}/{target.name}"
        print(f"Downloading {target.name} from the pinned HSI mirror", flush=True)
        with tempfile.TemporaryDirectory(prefix=".hsi-download-", dir=target.parent) as folder:
            partial = Path(folder) / target.name
            request = Request(url, headers={"User-Agent": "ICAMix-HSI/1.0"})
            with urlopen(request, timeout=60) as response, partial.open("wb") as file:
                for block in iter(lambda: response.read(1024 * 1024), b""):
                    digest.update(block)
                    file.write(block)
            if digest.hexdigest() != CHECKSUMS[target.name]:
                raise ValueError(f"SHA-256 verification failed for {target.name}")
            if not target.exists():
                os.replace(partial, target)
