"""Download or verify the exact Toto and TimesFM sources and weights used for inference."""

import argparse
import hashlib
import shutil
import tarfile
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_ASSETS = HERE.parent / "assets"
TOTO = "1d3e1c97ccf615016d38fe910602c905ae31fbb7"
TIMESFM = "ea457bd17a31c7df4d392ceef30bcb170ae1272a"
WEIGHTS = {
    "toto": "Datadog/Toto-2.0-22m/resolve/685e4ae3e2be8d8998025e53dd98e7fdcb296a89",
    "timesfm": "google/timesfm-2.5-200m-pytorch/resolve/1d952420fba87f3c6dee4f240de0f1a0fbc790e3",
}
SOURCES = {
    "toto.tar.gz": f"https://codeload.github.com/DataDog/toto/tar.gz/{TOTO}",
    "timesfm.tar.gz": f"https://codeload.github.com/google-research/timesfm/tar.gz/{TIMESFM}",
}


def acquire(path, url, digest, verify):
    if not path.exists() and not verify:
        path.parent.mkdir(parents=True, exist_ok=True)
        print("Downloading", path.name)
        stage = path.with_suffix(path.suffix + ".part")
        with urllib.request.urlopen(url, timeout=120) as response, stage.open("wb") as dst:
            shutil.copyfileobj(response, dst)
    else:
        stage = path
    with stage.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"Hash mismatch for {stage}")
    if path != stage:
        stage.rename(path)
    print("Verified", path.name)


def source_path(assets, model):
    if model == "timesfm":
        return assets / "lib" / f"timesfm-{TIMESFM}" / "src"
    return assets / "lib" / f"toto-{TOTO}" / "toto2"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=DEFAULT_ASSETS)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    urls = dict(SOURCES)
    for model, ref in WEIGHTS.items():
        for name in ("config.json", "model.safetensors"):
            urls[f"models/{model}/{name}"] = f"https://huggingface.co/{ref}/{name}"
    hashes = {
        name: digest
        for digest, name in (
            line.split() for line in (HERE / "assets.sha256").read_text().splitlines()
        )
    }
    if hashes.keys() != urls.keys():
        raise ValueError("Expected one checksum per source archive and model file")
    for file, url in urls.items():
        acquire(args.assets / file, url, hashes[file], args.verify_only)
    for file in SOURCES:
        with tarfile.open(args.assets / file) as archive:
            for member in archive:
                # Use only Python modules in the two pinned source packages.
                if not member.isfile() or not member.name.endswith(".py"):
                    continue
                rel = member.name.split("/", 1)[-1]
                if not rel.startswith(("toto2/toto2/", "src/timesfm/")):
                    continue
                library = args.assets / "lib"
                if args.verify_only:
                    if (library / member.name).read_bytes() != archive.extractfile(
                        member
                    ).read():
                        raise ValueError(f"Source differs: {member.name}")
                else:
                    archive.extract(member, path=library, filter="data")
    print("Verified pinned model inputs and source files")


if __name__ == "__main__":
    main()
