"""Download the original photo and foreground-mask sets from British Museum."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
import shutil
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from prepare import ARTIFACTS, ROOT


SOURCES = {
    "alexander": ("76cf74fef0cd62a8e92a34df7926d3faa47d790f", 57),
    "vespasian": ("57e81509a39f4470c949de44220fef1398012c4e", 74),
    "amaravati": ("a0b1bd09c5be3c34367d032f4213ad3388ac335d", 297),
    "ramesses": ("46787ded57704a64c830b6b3ff9c156bbd6ec143", 105),
    "amun": ("e723dd9839b7b7f7da1f9ba9483ef54115314623", 199),
    "virgin": ("65e4426c03c6708aa6ee0366d3eabb45abce8038", 384),
    "boat": ("4c50a59136f5f3415d24bc48c00946cae6b78ba7", 191),
}

UNMASKED_PHOTOS = {
    "ramesses": {"DSC_0660", "DSC_0661", "DSC_0666", "DSC_0667"},
    "amun": {"IMG_20161130_094152", "IMG_20161130_094153", "IMG_20161130_094153_01"},
}


def photos_in(source):
    return sorted(path for path in (source / "images").rglob("*")
                  if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg"})


def fetch(artifact):
    repository = ARTIFACTS[artifact][0]
    commit, count = SOURCES[artifact]
    raw = ROOT / "data" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    output = raw / f"{repository}-master"
    output.mkdir(exist_ok=True)
    photos = photos_in(output)
    if len(photos) == count and (output / "LICENSE.md").is_file():
        if artifact == "boat":
            print(f"{artifact}: {count} original photos ready", flush=True)
            return
        masks = output / "masks"
        masks.mkdir(exist_ok=True)
        unmasked = UNMASKED_PHOTOS.get(artifact, set())
        expected = [f"{image.stem}_mask.png" for image in photos if image.stem not in unmasked]
        needed = [name for name in expected if not (masks / name).is_file()]

        def download_mask(name):
            url = f"https://raw.githubusercontent.com/BritishMuseumDH/{repository}/{commit}/masks/{name}"
            with urlopen(url, timeout=30) as response:
                payload = response.read()
            if not payload.startswith(b"\x89PNG\r\n\x1a\n"):
                raise ValueError(f"Invalid PNG: {url}")
            pending = masks / f"{name}.part"
            pending.write_bytes(payload)
            pending.replace(masks / name)

        with ThreadPoolExecutor(max_workers=12) as pool:
            list(pool.map(download_mask, needed))
        print(f"{artifact}: {count} photos and {len(expected)} masks ready", flush=True)
        return

    url = f"https://codeload.github.com/BritishMuseumDH/{repository}/tar.gz/{commit}"
    with TemporaryDirectory(dir=raw) as temporary:
        scratch = Path(temporary)
        with urlopen(url, timeout=60) as response, tarfile.open(fileobj=response, mode="r|gz") as archive:
            for member in archive:
                path = PurePosixPath(member.name)
                parts = path.parts[1:]
                if not member.isfile() or not parts or ".." in parts:
                    continue
                if not (parts in [("README.md",), ("readme.md",), ("LICENSE.md",)] or
                        len(parts) >= 2 and parts[0] in {"images", "masks"}):
                    continue
                target = scratch.joinpath(*parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as incoming, target.open("wb") as handle:
                    shutil.copyfileobj(incoming, handle)
        if len(photos_in(scratch)) != count or not (scratch / "LICENSE.md").is_file():
            raise ValueError(f"Incomplete archive for {artifact}")
        shutil.copytree(scratch, output, dirs_exist_ok=True)
    fetch(artifact)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", nargs="*", choices=ARTIFACTS)
    args = parser.parse_args()
    for artifact in args.artifacts or ARTIFACTS:
        fetch(artifact)


if __name__ == "__main__":
    main()
