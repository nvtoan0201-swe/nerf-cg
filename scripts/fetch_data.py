"""Download the three original photo and foreground-mask sets from British Museum."""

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
}


def fetch(artifact):
    repository = ARTIFACTS[artifact][0]
    commit, count = SOURCES[artifact]
    raw = ROOT / "data" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    output = raw / f"{repository}-master"
    output.mkdir(exist_ok=True)
    photos = sorted((output / "images").glob("*.JPG"))
    if len(photos) == count and (output / "LICENSE.md").is_file():
        needed = [f"{image.stem}_mask.png" for image in photos
                  if not (output / "masks" / f"{image.stem}_mask.png").is_file()]
        masks = output / "masks"
        masks.mkdir(exist_ok=True)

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
        print(f"{artifact}: {count} photos and masks ready", flush=True)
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
                if not (parts in [("README.md",), ("LICENSE.md",)] or
                        len(parts) == 2 and parts[0] in {"images", "masks"}):
                    continue
                target = scratch.joinpath(*parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as incoming, target.open("wb") as handle:
                    shutil.copyfileobj(incoming, handle)
        if len(list((scratch / "images").glob("*.JPG"))) != count or not (scratch / "LICENSE.md").is_file():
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
