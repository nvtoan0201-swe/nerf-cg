"""Prepare resized museum photographs and estimate camera poses with COLMAP."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
import pycolmap as colmap


ARTIFACTS = {
    "alexander": ("alexanderTheGreat", 57, 1480),
    "vespasian": ("vespasian", 74, 1480),
    "amaravati": ("amaravatiGuardianLion", 150, 1180),
}
ROOT = Path(__file__).resolve().parents[1]


def prepare_images(artifact, output):
    repository, limit, max_side = ARTIFACTS[artifact]
    source = ROOT / "data" / "raw" / f"{repository}-master" / "images"
    photos = sorted(path for path in source.iterdir() if path.suffix.lower() in {".jpg", ".jpeg"})
    if len(photos) < limit:
        raise ValueError(f"Only {len(photos)} source images found for {artifact}, expected at least {limit}")
    chosen = np.linspace(0, len(photos) - 1, min(limit, len(photos)), dtype=int)
    image_dir = output / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    def resize(index):
        original = photos[index]
        target = image_dir / original.name
        if not target.exists():
            with Image.open(original) as photo:
                # Keep the sensor orientation consistent for a shared camera model.
                image = photo.convert("RGB")
                image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
                image.save(target, quality=94)
        return target.name

    with ThreadPoolExecutor(max_workers=5) as executor:
        return list(executor.map(resize, chosen))


def reconstruct(output, image_names, threads):
    database = output / "colmap.db"
    model = output / "sparse"
    model.mkdir(exist_ok=True)
    extraction = colmap.FeatureExtractionOptions()
    extraction.use_gpu = False
    extraction.num_threads = threads
    extraction.max_image_size = 1480
    extraction.sift.max_num_features = 5000
    matching = colmap.FeatureMatchingOptions()
    matching.num_threads = threads
    matching.use_gpu = False
    options = colmap.IncrementalPipelineOptions()
    options.num_threads = threads
    options.multiple_models = False
    options.random_seed = 42

    colmap.extract_features(
        database, output / "images", image_names=image_names,
        camera_mode=colmap.CameraMode.SINGLE, camera_model="SIMPLE_RADIAL",
        extraction_options=extraction, device=colmap.Device.cpu,
    )
    colmap.match_exhaustive(database, matching_options=matching, device=colmap.Device.cpu)
    reconstructions = colmap.incremental_mapping(database, output / "images", model, options)
    if not reconstructions:
        raise RuntimeError("COLMAP could not reconstruct the cameras")
    reconstruction = max(reconstructions.values(), key=lambda result: result.num_reg_images())
    if reconstruction.num_reg_images() < len(image_names) * 0.65:
        raise RuntimeError(f"Only {reconstruction.num_reg_images()} of {len(image_names)} cameras registered")
    reconstruction.write(output)
    print(reconstruction.summary(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", choices=ARTIFACTS)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    output = ROOT / "data" / "work" / args.artifact
    output.mkdir(parents=True, exist_ok=True)
    if (output / "images.bin").is_file():
        print(f"Reusing the camera reconstruction for {args.artifact}")
        return
    names = prepare_images(args.artifact, output)
    reconstruct(output, names, args.threads)


if __name__ == "__main__":
    main()
