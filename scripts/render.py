"""Train an Instant-NGP NeRF and export its novel views for the gallery."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
from PIL import Image
from scipy import ndimage

from prepare import ARTIFACTS, ROOT


def to_web_image(buffer, top_clearance=0):
    alpha = np.clip(buffer[..., 3:4], 0, 1)
    rgb = np.divide(buffer[..., :3], alpha, out=np.zeros_like(buffer[..., :3]), where=alpha > 0.005)
    rgb = np.clip(rgb, 0, 1)
    srgb = np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - 0.055)
    # Suppress very low-opacity specks while preserving soft object edges.
    alpha = np.clip((alpha - 0.08) / 0.92, 0, 1)
    if top_clearance:
        rows = np.arange(alpha.shape[0]) / alpha.shape[0]
        alpha *= np.clip((rows - top_clearance) / 0.017, 0, 1)[:, None, None]
    labels, count = ndimage.label(alpha[..., 0] >= 0.42, np.ones((3, 3)))
    if count:
        areas = np.bincount(labels.ravel(), minlength=count + 1)
        foreground = labels == (int(np.argmax(areas[1:])) + 1)
        keep = ndimage.maximum_filter(foreground, size=23)
        alpha *= keep[..., None]
    rgba = np.concatenate((srgb, alpha), axis=-1)
    return Image.fromarray(np.rint(rgba * 255).astype(np.uint8))


def train(testbed, args, work, snapshot):
    if args.reuse:
        testbed.load_snapshot(str(snapshot))
        return

    progress = snapshot.with_suffix(".training.ingp")
    testbed.load_training_data(str(work / "transforms.json"))
    if progress.exists():
        testbed.load_snapshot(str(progress))
    else:
        testbed.reload_network_from_file(str(args.ngp / "configs" / "nerf" / "base.json"))
    testbed.nerf.training.random_bg_color = True
    testbed.nerf.training.near_distance = 0.02
    testbed.shall_train = True
    started = monotonic()
    reported = testbed.training_step - 500
    next_checkpoint = testbed.training_step + 1_500
    while testbed.training_step < args.steps:
        if not testbed.frame():
            raise RuntimeError("Instant-NGP stopped before completing training")
        step = testbed.training_step
        if step - reported >= 500:
            reported = step
            print(f"{args.artifact}: step {step}/{args.steps}, loss {testbed.loss:.5f}, "
                  f"{monotonic() - started:.1f}s", flush=True)
        if next_checkpoint <= step < args.steps:
            pending = progress.with_suffix(".pending.ingp")
            testbed.save_snapshot(str(pending), True, False)
            pending.replace(progress)
            next_checkpoint = step + 1_500
    if not np.isfinite(testbed.loss):
        raise RuntimeError("Training did not converge to a finite loss")
    testbed.shall_train = False
    testbed.save_snapshot(str(snapshot), False)
    progress.unlink(missing_ok=True)
    print(f"Saved {snapshot.relative_to(ROOT)}", flush=True)


def render_gallery(testbed, path, output, args):
    testbed.shall_train = False
    testbed.background_color = [0, 0, 0, 0]
    testbed.render_ground_truth = False
    testbed.render_with_lens_distortion = False
    testbed.nerf.render_min_transmittance = 0.001
    testbed.fov_axis = 1
    testbed.fov = path["fov"]
    testbed.screen_center = [0.5, 0.5]
    testbed.zoom = 1
    ordered = [path["initial"], *(i for i in range(len(path["angles"])) if i != path["initial"])]
    if args.sample:
        ordered = ordered[:1] + [i for i in range(12, len(path["angles"]), 12) if i != path["initial"]]
    for index in ordered:
        matrix = np.asarray(path["matrices"][index], dtype=np.float32)
        testbed.set_nerf_camera_matrix(matrix)
        rgba = testbed.render(args.width, args.height, args.spp, True)
        top_clearance = 0.09 if args.artifact == "amun" else 0
        image = to_web_image(rgba, top_clearance)
        mask = image.getchannel("A").point(lambda value: 255 if value >= 100 else 0)
        bounds = mask.getbbox()
        if bounds is None:
            raise RuntimeError(f"Frame {index} is empty")
        image.save(output / f"frame-{index:03}.webp", quality=87, method=4)
        if index == path["initial"]:
            thumb = image.crop(bounds)
            thumb.thumbnail((108, 108), Image.Resampling.LANCZOS)
            square = Image.new("RGBA", (128, 128))
            square.alpha_composite(thumb, ((128 - thumb.width) // 2, (128 - thumb.height) // 2))
            square.save(output / "thumbnail.webp", quality=88)
        if index == path["initial"] or index % 12 == 0:
            print(f"{args.artifact}: view {index}, bounding box {bounds}", flush=True)

    if not args.sample:
        manifest = {field: path[field] for field in ("angles", "loop", "initial")}
        target = output / "orbit.json"
        pending = target.with_suffix(".tmp")
        pending.write_text(json.dumps(manifest) + "\n", encoding="utf-8")
        pending.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", choices=ARTIFACTS)
    parser.add_argument("--ngp", type=Path, default=ROOT / ".cache" / "instant-ngp")
    parser.add_argument("--steps", type=int, default=4200)
    parser.add_argument("--width", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument("--spp", type=int, default=4)
    parser.add_argument("--reuse", action="store_true", help="Render using the saved model")
    parser.add_argument("--sample", action="store_true", help="Render a small sample into the work directory")
    args = parser.parse_args()
    default_width, default_height = (960, 600) if args.artifact == "boat" else (736, 640)
    args.width = args.width or default_width
    args.height = args.height or default_height
    import pyngp as ngp

    work = ROOT / "data" / "work" / args.artifact
    models = ROOT / "data" / "models"
    models.mkdir(exist_ok=True)
    snapshot = models / f"{args.artifact}.ingp"
    path = json.loads((work / "camera-path.json").read_text())
    output = work / "sample" if args.sample else ROOT / "dist" / "assets" / args.artifact
    output.mkdir(parents=True, exist_ok=True)
    testbed = ngp.Testbed()
    testbed.root_dir = str(args.ngp.resolve())
    train(testbed, args, work, snapshot)
    render_gallery(testbed, path, output, args)


if __name__ == "__main__":
    main()
