"""Export masked NeRF inputs and a view path derived from the registered cameras."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pycolmap

from prepare import ARTIFACTS, ROOT


# Reference shots show the front. Coordinates describe the upward direction
# of the subject in the original image (right and down are positive).
FRONT_VIEWS = {
    "alexander": ("DSC05083.JPG", (-1, 0)),
    "vespasian": ("IMG_1857.JPG", (-1, 0)),
    "amaravati": ("DSC08616.JPG", (1, 0)),
    "ramesses": ("DSC_0623.JPG", (-1, 0)),
    "amun": ("IMG_20161130_093508.jpg", (0, -1)),
    "virgin": ("IMG_20161202_144402.jpg", (0, -1)),
    "boat": ("DSC_0795.JPG", (0, -1)),
}
FRAMING = {
    "amun": (0.38, 1.37, 736 / 640),
    "virgin": (0.44, 1.27, 736 / 640),
    "boat": (0.38, 1.42, 960 / 600),
}


def unit(vector):
    return vector / np.linalg.norm(vector)


def focus_point(centers, directions):
    # Reweight straight lines that miss the common focus, such as camera
    # viewpoints framed tightly on only part of a sculpture.
    projectors = np.eye(3) - directions[:, :, None] * directions[:, None, :]
    weights = np.ones(len(centers))
    for _ in range(6):
        system = projectors * weights[:, None, None]
        focus = np.linalg.solve(system.sum(axis=0), np.einsum("nij,nj->i", system, centers))
        errors = np.linalg.norm(np.einsum("nij,nj->ni", projectors, focus - centers), axis=1)
        cutoff = max(1e-5, 1.5 * np.median(errors))
        weights = np.minimum(1.0, cutoff / np.maximum(errors, 1e-5))
    return focus


def estimate_up(horizontal_axes, reference_up):
    weights = np.ones(len(horizontal_axes))
    for _ in range(6):
        covariance = (horizontal_axes * weights[:, None]).T @ horizontal_axes
        vertical = np.linalg.eigh(covariance)[1][:, 0]
        errors = np.abs(horizontal_axes @ vertical)
        weights = np.minimum(1, 0.11 / np.maximum(errors, 1e-5))
    return vertical if np.dot(vertical, reference_up) > 0 else -vertical


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def export_scene(artifact, path):
    work = ROOT / "data" / "work" / artifact
    repository = ARTIFACTS[artifact][0]
    source_masks = ROOT / "data" / "raw" / f"{repository}-master" / "masks"
    if artifact == "boat":
        source_masks = ROOT / "data" / "masks" / "boat"
    train_dir = work / "train"
    train_dir.mkdir(exist_ok=True)
    model = pycolmap.Reconstruction(work)
    images = sorted(model.images.values(), key=lambda image: image.name)

    def export_photo(image):
        stem = Path(image.name).stem
        with Image.open(work / "images" / image.name) as photo:
            rgba = photo.convert("RGBA")
        with Image.open(source_masks / f"{stem}_mask.png") as original_mask:
            mask = original_mask.convert("L").resize(rgba.size, Image.Resampling.LANCZOS)
        bounds = mask.point(lambda x: 255 if x >= 128 else 0).getbbox()
        if bounds is None:
            raise ValueError(f"The foreground mask is empty for {image.name}")
        rgba.putalpha(mask)
        name = f"{stem}.png"
        rgba.save(train_dir / name, compress_level=3)
        return (name, bounds)

    with ThreadPoolExecutor(max_workers=6) as pool:
        prepared = list(pool.map(export_photo, images))

    rotations = np.array([image.cam_from_world().rotation.matrix().T for image in images])
    centers = np.array([image.projection_center() for image in images])
    directions = []
    for image, rotation, (_, bounds) in zip(images, rotations, prepared, strict=True):
        x1, y1, x2, y2 = bounds
        xy = image.camera.cam_from_img([(x1 + x2) / 2, (y1 + y2) / 2])
        directions.append(unit(rotation @ np.r_[xy, 1]))
    directions = np.array(directions)
    complete = []
    if artifact in {"amaravati", "ramesses"} or artifact in FRAMING:
        # Aim at the full silhouettes because the close-ups often frame
        # only the head, the pedestal or a surface detail.
        for index, (image, (_, bounds)) in enumerate(zip(images, prepared, strict=True)):
            x1, y1, x2, y2 = bounds
            if min(x1, y1, image.camera.width - x2, image.camera.height - y2) >= 8:
                complete.append(index)
        if len(complete) < 2:
            raise ValueError(f"{artifact} needs at least two complete silhouettes")
        center = focus_point(centers[complete], directions[complete])
    else:
        center = focus_point(centers, directions)

    preferred, image_up = FRONT_VIEWS[artifact]
    front_name = next((i for i, image in enumerate(images) if Path(image.name).name == preferred), None)
    if front_name is None:
        reference_number = int("".join(filter(str.isdigit, preferred)))
        front_name = min(range(len(images)), key=lambda i: abs(
            int("".join(filter(str.isdigit, Path(images[i].name).name))) - reference_number
        ))
    rotation = rotations[front_name]
    up = unit(rotation @ np.r_[image_up, 0])
    front_ray = centers[front_name] - center
    front = unit(front_ray - np.dot(front_ray, up) * up)
    side = unit(np.cross(up, front))
    basis = np.stack((side, up, front))
    distances = np.linalg.norm(centers - center, axis=1)
    extent = np.median(distances)
    normalized_centers = (centers - center) @ basis.T / extent
    normalized_rotations = basis @ rotations

    frames = []
    for image, rotation, location, (name, _) in zip(images, normalized_rotations, normalized_centers, prepared, strict=True):
        camera = image.camera
        transform = np.eye(4)
        transform[:3, :3] = rotation @ np.diag([1, -1, -1])
        transform[:3, 3] = location
        frames.append({
            "file_path": f"train/{name}", "transform_matrix": transform.tolist(),
            "w": camera.width, "h": camera.height,
            "fl_x": float(camera.focal_length_x), "fl_y": float(camera.focal_length_y),
            "cx": float(camera.principal_point_x), "cy": float(camera.principal_point_y),
            "k1": float(camera.params[3]), "k2": 0.0, "p1": 0.0, "p2": 0.0,
        })
    scale = {"amaravati": 0.43, "ramesses": 0.50}.get(artifact, 0.66)
    if artifact in FRAMING:
        scale = FRAMING[artifact][0]
    write_json(work / "transforms.json", {"aabb_scale": 1, "scale": scale, "frames": frames})

    orbit_basis = np.eye(3)
    if artifact in {"amaravati", "ramesses"}:
        # The main orbit photographs retain a common horizontal axis. The
        # later detail shots roll the camera, so exclude them from this fit.
        orbit_limit = "DSC08680.JPG" if artifact == "amaravati" else "DSC_0626.JPG"
        main_orbit = [i for i, image in enumerate(images) if Path(image.name).name < orbit_limit]
        ring_up = estimate_up(normalized_rotations[main_orbit, :, 1], np.array([0, 1, 0]))
        reference = normalized_centers[front_name]
        ring_front = unit(reference - np.dot(reference, ring_up) * ring_up)
        ring_right = np.cross(ring_up, ring_front)
        offset = np.radians(-88 if artifact == "amaravati" else 0)
        ring_front = np.cos(offset) * ring_front + np.sin(offset) * ring_right
        orbit_basis = np.column_stack((np.cross(ring_up, ring_front), ring_up, ring_front))
    elif artifact in FRAMING:
        ring_up = estimate_up(normalized_rotations[complete, :, 0], np.array([0, 1, 0]))
        reference = normalized_centers[front_name]
        ring_front = unit(reference - np.dot(reference, ring_up) * ring_up)
        orbit_basis = np.column_stack((np.cross(ring_up, ring_front), ring_up, ring_front))
    ring_centers = normalized_centers @ orbit_basis
    yaw = np.arctan2(ring_centers[:, 0], ring_centers[:, 2])
    elevation = np.arctan2(ring_centers[:, 1], np.linalg.norm(ring_centers[:, [0, 2]], axis=1))
    horizontal = np.abs(elevation) < np.radians(57)
    ordered = np.sort(np.mod(yaw[horizontal], 2 * np.pi))
    gaps = np.diff(np.r_[ordered, ordered[0] + 2 * np.pi])
    gap = int(np.argmax(gaps))
    loop = gaps[gap] < np.radians(62)
    if loop:
        angles = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    else:
        start = ordered[(gap + 1) % len(ordered)]
        span = 2 * np.pi - gaps[gap]
        if start > np.pi:
            start -= 2 * np.pi
        if start <= 0 < start + span - 2 * np.pi:
            start -= 2 * np.pi
        angles = np.linspace(start, start + span, max(2, int(np.degrees(span) / 5) + 1))

    # The models are photographed with the long axis of the subject across
    # the sensor, so projected subject height may come from the image width.
    sizes = []
    for image, distance, (name, (x1, y1, x2, y2)) in zip(images, distances, prepared, strict=True):
        size = (x2 - x1) if image_up[0] else (y2 - y1)
        sizes.append(size * distance / (extent * image.camera.focal_length_x))
    radius = 1
    if artifact == "amaravati":
        # Back the virtual camera away from the largely close-range capture.
        radius = 1.78
        fov = 71
    elif artifact == "ramesses":
        radius = 1.28
        fov = np.degrees(2 * np.arctan(np.percentile(np.array(sizes)[complete], 79) * 0.72 / radius))
    elif artifact in FRAMING:
        _, radius, aspect = FRAMING[artifact]
        sizes = []
        for index in complete:
            _, (x1, y1, x2, y2) = prepared[index]
            camera = images[index].camera
            width = (x2 - x1) / camera.focal_length_x / aspect
            height = (y2 - y1) / camera.focal_length_y
            sizes.append(max(width, height) * distances[index] / extent)
        padding = 0.84 if artifact == "boat" else 0.73
        fov = np.degrees(2 * np.arctan(np.percentile(sizes, 86) * padding / radius))
    else:
        fov = np.degrees(2 * np.arctan(np.percentile(sizes, 79) * 0.68))

    cameras = []
    for angle in angles:
        distance_to_angle = np.abs(np.angle(np.exp(1j * (yaw - angle))))
        nearby = (distance_to_angle < np.radians(28)) & horizontal
        typical = np.median(elevation[nearby]) if nearby.any() else 0
        pitch = 0.45 * float(np.clip(typical, -0.52, 0.52))
        distance = radius
        if artifact == "boat":
            pitch = float(np.clip(0.85 * typical, 0.19, 0.49))
            # Ease the camera back as the long oars project towards it.
            stern_angle = np.angle(np.exp(1j * (angle - np.radians(224))))
            distance *= 1 + 0.36 * np.exp(-0.5 * (stern_angle / np.radians(26)) ** 2)
        location = distance * np.array([np.cos(pitch) * np.sin(angle), np.sin(pitch), np.cos(pitch) * np.cos(angle)])
        back = unit(location)
        right = unit(np.cross([0, 1, 0], back))
        view_up = np.cross(back, right)
        cameras.append((orbit_basis @ np.column_stack((right, view_up, back, location))).tolist())

    initial = int(np.argmin(np.abs(np.angle(np.exp(1j * angles)))))
    formatted = [round(float(value)) % 360 for value in np.degrees(angles - angles[initial])]
    output = {"angles": formatted, "loop": bool(loop), "initial": initial,
              "fov": float(np.clip(fov, 24, 82)), "matrices": cameras}
    write_json(path, output)
    print(f"{artifact}: {len(images)} cameras, {len(cameras)} output views, "
          f"largest camera gap {np.degrees(gaps[gap]):.1f}°, vertical FOV {fov:.1f}°, "
          f"front {images[front_name].name}, default view {initial}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", choices=ARTIFACTS)
    args = parser.parse_args()
    work = ROOT / "data" / "work" / args.artifact
    export_scene(args.artifact, work / "camera-path.json")


if __name__ == "__main__":
    main()
