#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
from pathlib import Path

import cv2
import numpy as np


SCRIPT_PATH = Path(__file__).resolve()
DEFAULT_COLMAP_HELPER = SCRIPT_PATH.parent / "support" / "colmap_converter.py"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Seed a non-empty COLMAP-style points3D model from multi-view image "
            "matches and known camera poses."
        )
    )
    parser.add_argument(
        "--scene-root",
        type=Path,
        required=True,
        help="Scene metadata root that contains frame000000/...",
    )
    parser.add_argument(
        "--colmap-helper",
        type=Path,
        default=DEFAULT_COLMAP_HELPER,
        help="Path to a helper module that can read/write COLMAP models.",
    )
    parser.add_argument(
        "--frame-name",
        type=str,
        default="frame000000",
        help="Frame directory to enrich.",
    )
    parser.add_argument(
        "--ratio-threshold",
        type=float,
        default=0.75,
        help="Lowe ratio threshold for SIFT matches.",
    )
    parser.add_argument(
        "--max-matches-per-pair",
        type=int,
        default=1000,
        help="Maximum retained matches per image pair after ratio filtering.",
    )
    parser.add_argument(
        "--min-matches-per-pair",
        type=int,
        default=24,
        help="Minimum surviving matches required to triangulate a pair.",
    )
    parser.add_argument(
        "--reproj-error-threshold",
        type=float,
        default=3.0,
        help="Maximum average reprojection error in pixels.",
    )
    parser.add_argument(
        "--max-points",
        type=int,
        default=12000,
        help="Upper bound on written sparse points after deduplication.",
    )
    parser.add_argument(
        "--dedup-round-decimals",
        type=int,
        default=4,
        help="Round world coordinates to this precision before deduplication.",
    )
    return parser.parse_args()


def load_colmap_helper(path: Path):
    helper_path = path.resolve()
    if not helper_path.is_file():
        raise FileNotFoundError(f"COLMAP helper script does not exist: {helper_path}")
    spec = importlib.util.spec_from_file_location("streamasic_colmap_helper", helper_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module spec from {helper_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def resolve_frame_root(scene_root: Path, frame_name: str) -> Path:
    root = scene_root.resolve()
    if root.name == frame_name:
        return root
    return root / frame_name


def camera_matrix(camera) -> np.ndarray:
    if camera.model == "PINHOLE":
        fx, fy, cx, cy = camera.params[:4]
    elif camera.model == "SIMPLE_PINHOLE":
        f, cx, cy = camera.params[:3]
        fx = fy = f
    else:
        raise ValueError(f"Unsupported camera model for sparse-point seeding: {camera.model}")
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)


def projection_matrix(image, k: np.ndarray, helper) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r = helper.qvec2rotmat(image.qvec)
    t = np.asarray(image.tvec, dtype=np.float64).reshape(3, 1)
    p = k @ np.hstack([r, t])
    return p, r, t


def detect_features(image_gray: np.ndarray):
    sift = cv2.SIFT_create(nfeatures=6000)
    keypoints, descriptors = sift.detectAndCompute(image_gray, None)
    if descriptors is None:
        descriptors = np.empty((0, 128), dtype=np.float32)
    return keypoints, descriptors


def load_scene_images(images_root: Path, images: dict[int, object]):
    image_cache: dict[int, dict[str, object]] = {}
    for image_id, image in images.items():
        image_path = images_root / image.name
        if not image_path.is_file():
            raise FileNotFoundError(f"Missing registered image for sparse seeding: {image_path}")
        bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Could not read image via OpenCV: {image_path}")
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        keypoints, descriptors = detect_features(gray)
        image_cache[image_id] = {
            "path": image_path,
            "bgr": bgr,
            "rgb": cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
            "keypoints": keypoints,
            "descriptors": descriptors,
        }
    return image_cache


def project_points(p: np.ndarray, xyz: np.ndarray) -> np.ndarray:
    xyz_h = np.concatenate([xyz, np.ones((xyz.shape[0], 1), dtype=np.float64)], axis=1)
    proj = (p @ xyz_h.T).T
    proj = proj[:, :2] / proj[:, 2:3]
    return proj


def build_sparse_points(cameras, images, helper, image_cache, args: argparse.Namespace):
    if len(cameras) != 1:
        raise ValueError(f"Expected exactly one shared camera, found {len(cameras)}")
    camera = next(iter(cameras.values()))
    k = camera_matrix(camera)
    projection_data = {
        image_id: projection_matrix(image, k, helper)
        for image_id, image in images.items()
    }

    matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    all_xyz: list[np.ndarray] = []
    all_rgb: list[np.ndarray] = []
    all_error: list[float] = []

    sorted_image_ids = sorted(images.keys())
    for image_id_a, image_id_b in itertools.combinations(sorted_image_ids, 2):
        data_a = image_cache[image_id_a]
        data_b = image_cache[image_id_b]
        desc_a = data_a["descriptors"]
        desc_b = data_b["descriptors"]
        if len(desc_a) == 0 or len(desc_b) == 0:
            continue

        knn = matcher.knnMatch(desc_a, desc_b, k=2)
        good_matches = []
        for pair in knn:
            if len(pair) < 2:
                continue
            first, second = pair
            if first.distance < args.ratio_threshold * second.distance:
                good_matches.append(first)
        if len(good_matches) < args.min_matches_per_pair:
            continue

        good_matches.sort(key=lambda match: match.distance)
        good_matches = good_matches[: args.max_matches_per_pair]

        keypoints_a = data_a["keypoints"]
        keypoints_b = data_b["keypoints"]
        pts_a = np.array([keypoints_a[m.queryIdx].pt for m in good_matches], dtype=np.float64)
        pts_b = np.array([keypoints_b[m.trainIdx].pt for m in good_matches], dtype=np.float64)

        p_a, r_a, t_a = projection_data[image_id_a]
        p_b, r_b, t_b = projection_data[image_id_b]

        xyz_h = cv2.triangulatePoints(p_a, p_b, pts_a.T, pts_b.T).T
        valid = np.isfinite(xyz_h).all(axis=1) & (np.abs(xyz_h[:, 3]) > 1e-9)
        if not np.any(valid):
            continue
        xyz = xyz_h[valid, :3] / xyz_h[valid, 3:4]
        pts_a = pts_a[valid]
        pts_b = pts_b[valid]

        cam_xyz_a = (r_a @ xyz.T + t_a).T
        cam_xyz_b = (r_b @ xyz.T + t_b).T
        positive_depth = (cam_xyz_a[:, 2] > 1e-6) & (cam_xyz_b[:, 2] > 1e-6)
        if not np.any(positive_depth):
            continue

        xyz = xyz[positive_depth]
        pts_a = pts_a[positive_depth]
        pts_b = pts_b[positive_depth]

        reproj_a = project_points(p_a, xyz)
        reproj_b = project_points(p_b, xyz)
        reproj_error = 0.5 * (
            np.linalg.norm(reproj_a - pts_a, axis=1) + np.linalg.norm(reproj_b - pts_b, axis=1)
        )
        error_mask = np.isfinite(reproj_error) & (reproj_error <= args.reproj_error_threshold)
        if not np.any(error_mask):
            continue

        xyz = xyz[error_mask]
        pts_a = pts_a[error_mask]
        reproj_error = reproj_error[error_mask]

        rgb_image = data_a["rgb"]
        h, w = rgb_image.shape[:2]
        x_idx = np.clip(np.round(pts_a[:, 0]).astype(int), 0, w - 1)
        y_idx = np.clip(np.round(pts_a[:, 1]).astype(int), 0, h - 1)
        rgb = rgb_image[y_idx, x_idx].astype(np.uint8)

        all_xyz.append(xyz)
        all_rgb.append(rgb)
        all_error.append(reproj_error.astype(np.float64))

    if not all_xyz:
        raise RuntimeError("No valid sparse points could be triangulated from the available views.")

    xyz = np.concatenate(all_xyz, axis=0)
    rgb = np.concatenate(all_rgb, axis=0)
    error = np.concatenate(all_error, axis=0)

    rounded = np.round(xyz, decimals=args.dedup_round_decimals)
    _, unique_idx = np.unique(rounded, axis=0, return_index=True)
    unique_idx = np.sort(unique_idx)
    xyz = xyz[unique_idx]
    rgb = rgb[unique_idx]
    error = error[unique_idx]

    if xyz.shape[0] > args.max_points:
        sample_idx = np.linspace(0, xyz.shape[0] - 1, num=args.max_points, dtype=int)
        xyz = xyz[sample_idx]
        rgb = rgb[sample_idx]
        error = error[sample_idx]

    point3d_dict = {}
    empty_track = np.empty((0,), dtype=np.int32)
    for idx, (point_xyz, point_rgb, point_error) in enumerate(zip(xyz, rgb, error), start=1):
        point3d_dict[idx] = helper.Point3D(
            id=idx,
            xyz=np.asarray(point_xyz, dtype=np.float64),
            rgb=np.asarray(point_rgb, dtype=np.uint8),
            error=float(point_error),
            image_ids=empty_track,
            point2D_idxs=empty_track,
        )
    return point3d_dict


def update_summary(summary_path: Path, point_count: int) -> None:
    if not summary_path.is_file():
        return
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    payload["points3d_count"] = int(point_count)
    summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    helper = load_colmap_helper(args.colmap_helper)

    frame_root = resolve_frame_root(args.scene_root, args.frame_name)
    sparse_root = frame_root / "sparse" / "0"
    distorted_sparse_root = frame_root / "distorted" / "sparse" / "0"
    images_root = frame_root / "images"

    if not sparse_root.is_dir():
        raise FileNotFoundError(f"Missing sparse root: {sparse_root}")
    if not images_root.is_dir():
        raise FileNotFoundError(f"Missing images root: {images_root}")

    cameras, images, existing_points = helper.read_model(str(sparse_root), ext=".bin")
    point3d_dict = build_sparse_points(cameras, images, helper, load_scene_images(images_root, images), args)

    helper.write_model(cameras, images, point3d_dict, path=str(sparse_root), ext=".bin")
    helper.write_model(cameras, images, point3d_dict, path=str(sparse_root), ext=".txt")
    helper.write_model(cameras, images, point3d_dict, path=str(distorted_sparse_root), ext=".bin")
    helper.write_model(cameras, images, point3d_dict, path=str(distorted_sparse_root), ext=".txt")

    summary_path = frame_root.parent / "metadata_build_summary.json"
    update_summary(summary_path, len(point3d_dict))

    report = {
        "scene_root": str(frame_root.parent),
        "frame_root": str(frame_root),
        "sparse_root": str(sparse_root),
        "existing_points3d_count": int(len(existing_points)),
        "seeded_points3d_count": int(len(point3d_dict)),
        "images_count": int(len(images)),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
