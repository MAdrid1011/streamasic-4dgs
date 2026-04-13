#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import shutil
import sqlite3
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image


SCRIPT_PATH = Path(__file__).resolve()
REPO_ROOT = SCRIPT_PATH.parent
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "data/prepared/metadata"
DEFAULT_COLMAP_HELPER = SCRIPT_PATH.parent / "support" / "colmap_converter.py"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a scene-specific camera-metadata tree from an LLFF-style raw scene "
            "with cam*.mp4 and poses_bounds.npy."
        )
    )
    parser.add_argument("--raw-scene-root", type=Path, required=True)
    parser.add_argument("--scene-name", type=str, default=None)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--frame-index", type=int, default=0)
    parser.add_argument("--ffmpeg-bin", type=Path, default=None)
    parser.add_argument("--colmap-helper", type=Path, default=DEFAULT_COLMAP_HELPER)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def resolve_ffmpeg_bin(explicit_path: Path | None) -> str:
    if explicit_path is not None:
        candidate = explicit_path.resolve()
        if not candidate.is_file():
            raise FileNotFoundError(f"Explicit ffmpeg binary does not exist: {candidate}")
        return str(candidate)
    candidate = shutil.which("ffmpeg")
    if candidate:
        return candidate
    for fallback in (Path("/opt/homebrew/bin/ffmpeg"), Path("/usr/local/bin/ffmpeg")):
        if fallback.is_file():
            return str(fallback)
    raise FileNotFoundError("Could not locate ffmpeg in PATH.")


def camera_sort_key(path: Path) -> tuple[int, str]:
    match = re.search(r"(\d+)$", path.stem)
    return (int(match.group(1)) if match else 0, path.stem)


def list_camera_videos(raw_scene_root: Path) -> list[Path]:
    videos = sorted(raw_scene_root.glob("cam*.mp4"), key=camera_sort_key)
    if not videos:
        raise FileNotFoundError(f"No cam*.mp4 files found under {raw_scene_root}")
    return videos


def load_colmap_helper(path: Path):
    helper_path = path.resolve()
    if not helper_path.is_file():
        raise FileNotFoundError(f"COLMAP helper script does not exist: {helper_path}")
    spec = importlib.util.spec_from_file_location("streamasic_colmap_converter", helper_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module spec from {helper_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def extract_reference_frames(
    ffmpeg_bin: str, camera_videos: list[Path], image_root: Path, frame_index: int
) -> list[Path]:
    image_root.mkdir(parents=True, exist_ok=True)
    image_paths: list[Path] = []
    for video_path in camera_videos:
        output_path = image_root / f"{video_path.stem}.png"
        if frame_index == 0:
            command = [
                ffmpeg_bin,
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(video_path),
                "-frames:v",
                "1",
                str(output_path),
            ]
        else:
            command = [
                ffmpeg_bin,
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(video_path),
                "-vf",
                f"select=eq(n\\,{frame_index})",
                "-vframes",
                "1",
                str(output_path),
            ]
        subprocess.run(command, check=True)
        if not output_path.is_file():
            raise FileNotFoundError(f"Expected extracted frame at {output_path}")
        image_paths.append(output_path)
    return image_paths


def load_llff_poses(raw_scene_root: Path) -> tuple[np.ndarray, float, float, float]:
    poses_arr = np.load(raw_scene_root / "poses_bounds.npy")
    poses = poses_arr[:, :-2].reshape([-1, 3, 5])
    height, width, focal = poses[0, :, -1]
    poses = np.concatenate([poses[..., 1:2], -poses[..., :1], poses[..., 2:4]], axis=-1)
    return poses, float(height), float(width), float(focal)


def build_colmap_records(
    helper,
    poses: np.ndarray,
    image_paths: list[Path],
    pose_height: float,
    pose_width: float,
    pose_focal: float,
) -> tuple[dict[int, object], dict[int, object], dict[int, object], dict[str, float]]:
    if poses.shape[0] != len(image_paths):
        raise ValueError(
            f"poses_bounds camera count {poses.shape[0]} does not match image count {len(image_paths)}"
        )
    actual_width, actual_height = Image.open(image_paths[0]).size
    scale_x = actual_width / pose_width
    scale_y = actual_height / pose_height
    focal_x = pose_focal * scale_x
    focal_y = pose_focal * scale_y

    cameras = {
        1: helper.Camera(
            id=1,
            model="PINHOLE",
            width=actual_width,
            height=actual_height,
            params=np.array([focal_x, focal_y, actual_width / 2.0, actual_height / 2.0], dtype=np.float64),
        )
    }

    images: dict[int, object] = {}
    for idx, (pose, image_path) in enumerate(zip(poses, image_paths), start=1):
        rotation = pose[:3, :3].copy()
        rotation = -rotation
        rotation[:, 0] = -rotation[:, 0]
        translation = pose[:3, 3].copy()
        rotation = np.linalg.inv(rotation)
        translation = -np.matmul(rotation, translation)
        images[idx] = helper.Image(
            id=idx,
            qvec=helper.rotmat2qvec(rotation),
            tvec=np.asarray(translation, dtype=np.float64),
            camera_id=1,
            name=image_path.name,
            xys=np.empty((0, 2), dtype=np.float64),
            point3D_ids=np.empty((0,), dtype=np.int64),
        )

    stats = {
        "camera_count": float(len(image_paths)),
        "pose_height": pose_height,
        "pose_width": pose_width,
        "pose_focal": pose_focal,
        "image_height": float(actual_height),
        "image_width": float(actual_width),
        "focal_x": float(focal_x),
        "focal_y": float(focal_y),
    }
    return cameras, images, {}, stats


def write_placeholder_project_ini(path: Path) -> None:
    content = "\n".join(
        [
            "[General]",
            "database_path=../database.db",
            "image_path=../images",
            "",
        ]
    )
    path.write_text(content, encoding="utf-8")


def write_metadata_tree(
    helper,
    cameras: dict[int, object],
    images: dict[int, object],
    points3d: dict[int, object],
    scene_output_root: Path,
) -> tuple[Path, Path]:
    frame_root = scene_output_root / "frame000000"
    sparse_root = frame_root / "sparse" / "0"
    distorted_sparse_root = frame_root / "distorted" / "sparse" / "0"
    sparse_root.mkdir(parents=True, exist_ok=True)
    distorted_sparse_root.mkdir(parents=True, exist_ok=True)

    helper.write_model(cameras, images, points3d, path=str(sparse_root), ext=".bin")
    helper.write_model(cameras, images, points3d, path=str(sparse_root), ext=".txt")
    helper.write_model(cameras, images, points3d, path=str(distorted_sparse_root), ext=".bin")
    helper.write_model(cameras, images, points3d, path=str(distorted_sparse_root), ext=".txt")

    distorted_root = frame_root / "distorted"
    sqlite3.connect(distorted_root / "database.db").close()
    write_placeholder_project_ini(distorted_sparse_root / "project.ini")
    return sparse_root, distorted_root


def main() -> None:
    args = parse_args()
    raw_scene_root = args.raw_scene_root.resolve()
    if not raw_scene_root.is_dir():
        raise FileNotFoundError(f"Raw scene root does not exist: {raw_scene_root}")
    if not (raw_scene_root / "poses_bounds.npy").is_file():
        raise FileNotFoundError(f"Missing poses_bounds.npy under {raw_scene_root}")

    scene_name = args.scene_name or raw_scene_root.name
    scene_output_root = (args.output_root.resolve() / scene_name)
    if scene_output_root.exists():
        if not args.force:
            raise FileExistsError(f"{scene_output_root} already exists. Re-run with --force to replace it.")
        shutil.rmtree(scene_output_root)

    ffmpeg_bin = resolve_ffmpeg_bin(args.ffmpeg_bin)
    helper = load_colmap_helper(args.colmap_helper)
    camera_videos = list_camera_videos(raw_scene_root)

    frame_root = scene_output_root / "frame000000"
    image_root = frame_root / "images"
    image_paths = extract_reference_frames(
        ffmpeg_bin=ffmpeg_bin,
        camera_videos=camera_videos,
        image_root=image_root,
        frame_index=args.frame_index,
    )
    poses, pose_height, pose_width, pose_focal = load_llff_poses(raw_scene_root)
    cameras, images, points3d, stats = build_colmap_records(
        helper=helper,
        poses=poses,
        image_paths=image_paths,
        pose_height=pose_height,
        pose_width=pose_width,
        pose_focal=pose_focal,
    )
    sparse_root, distorted_root = write_metadata_tree(
        helper=helper,
        cameras=cameras,
        images=images,
        points3d=points3d,
        scene_output_root=scene_output_root,
    )

    summary = {
        "scene_name": scene_name,
        "raw_scene_root": str(raw_scene_root),
        "scene_output_root": str(scene_output_root),
        "frame_index": args.frame_index,
        "camera_labels": [path.stem for path in camera_videos],
        "sparse_root": str(sparse_root),
        "distorted_root": str(distorted_root),
        "points3d_count": len(points3d),
        "stats": stats,
    }
    summary_path = scene_output_root / "metadata_build_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
