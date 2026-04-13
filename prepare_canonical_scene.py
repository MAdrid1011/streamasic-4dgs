#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import zipfile
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve()
REPO_ROOT = SCRIPT_PATH.parent
DEFAULT_EXTRACT_ROOT = REPO_ROOT / "data/extracted"
DEFAULT_PREPARED_ROOT = REPO_ROOT / "data/prepared"
DEFAULT_TEMPLATE_SCENE = REPO_ROOT / "data/templates/flame_steak_suite"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert an official Neural_3D_Video scene archive or raw scene directory into "
            "the minimum 3DGStream-compatible layout expected by the StreamASIC trace path."
        )
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Path to an official scene zip or to a raw scene directory with cam*.mp4 and poses_bounds.npy.",
    )
    parser.add_argument(
        "--scene-name",
        type=str,
        default=None,
        help="Prepared scene name override. Defaults to the detected raw scene directory name.",
    )
    parser.add_argument(
        "--extract-root",
        type=Path,
        default=DEFAULT_EXTRACT_ROOT,
        help=f"Where raw archives should be extracted. Default: {DEFAULT_EXTRACT_ROOT}",
    )
    parser.add_argument(
        "--prepared-root",
        type=Path,
        default=DEFAULT_PREPARED_ROOT,
        help=f"Where prepared 3DGStream-compatible scenes should be written. Default: {DEFAULT_PREPARED_ROOT}",
    )
    parser.add_argument(
        "--template-scene-root",
        type=Path,
        default=DEFAULT_TEMPLATE_SCENE,
        help=f"Prepared template scene that supplies cfg/init/camera metadata. Default: {DEFAULT_TEMPLATE_SCENE}",
    )
    parser.add_argument(
        "--camera-metadata-source",
        type=Path,
        default=None,
        help=(
            "Scene-specific source that provides sparse/ and distorted/ camera metadata. "
            "This should come from the same scene being prepared."
        ),
    )
    parser.add_argument(
        "--init-model-root",
        type=Path,
        default=None,
        help=(
            "Scene-specific high-quality init_3dgs directory to symlink as <scene>_init. "
            "This must match the prepared scene unless unsafe template reuse is explicitly allowed."
        ),
    )
    parser.add_argument(
        "--allow-unsafe-template-reuse",
        action="store_true",
        help=(
            "Allow cross-scene reuse of the template scene's camera metadata and/or init model. "
            "This is diagnostic-only and will mark the prepared scene as untrusted."
        ),
    )
    parser.add_argument(
        "--frame-start",
        type=int,
        default=1,
        help="First extracted frame index to keep in the prepared scene. Default: 1",
    )
    parser.add_argument(
        "--frame-count",
        type=int,
        default=299,
        help="Number of frames to materialize after frame-start. Default: 299",
    )
    parser.add_argument(
        "--tile-size",
        type=int,
        default=16,
        help="Tile size used if a one-scene manifest is emitted. Default: 16",
    )
    parser.add_argument(
        "--manifest-output",
        type=Path,
        default=None,
        help="Optional manifest path to emit for immediate workload_trace batch use.",
    )
    parser.add_argument(
        "--keep-extracted-frames",
        action="store_true",
        help="Keep the intermediate flat ffmpeg frame dump instead of deleting it after re-layout.",
    )
    parser.add_argument(
        "--ffmpeg-bin",
        type=Path,
        default=None,
        help="Optional explicit ffmpeg binary path. If omitted, the script falls back to Python decoding when needed.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite any existing extracted or prepared scene directories for this scene.",
    )
    parser.add_argument(
        "--resume-extracted-frames",
        action="store_true",
        help=(
            "Reuse any existing flat extracted camXX_XXXX.png frames under extract-root/_frame_extracts/"
            "scene_name, and only re-extract cameras that are incomplete."
        ),
    )
    return parser.parse_args()


def resolve_ffmpeg_bin(explicit_path: Path | None) -> str | None:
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
    return None


def is_raw_scene_root(path: Path) -> bool:
    return path.is_dir() and (path / "poses_bounds.npy").is_file() and any(path.glob("cam*.mp4"))


def detect_raw_scene_root(path: Path) -> Path:
    path = path.resolve()
    if is_raw_scene_root(path):
        return path
    children = [child for child in path.iterdir() if child.is_dir()]
    if len(children) == 1 and is_raw_scene_root(children[0]):
        return children[0]
    raise FileNotFoundError(
        f"Could not locate a raw scene root under {path}; expected cam*.mp4 plus poses_bounds.npy."
    )


def extract_archive(archive_path: Path, extract_root: Path, force: bool) -> Path:
    target_root = (extract_root / archive_path.stem).resolve()
    if force and target_root.exists():
        shutil.rmtree(target_root)
    if not target_root.exists():
        target_root.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive_path) as handle:
            handle.extractall(target_root)
    return detect_raw_scene_root(target_root)


def resolve_raw_scene(args: argparse.Namespace) -> tuple[Path, Path | None]:
    input_path = args.input.resolve()
    if input_path.is_file():
        if input_path.suffix.lower() != ".zip":
            raise ValueError(f"Unsupported archive format for {input_path}; expected a .zip file.")
        raw_scene_root = extract_archive(input_path, args.extract_root.resolve(), args.force)
        return raw_scene_root, input_path
    if input_path.is_dir():
        return detect_raw_scene_root(input_path), None
    raise FileNotFoundError(f"Input path does not exist: {input_path}")


def sort_camera_key(path: Path) -> tuple[int, str]:
    digits = "".join(ch for ch in path.stem if ch.isdigit())
    return (int(digits) if digits else 0, path.stem)


def list_camera_videos(raw_scene_root: Path) -> list[Path]:
    videos = sorted(raw_scene_root.glob("cam*.mp4"), key=sort_camera_key)
    if not videos:
        raise FileNotFoundError(f"No camera videos found under {raw_scene_root}")
    return videos


def infer_scene_name_from_init(init_root: Path) -> str:
    name = init_root.name
    if name.endswith("_init"):
        return name[: -len("_init")]
    return name


def is_within(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def resolve_camera_metadata_source_root(
    explicit_source: Path | None,
    template_scene_root: Path,
    scene_name: str,
    template_scene_name: str,
    allow_unsafe_template_reuse: bool,
) -> Path:
    source_root = explicit_source.resolve() if explicit_source is not None else template_scene_root.resolve()
    if not source_root.exists():
        raise FileNotFoundError(f"Camera metadata source does not exist: {source_root}")
    using_template_source = is_within(source_root, template_scene_root)
    if scene_name != template_scene_name and using_template_source and not allow_unsafe_template_reuse:
        raise RuntimeError(
            "Refusing cross-scene template camera reuse. "
            f"Scene '{scene_name}' still points at template metadata under {template_scene_root}. "
            "Provide --camera-metadata-source from the same scene, or pass "
            "--allow-unsafe-template-reuse for diagnostic-only preparation."
        )
    return source_root


def resolve_init_model_root(
    explicit_init_root: Path | None,
    template_init_root: Path,
    template_scene_root: Path,
    scene_name: str,
    template_scene_name: str,
    allow_unsafe_template_reuse: bool,
) -> Path:
    init_root = explicit_init_root.resolve() if explicit_init_root is not None else template_init_root.resolve()
    if not init_root.exists():
        raise FileNotFoundError(f"Init model root does not exist: {init_root}")
    using_template_init = is_within(init_root, template_scene_root)
    if scene_name != template_scene_name and using_template_init and not allow_unsafe_template_reuse:
        raise RuntimeError(
            "Refusing cross-scene template init reuse. "
            f"Scene '{scene_name}' still points at template init under {template_scene_root}. "
            "Provide --init-model-root from the same scene, or pass "
            "--allow-unsafe-template-reuse for diagnostic-only preparation."
        )
    return init_root


def classify_camera_metadata_status(
    scene_name: str,
    template_scene_name: str,
    camera_metadata_source_root: Path,
    template_scene_root: Path,
) -> str:
    if scene_name == template_scene_name:
        return "template_matched_scene"
    if is_within(camera_metadata_source_root, template_scene_root):
        return "unsafe_template_camera_metadata_reuse"
    return "scene_specific"


def classify_init_model_status(
    scene_name: str,
    template_scene_name: str,
    init_model_root: Path,
    template_scene_root: Path,
) -> str:
    if scene_name == template_scene_name:
        return "template_matched_scene"
    if is_within(init_model_root, template_scene_root):
        return "unsafe_template_init_model_reuse"
    return "scene_specific"


def classify_identity_status(
    camera_metadata_status: str,
    init_model_status: str,
) -> str:
    if (
        camera_metadata_status == "template_matched_scene"
        and init_model_status == "template_matched_scene"
    ):
        return "template_matched_scene"
    if camera_metadata_status.startswith("unsafe_") or init_model_status.startswith("unsafe_"):
        return "unsafe_cross_scene_template_reuse"
    return "scene_specific"


def find_template_cfg(template_scene_root: Path) -> Path:
    cfg_path = template_scene_root / "cfg_args.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing template cfg_args.json under {template_scene_root}")
    return cfg_path


def find_template_init(template_scene_root: Path) -> Path:
    candidates = sorted(path for path in template_scene_root.glob("*_init") if path.is_dir())
    if not candidates:
        raise FileNotFoundError(f"Could not find a template *_init directory under {template_scene_root}")
    return candidates[0]


def find_camera_sparse_source(metadata_root: Path) -> Path:
    direct = metadata_root / "sparse"
    if direct.is_dir():
        return direct
    frame_dirs = sorted(path for path in metadata_root.iterdir() if path.is_dir() and path.name.startswith("frame"))
    for frame_dir in frame_dirs:
        sparse_dir = frame_dir / "sparse"
        if sparse_dir.is_dir():
            return sparse_dir
    raise FileNotFoundError(f"Could not find sparse/ camera metadata under {metadata_root}")


def find_camera_distorted_source(metadata_root: Path) -> Path:
    direct = metadata_root / "distorted"
    if direct.is_dir():
        return direct
    frame_dirs = sorted(path for path in metadata_root.iterdir() if path.is_dir() and path.name.startswith("frame"))
    for frame_dir in frame_dirs:
        distorted_dir = frame_dir / "distorted"
        if distorted_dir.is_dir():
            return distorted_dir
    raise FileNotFoundError(f"Could not find distorted/ camera metadata under {metadata_root}")


def prepare_output_dir(path: Path, force: bool, resume_extracted_frames: bool) -> None:
    if path.exists():
        if force:
            shutil.rmtree(path)
        elif not resume_extracted_frames:
            raise FileExistsError(f"{path} already exists. Re-run with --force to replace it.")
    path.mkdir(parents=True, exist_ok=True)


def validate_resume_state(prepared_scene_root: Path) -> None:
    existing_frame_dirs = sorted(
        path for path in prepared_scene_root.iterdir() if path.is_dir() and path.name.startswith("frame")
    )
    if existing_frame_dirs:
        raise RuntimeError(
            "Resume currently supports reuse of flat extracted frames only. "
            f"Prepared frame directories already exist under {prepared_scene_root}; "
            "clean them first or re-run with --force."
        )


def list_existing_camera_frames(temp_extract_root: Path, camera_name: str) -> list[Path]:
    return sorted(temp_extract_root.glob(f"{camera_name}_*.png"))


def run_ffmpeg_extract(ffmpeg_bin: str, video_path: Path, output_pattern: Path, frame_limit: int) -> None:
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(video_path),
        "-start_number",
        "0",
        "-frames:v",
        str(frame_limit),
        str(output_pattern),
    ]
    subprocess.run(cmd, check=True)


def run_python_extract(video_path: Path, output_pattern: Path, frame_limit: int) -> None:
    try:
        import imageio.v3 as iio
    except Exception:
        import imageio as iio
    try:
        from PIL import Image
    except Exception as exc:
        raise RuntimeError("Pillow is required for Python video decoding fallback.") from exc

    try:
        frame_iter = iio.imiter(video_path)
    except Exception as exc:
        raise RuntimeError(
            "Could not open the video with Python fallback. Install ffmpeg or imageio-ffmpeg, "
            "or pass --ffmpeg-bin explicitly."
        ) from exc

    wrote = 0
    output_template = str(output_pattern)
    for idx, frame in enumerate(frame_iter):
        if idx >= frame_limit:
            break
        output_path = Path(output_template.replace("%04d", f"{idx:04d}"))
        Image.fromarray(frame).save(output_path)
        wrote += 1
    if wrote < frame_limit:
        raise RuntimeError(
            f"Only decoded {wrote} frames from {video_path}, but {frame_limit} frames were requested."
        )


def materialize_frame_images(
    raw_scene_root: Path,
    camera_videos: list[Path],
    prepared_scene_root: Path,
    temp_extract_root: Path,
    frame_start: int,
    frame_count: int,
    ffmpeg_bin: str | None,
    resume_extracted_frames: bool,
) -> list[Path]:
    frame_limit = frame_start + frame_count
    camera_names = [video.stem for video in camera_videos]
    for video in camera_videos:
        output_pattern = temp_extract_root / f"{video.stem}_%04d.png"
        existing_frames = list_existing_camera_frames(temp_extract_root, video.stem)
        if resume_extracted_frames and len(existing_frames) >= frame_limit:
            continue
        if existing_frames:
            for frame_path in existing_frames:
                frame_path.unlink()
        if ffmpeg_bin is not None:
            run_ffmpeg_extract(ffmpeg_bin, video, output_pattern, frame_limit)
        else:
            run_python_extract(video, output_pattern, frame_limit)

    prepared_frames: list[Path] = []
    for frame_idx in range(frame_start, frame_start + frame_count):
        frame_root = prepared_scene_root / f"frame{frame_idx:06d}"
        image_root = frame_root / "images"
        image_root.mkdir(parents=True, exist_ok=True)
        for camera_name in camera_names:
            source_path = temp_extract_root / f"{camera_name}_{frame_idx:04d}.png"
            if not source_path.is_file():
                raise FileNotFoundError(
                    f"Expected extracted frame {source_path.name} under {temp_extract_root}, but it was missing."
                )
            shutil.move(str(source_path), image_root / f"{camera_name}.png")
        prepared_frames.append(frame_root)
    return prepared_frames


def copy_camera_metadata(
    camera_metadata_source_root: Path, prepared_frames: list[Path], prepared_scene_root: Path
) -> tuple[Path, Path]:
    sparse_source = find_camera_sparse_source(camera_metadata_source_root)
    distorted_source = find_camera_distorted_source(camera_metadata_source_root)

    for frame_root in prepared_frames:
        sparse_target = frame_root / "sparse"
        if sparse_target.exists():
            shutil.rmtree(sparse_target)
        shutil.copytree(sparse_source, sparse_target)

    distorted_target = prepared_scene_root / "distorted"
    if distorted_target.exists():
        shutil.rmtree(distorted_target)
    shutil.copytree(distorted_source, distorted_target)
    return sparse_source, distorted_source


def create_model_symlink(prepared_scene_root: Path, scene_name: str, init_model_root: Path) -> str:
    link_name = f"{scene_name}_init"
    link_path = prepared_scene_root / link_name
    if link_path.exists() or link_path.is_symlink():
        if link_path.is_dir() and not link_path.is_symlink():
            shutil.rmtree(link_path)
        else:
            link_path.unlink()
    relative_target = os.path.relpath(init_model_root, prepared_scene_root)
    link_path.symlink_to(relative_target)
    return link_name


def build_cfg(
    template_cfg_path: Path,
    scene_name: str,
    prepared_scene_root: Path,
    raw_scene_root: Path,
    model_link_name: str,
    frame_start: int,
    frame_count: int,
) -> dict:
    cfg = json.loads(template_cfg_path.read_text())
    cfg["source_path"] = str(prepared_scene_root.resolve())
    cfg["model_path"] = model_link_name
    cfg["output_path"] = f"output/Code-Release/{scene_name}"
    cfg["video_path"] = str(raw_scene_root.resolve())
    cfg["images"] = "images"
    cfg["frame_start"] = frame_start
    cfg["frame_end"] = frame_start + frame_count
    return cfg


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def make_relative_path(target: Path, anchor: Path) -> str:
    return os.path.relpath(target.resolve(), anchor.resolve())


def write_manifest(
    manifest_output: Path,
    scene_name: str,
    prepared_scene_root: Path,
    frame_count: int,
    tile_size: int,
    template_scene_root: Path,
    camera_metadata_source_root: Path,
    init_model_root: Path,
    identity_status: str,
) -> None:
    notes = [
        "Auto-generated by prepare_canonical_scene.py from an official Neural_3D_Video raw scene layout.",
        f"Config template: {template_scene_root.resolve()}",
        f"Camera metadata source: {camera_metadata_source_root.resolve()}",
        f"Init model source: {init_model_root.resolve()}",
        f"Scene identity status: {identity_status}",
    ]
    if identity_status == "unsafe_cross_scene_template_reuse":
        notes.append(
            "WARNING: cross-scene template reuse is enabled. Treat this prepared scene as diagnostic-only, not paper-facing evidence."
        )
    manifest = {
        "surface_id": f"streamasic-{scene_name}-surface",
        "notes": notes,
        "entries": [
            {
                "label": f"{scene_name}-prepared",
                "scene": make_relative_path(prepared_scene_root, manifest_output.parent),
                "frames": frame_count,
                "tile_size": tile_size,
            }
        ],
    }
    write_json(manifest_output, manifest)


def write_preparation_metadata(
    metadata_path: Path,
    archive_path: Path | None,
    raw_scene_root: Path,
    prepared_scene_root: Path,
    scene_name: str,
    template_scene_root: Path,
    template_cfg_path: Path,
    camera_metadata_source_root: Path,
    sparse_source: Path,
    distorted_source: Path,
    template_init_root: Path,
    init_model_root: Path,
    template_scene_name: str,
    identity_status: str,
    camera_metadata_status: str,
    init_model_status: str,
    model_link_name: str,
    camera_videos: list[Path],
    frame_start: int,
    frame_count: int,
    manifest_output: Path | None,
) -> None:
    payload = {
        "prepared_scene_root": str(prepared_scene_root.resolve()),
        "raw_scene_root": str(raw_scene_root.resolve()),
        "archive_path": str(archive_path.resolve()) if archive_path is not None else None,
        "scene_name": scene_name,
        "template_scene_name": template_scene_name,
        "identity_status": identity_status,
        "scene_identity_trusted": identity_status in {"scene_specific", "template_matched_scene"},
        "camera_metadata_status": camera_metadata_status,
        "camera_metadata_trusted": camera_metadata_status in {"scene_specific", "template_matched_scene"},
        "init_model_status": init_model_status,
        "init_model_trusted": init_model_status in {"scene_specific", "template_matched_scene"},
        "template_scene_root": str(template_scene_root.resolve()),
        "camera_metadata_source_root": str(camera_metadata_source_root.resolve()),
        "sparse_source": str(sparse_source.resolve()),
        "distorted_source": str(distorted_source.resolve()),
        "template_cfg_path": str(template_cfg_path.resolve()),
        "template_init_root": str(template_init_root.resolve()),
        "init_model_root": str(init_model_root.resolve()),
        "init_reuse_mode": "scene-local symlink to selected init root",
        "model_link_name": model_link_name,
        "camera_count": len(camera_videos),
        "camera_labels": [video.stem for video in camera_videos],
        "frame_start": frame_start,
        "frame_count": frame_count,
        "frame_end_exclusive": frame_start + frame_count,
        "manifest_output": str(manifest_output.resolve()) if manifest_output is not None else None,
        "layout": {
            "frame_dir_pattern": "frame%06d",
            "image_subdir": "images",
            "image_name_pattern": "camXX.png",
        },
    }
    write_json(metadata_path, payload)


def main() -> None:
    args = parse_args()
    if args.force and args.resume_extracted_frames:
        raise ValueError("--force and --resume-extracted-frames cannot be used together.")
    if args.frame_start < 0:
        raise ValueError("--frame-start must be non-negative.")
    if args.frame_count <= 0:
        raise ValueError("--frame-count must be positive.")

    ffmpeg_bin = resolve_ffmpeg_bin(args.ffmpeg_bin)

    raw_scene_root, archive_path = resolve_raw_scene(args)
    scene_name = args.scene_name or raw_scene_root.name

    template_scene_root = args.template_scene_root.resolve()
    template_cfg_path = find_template_cfg(template_scene_root)
    template_init_root = find_template_init(template_scene_root)
    template_scene_name = infer_scene_name_from_init(template_init_root)
    camera_metadata_source_root = resolve_camera_metadata_source_root(
        explicit_source=args.camera_metadata_source,
        template_scene_root=template_scene_root,
        scene_name=scene_name,
        template_scene_name=template_scene_name,
        allow_unsafe_template_reuse=args.allow_unsafe_template_reuse,
    )
    init_model_root = resolve_init_model_root(
        explicit_init_root=args.init_model_root,
        template_init_root=template_init_root,
        template_scene_root=template_scene_root,
        scene_name=scene_name,
        template_scene_name=template_scene_name,
        allow_unsafe_template_reuse=args.allow_unsafe_template_reuse,
    )
    camera_metadata_status = classify_camera_metadata_status(
        scene_name=scene_name,
        template_scene_name=template_scene_name,
        camera_metadata_source_root=camera_metadata_source_root,
        template_scene_root=template_scene_root,
    )
    init_model_status = classify_init_model_status(
        scene_name=scene_name,
        template_scene_name=template_scene_name,
        init_model_root=init_model_root,
        template_scene_root=template_scene_root,
    )
    identity_status = classify_identity_status(
        camera_metadata_status=camera_metadata_status,
        init_model_status=init_model_status,
    )

    prepared_scene_root = (args.prepared_root.resolve() / scene_name)
    prepare_output_dir(prepared_scene_root, args.force, args.resume_extracted_frames)
    if args.resume_extracted_frames:
        validate_resume_state(prepared_scene_root)

    temp_extract_root = args.extract_root.resolve() / "_frame_extracts" / scene_name
    prepare_output_dir(temp_extract_root, args.force, args.resume_extracted_frames)

    camera_videos = list_camera_videos(raw_scene_root)
    prepared_frames = materialize_frame_images(
        raw_scene_root=raw_scene_root,
        camera_videos=camera_videos,
        prepared_scene_root=prepared_scene_root,
        temp_extract_root=temp_extract_root,
        frame_start=args.frame_start,
        frame_count=args.frame_count,
        ffmpeg_bin=ffmpeg_bin,
        resume_extracted_frames=args.resume_extracted_frames,
    )
    sparse_source, distorted_source = copy_camera_metadata(
        camera_metadata_source_root, prepared_frames, prepared_scene_root
    )

    poses_bounds_src = raw_scene_root / "poses_bounds.npy"
    shutil.copy2(poses_bounds_src, prepared_scene_root / "poses_bounds.npy")

    model_link_name = create_model_symlink(prepared_scene_root, scene_name, init_model_root)
    cfg = build_cfg(
        template_cfg_path=template_cfg_path,
        scene_name=scene_name,
        prepared_scene_root=prepared_scene_root,
        raw_scene_root=raw_scene_root,
        model_link_name=model_link_name,
        frame_start=args.frame_start,
        frame_count=args.frame_count,
    )
    write_json(prepared_scene_root / "cfg_args.json", cfg)

    manifest_output = args.manifest_output.resolve() if args.manifest_output is not None else None
    if manifest_output is not None:
        write_manifest(
            manifest_output=manifest_output,
            scene_name=scene_name,
            prepared_scene_root=prepared_scene_root,
            frame_count=args.frame_count,
            tile_size=args.tile_size,
            template_scene_root=template_scene_root,
            camera_metadata_source_root=camera_metadata_source_root,
            init_model_root=init_model_root,
            identity_status=identity_status,
        )

    write_preparation_metadata(
        metadata_path=prepared_scene_root / "preparation_metadata.json",
        archive_path=archive_path,
        raw_scene_root=raw_scene_root,
        prepared_scene_root=prepared_scene_root,
        scene_name=scene_name,
        template_scene_root=template_scene_root,
        template_cfg_path=template_cfg_path,
        camera_metadata_source_root=camera_metadata_source_root,
        sparse_source=sparse_source,
        distorted_source=distorted_source,
        template_init_root=template_init_root,
        init_model_root=init_model_root,
        template_scene_name=template_scene_name,
        identity_status=identity_status,
        camera_metadata_status=camera_metadata_status,
        init_model_status=init_model_status,
        model_link_name=model_link_name,
        camera_videos=camera_videos,
        frame_start=args.frame_start,
        frame_count=args.frame_count,
        manifest_output=manifest_output,
    )

    if not args.keep_extracted_frames:
        shutil.rmtree(temp_extract_root)

    summary = {
        "scene_name": scene_name,
        "prepared_scene_root": str(prepared_scene_root.resolve()),
        "raw_scene_root": str(raw_scene_root.resolve()),
        "camera_count": len(camera_videos),
        "frame_start": args.frame_start,
        "frame_count": args.frame_count,
        "manifest_output": str(manifest_output) if manifest_output is not None else None,
        "resume_extracted_frames": args.resume_extracted_frames,
        "identity_status": identity_status,
        "camera_metadata_status": camera_metadata_status,
        "init_model_status": init_model_status,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
