from __future__ import annotations

import argparse
import json
import math
import re
import struct
from pathlib import Path


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def load_optional_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    return load_json(path)


MANIFEST_CONTROL_FIELDS = {
    "label",
    "scene",
    "frames",
    "tile_size",
    "output_name",
}


def extract_manifest_entry_metadata(entry: dict) -> dict:
    return {
        key: value
        for key, value in entry.items()
        if key not in MANIFEST_CONTROL_FIELDS
    }


def count_ply_vertices(path: Path) -> int:
    vertex_count = None
    with path.open("rb") as handle:
        while True:
            line = handle.readline()
            if not line:
                break
            text = line.decode("ascii", errors="ignore").strip()
            if text.startswith("element vertex "):
                vertex_count = int(text.split()[-1])
            if text == "end_header":
                break
    if vertex_count is None:
        raise ValueError(f"Could not find vertex count in {path}")
    return vertex_count


def read_png_size(path: Path) -> tuple[int, int]:
    with path.open("rb") as handle:
        header = handle.read(24)
    if header[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Unsupported PNG header in {path}")
    return struct.unpack(">II", header[16:24])


def read_image_size(path: Path) -> tuple[int, int]:
    if path.suffix.lower() == ".png":
        return read_png_size(path)
    try:
        from PIL import Image

        with Image.open(path) as image:
            return image.size
    except Exception as exc:  # pragma: no cover - fallback only
        raise ValueError(f"Unsupported image format for {path}") from exc


def resolve_model_root(cfg: dict, baseline_root: Path, scene_root: Path) -> Path:
    raw = cfg.get("model_path")
    candidates = []
    if raw:
        rel = Path(raw)
        candidates.extend(
            [
                baseline_root / rel,
                scene_root / rel,
                scene_root / rel.name,
                rel,
            ]
        )
    candidates.extend(scene_root.glob("*_init"))
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError("Could not resolve the baseline model root from cfg_args.json")


def resolve_point_cloud(model_root: Path, load_iteration: int | None) -> Path:
    candidates = []
    if load_iteration is not None:
        candidates.append(model_root / "point_cloud" / f"iteration_{load_iteration}" / "point_cloud.ply")
    candidates.extend(sorted(model_root.glob("point_cloud/iteration_*/point_cloud.ply")))
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Could not locate point_cloud.ply under {model_root}")


def find_frame_image_dir(frame_root: Path, configured_name: str | None) -> Path:
    preferred = []
    if configured_name:
        preferred.append(frame_root / configured_name)
    preferred.append(frame_root / "images")
    preferred.extend(sorted(p for p in frame_root.iterdir() if p.is_dir() and p.name.startswith("images")))
    for candidate in preferred:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Could not find an image directory under {frame_root}")


def list_frame_dirs(scene_root: Path) -> list[Path]:
    return sorted(
        path for path in scene_root.iterdir() if path.is_dir() and path.name.startswith("frame")
    )


def configured_training_frame_count(cfg: dict, observed_frame_count: int) -> int:
    frame_start = int(cfg.get("frame_start", 0))
    frame_end = int(cfg.get("frame_end", 0))
    configured = max(frame_end - frame_start, 0)
    return configured or observed_frame_count or 1


def densify_event_count(iterations_s2: int, interval: int) -> int:
    if iterations_s2 <= 0 or interval <= 0:
        return 0
    return iterations_s2 // interval


def gaussian_state_layout(sh_degree: int) -> dict:
    sh_coeffs = (sh_degree + 1) ** 2
    feature_rest = 3 * max(sh_coeffs - 1, 0)
    full_fields = {
        "xyz": 3,
        "feature_dc": 3,
        "feature_rest": feature_rest,
        "scaling": 3,
        "rotation": 4,
        "opacity": 1,
    }
    delta_fields = {
        "d_xyz": 3,
        "d_rot": 4,
        "d_scaling": 3,
        "d_opacity": 1,
    }
    return {
        "full_state_fields": full_fields,
        "full_state_fields_per_gaussian": sum(full_fields.values()),
        "full_state_bytes_per_gaussian": 4 * sum(full_fields.values()),
        "temporal_delta_fields": delta_fields,
        "temporal_delta_fields_per_gaussian": sum(delta_fields.values()),
        "temporal_delta_bytes_per_gaussian": 4 * sum(delta_fields.values()),
    }


def resolve_manifest_path(manifest_root: Path, raw_path: str) -> Path:
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate.resolve()
    manifest_relative = (manifest_root / candidate).resolve()
    if manifest_relative.exists():
        return manifest_relative
    return (Path.cwd() / candidate).resolve()


def sanitize_output_stem(text: str) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "_", text.strip())
    sanitized = sanitized.strip("._")
    return sanitized or "trace"


def build_trace(
    baseline_root: Path,
    scene_root: Path,
    frames: int,
    tile_size: int,
    trace_label: str | None = None,
) -> dict:
    cfg = load_json(scene_root / "cfg_args.json")
    preparation_metadata = load_optional_json(scene_root / "preparation_metadata.json")
    quality_metrics = load_optional_json(scene_root / "quality_metrics.json")
    model_root = resolve_model_root(cfg, baseline_root, scene_root)
    point_cloud_path = resolve_point_cloud(model_root, cfg.get("first_load_iteration"))
    initial_gaussians = count_ply_vertices(point_cloud_path)
    layout = gaussian_state_layout(int(cfg.get("sh_degree", 3)))

    frame_roots = list_frame_dirs(scene_root)
    selected_frames = frame_roots[:frames] if frames else frame_roots

    stage1_iterations = int(cfg.get("iterations", 0))
    stage2_iterations = int(cfg.get("iterations_s2", 0))
    total_iterations = stage1_iterations + stage2_iterations
    batch_size = int(cfg.get("batch_size", 1))
    render_calls_per_frame = total_iterations * batch_size

    frame_summaries = []
    for frame_root in selected_frames:
        image_dir = find_frame_image_dir(frame_root, cfg.get("images"))
        image_paths = sorted(
            path
            for path in image_dir.iterdir()
            if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg"}
        )
        if not image_paths:
            raise FileNotFoundError(f"No images found in {image_dir}")
        width, height = read_image_size(image_paths[0])
        camera_count = len(image_paths)
        tiles_per_camera = math.ceil(width / tile_size) * math.ceil(height / tile_size)
        frame_summaries.append(
            {
                "frame_id": frame_root.name,
                "image_dir": str(image_dir.relative_to(scene_root)),
                "camera_count": camera_count,
                "image_width": width,
                "image_height": height,
                "pixels_per_camera": width * height,
                "pixels_per_frame": width * height * camera_count,
                "tile_size": tile_size,
                "tiles_per_camera": tiles_per_camera,
                "tiles_per_frame": tiles_per_camera * camera_count,
                "render_calls_per_frame": render_calls_per_frame,
                "upper_bound_state_bytes_per_render": initial_gaussians
                * layout["full_state_bytes_per_gaussian"],
                "upper_bound_delta_bytes_per_update": initial_gaussians
                * layout["temporal_delta_bytes_per_gaussian"],
            }
        )

    if not frame_summaries:
        raise ValueError(f"No frame summaries could be built from {scene_root}")

    template_frame = frame_summaries[0]
    full_state_bytes = initial_gaussians * layout["full_state_bytes_per_gaussian"]
    training_frame_count = configured_training_frame_count(cfg, len(frame_summaries))
    continued_frame_count = max(training_frame_count - 1, 0)
    densification_interval = int(cfg.get("densification_interval", 0))
    densify_events_per_frame = densify_event_count(stage2_iterations, densification_interval)
    first_frame_warmstart_bytes = (
        full_state_bytes if training_frame_count > 0 and int(cfg.get("frame_start", 0)) == 1 else 0
    )
    inter_frame_reload_bytes = full_state_bytes * continued_frame_count
    inter_stage_materialization_bytes = full_state_bytes * training_frame_count if stage2_iterations > 0 else 0
    temporal_delta_update_bytes = (
        template_frame["upper_bound_delta_bytes_per_update"] * total_iterations * training_frame_count
    )
    temporal_render_state_bytes = (
        template_frame["upper_bound_state_bytes_per_render"] * render_calls_per_frame * training_frame_count
    )
    temporal_tile_visits = template_frame["tiles_per_camera"] * render_calls_per_frame * training_frame_count

    aggregates = {
        "observed_frame_count": len(frame_roots),
        "selected_frame_count": len(frame_summaries),
        "mean_camera_count": sum(frame["camera_count"] for frame in frame_summaries) / len(frame_summaries),
        "mean_tiles_per_camera": sum(frame["tiles_per_camera"] for frame in frame_summaries)
        / len(frame_summaries),
        "render_calls_per_frame": render_calls_per_frame,
        "smoke_upper_bound_update_bytes": sum(
            frame["upper_bound_delta_bytes_per_update"] * total_iterations for frame in frame_summaries
        ),
        "smoke_upper_bound_render_state_bytes": sum(
            frame["upper_bound_state_bytes_per_render"] * render_calls_per_frame
            for frame in frame_summaries
        ),
        "smoke_upper_bound_tile_visits": sum(
            frame["tiles_per_camera"] * render_calls_per_frame for frame in frame_summaries
        ),
        "configured_training_frame_count": training_frame_count,
        "continued_frame_count": continued_frame_count,
        "stage1_render_calls_per_frame": stage1_iterations * batch_size,
        "stage2_render_calls_per_frame": stage2_iterations * batch_size,
        "densify_events_per_frame": densify_events_per_frame,
        "densify_events_total": densify_events_per_frame * training_frame_count,
        "first_frame_warmstart_bytes": first_frame_warmstart_bytes,
        "inter_frame_reload_bytes": inter_frame_reload_bytes,
        "inter_stage_materialization_bytes": inter_stage_materialization_bytes,
        "temporal_delta_update_bytes": temporal_delta_update_bytes,
        "temporal_total_update_bytes": temporal_delta_update_bytes
        + first_frame_warmstart_bytes
        + inter_frame_reload_bytes
        + inter_stage_materialization_bytes,
        "temporal_render_state_bytes": temporal_render_state_bytes,
        "temporal_tile_visits": temporal_tile_visits,
    }
    notes = [
        "This trace is an upper-bound workload summary anchored to the imported 3DGStream assets.",
        "When local assets expose only one concrete frame, the temporal schedule is reconstructed from cfg_args.json and train_frames.py rather than fabricated from missing frames.",
        "Local smoke traces validate the command path; they do not replace the full N3DV and Meet Room comparison surface.",
    ]
    if preparation_metadata is not None:
        notes.append(
            "Scene identity status from preparation metadata: "
            f"{preparation_metadata.get('identity_status', 'unknown')}."
        )
    if quality_metrics is None:
        notes.append("No quality_metrics.json sidecar was found for this scene.")

    return {
        "trace_version": 1,
        "baseline_id": "3dgstream",
        "variant_id": "cvpr2024-may-release",
        "trace_label": trace_label or scene_root.name,
        "scene_name": scene_root.name,
        "baseline_root": str(baseline_root),
        "scene_root": str(scene_root),
        "scene_preparation": preparation_metadata,
        "quality_metrics": quality_metrics,
        "cfg_summary": {
            "sh_degree": int(cfg.get("sh_degree", 3)),
            "iterations": stage1_iterations,
            "iterations_s2": stage2_iterations,
            "total_iterations": total_iterations,
            "batch_size": batch_size,
            "densify_from_iter": int(cfg.get("densify_from_iter", 0)),
            "densification_interval": int(cfg.get("densification_interval", 0)),
            "frame_start": int(cfg.get("frame_start", 0)),
            "frame_end": int(cfg.get("frame_end", 0)),
            "load_iteration": int(cfg.get("load_iteration", 0)),
        },
        "temporal_schedule": {
            "mode": (
                "cfg_schedule_reconstructed_from_single_frame_template"
                if training_frame_count > len(frame_summaries)
                else "observed_frames"
            ),
            "representative_frame_id": template_frame["frame_id"],
            "configured_training_frame_count": training_frame_count,
            "continued_frame_count": continued_frame_count,
            "first_frame_load_iteration": int(cfg.get("first_load_iteration", cfg.get("load_iteration", 0))),
            "continued_frame_load_iteration": int(cfg.get("load_iteration", 0)),
            "stage1_iterations_per_frame": stage1_iterations,
            "stage2_iterations_per_frame": stage2_iterations,
            "stage1_render_calls_per_frame": stage1_iterations * batch_size,
            "stage2_render_calls_per_frame": stage2_iterations * batch_size,
            "densify_events_per_frame": densify_events_per_frame,
            "camera_template_from_observed_frame": template_frame["camera_count"],
            "tile_template_from_observed_frame": template_frame["tiles_per_camera"],
        },
        "gaussian_state": {
            "initial_gaussians": initial_gaussians,
            "point_cloud_path": str(point_cloud_path),
            **layout,
        },
        "frames": frame_summaries,
        "aggregates": aggregates,
        "notes": notes,
    }


def load_manifest(path: Path) -> dict:
    manifest = load_json(path)
    entries = manifest.get("entries")
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"Manifest {path} must contain a non-empty 'entries' list.")
    return manifest


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))


def build_manifest_traces(
    manifest_path: Path,
    baseline_root: Path,
    default_tile_size: int,
    output_dir: Path,
) -> dict:
    manifest = load_manifest(manifest_path)
    manifest_root = manifest_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    trace_entries = []

    for index, entry in enumerate(manifest["entries"], start=1):
        scene_value = entry.get("scene")
        if not scene_value:
            raise ValueError(f"Manifest entry {index} is missing 'scene'.")
        scene_root = resolve_manifest_path(manifest_root, scene_value)
        label = entry.get("label") or scene_root.name or f"trace_{index:02d}"
        frames = int(entry.get("frames", 0))
        tile_size = int(entry.get("tile_size", default_tile_size))
        output_name = entry.get("output_name") or f"{sanitize_output_stem(label)}.json"
        manifest_entry = extract_manifest_entry_metadata(entry)
        output_path = output_dir / output_name
        trace = build_trace(
            baseline_root=baseline_root,
            scene_root=scene_root,
            frames=frames,
            tile_size=tile_size,
            trace_label=label,
        )
        if manifest_entry:
            trace["manifest_entry"] = manifest_entry
        write_json(output_path, trace)
        trace_entries.append(
            {
                "label": label,
                "scene_root": str(scene_root),
                "output_path": str(output_path),
                "schedule_mode": trace["temporal_schedule"]["mode"],
                "configured_training_frame_count": trace["aggregates"]["configured_training_frame_count"],
                "selected_frame_count": trace["aggregates"]["selected_frame_count"],
                "manifest_entry": manifest_entry,
            }
        )

    return {
        "manifest_path": str(manifest_path),
        "surface_id": manifest.get("surface_id", manifest_path.stem),
        "notes": manifest.get("notes", []),
        "trace_count": len(trace_entries),
        "traces": trace_entries,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract a streamable 4DGS workload trace.")
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--scene", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--frames", type=int, default=0, help="0 means all observed frames.")
    parser.add_argument("--tile-size", type=int, default=16)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if bool(args.scene) == bool(args.manifest):
        parser.error("Provide exactly one of --scene or --manifest.")
    if args.scene and not args.output:
        parser.error("--output is required when using --scene.")
    if args.manifest and not args.output_dir:
        parser.error("--output-dir is required when using --manifest.")
    return args


def main() -> None:
    args = parse_args()
    baseline_root = args.baseline_root.resolve()
    if args.manifest:
        manifest_path = args.manifest.resolve()
        output_dir = args.output_dir.resolve()
        summary = build_manifest_traces(manifest_path, baseline_root, args.tile_size, output_dir)
        summary_path = args.output.resolve() if args.output else output_dir / "batch_summary.json"
        write_json(summary_path, summary)
        print(f"Wrote batch trace summary to {summary_path}")
        print(json.dumps(summary, indent=2))
        return

    trace = build_trace(
        baseline_root=baseline_root,
        scene_root=args.scene.resolve(),
        frames=args.frames,
        tile_size=args.tile_size,
    )
    output_path = args.output.resolve()
    write_json(output_path, trace)
    print(f"Wrote workload trace to {output_path}")
    print(json.dumps(trace["aggregates"], indent=2))


if __name__ == "__main__":
    main()
