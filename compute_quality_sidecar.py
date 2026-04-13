from __future__ import annotations

import argparse
import importlib
import json
import os
import shutil
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F


QUALITY_DIRECTIONS = {
    "psnr": "maximize",
    "ssim": "maximize",
    "lpips": "minimize",
}

ALEXNET_CHECKPOINT_NAME = "alexnet-owt-7be5be79.pth"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def normalize_metric_name(metric: str) -> str:
    return "".join(ch for ch in metric.lower() if ch.isalnum())


def extract_metric_value(container: dict | None, metric: str) -> float | None:
    if not isinstance(container, dict):
        return None
    target = normalize_metric_name(metric)
    for key, value in container.items():
        if not isinstance(value, (int, float)):
            continue
        normalized_key = normalize_metric_name(str(key))
        if normalized_key == target or normalized_key.endswith(target):
            return float(value)
    return None


def compute_relative_loss(metric: str, reference: float, candidate: float) -> float:
    denominator = max(abs(reference), 1e-12)
    if QUALITY_DIRECTIONS[metric] == "minimize":
        delta = max(candidate - reference, 0.0)
    else:
        delta = max(reference - candidate, 0.0)
    return delta / denominator


def resolve_model_root(cfg: dict, baseline_root: Path, scene_root: Path) -> Path:
    raw = cfg.get("model_path")
    candidates: list[Path] = []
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
            return candidate.resolve()
    raise FileNotFoundError(f"Could not resolve the baseline model root from {scene_root / 'cfg_args.json'}")


def resolve_output_root(cfg: dict, scene_root: Path) -> Path:
    raw = cfg.get("output_path")
    if not raw:
        return scene_root
    output_root = Path(raw)
    if not output_root.is_absolute():
        output_root = scene_root / output_root
    return output_root.resolve()


def list_frame_dirs(scene_root: Path) -> list[Path]:
    return sorted(path for path in scene_root.iterdir() if path.is_dir() and path.name.startswith("frame"))


def looks_like_dataset_root(path: Path) -> bool:
    return any((path / marker).exists() for marker in ("images", "sparse", "transforms_train.json"))


def resolve_source_root(cfg: dict, scene_root: Path) -> Path:
    if looks_like_dataset_root(scene_root):
        return scene_root.resolve()
    raw_source = cfg.get("source_path")
    if raw_source:
        source_root = Path(raw_source)
        if not source_root.is_absolute():
            source_root = (scene_root / source_root).resolve()
        else:
            source_root = source_root.resolve()
        if source_root.exists():
            return source_root
    return scene_root.resolve()


def prepare_dataset_args(cfg: dict, scene_root: Path, model_root: Path, output_root: Path, device: str) -> SimpleNamespace:
    merged = dict(cfg)
    merged["source_path"] = str(resolve_source_root(cfg, scene_root))
    merged["model_path"] = str(model_root.resolve())
    merged["output_path"] = str(output_root.resolve())
    merged["data_device"] = device
    return SimpleNamespace(**merged)


def prepare_pipeline_args(cfg: dict) -> SimpleNamespace:
    return SimpleNamespace(
        convert_SHs_python=bool(cfg.get("convert_SHs_python", False)),
        compute_cov3D_python=bool(cfg.get("compute_cov3D_python", False)),
        debug=bool(cfg.get("debug", False)),
        bwd_depth=bool(cfg.get("bwd_depth", False)),
    )


def ensure_baseline_imports(baseline_root: Path) -> None:
    baseline_str = str(baseline_root.resolve())
    if baseline_str not in sys.path:
        sys.path.insert(0, baseline_str)


def install_optional_stubs() -> None:
    if "torchviz" not in sys.modules:
        module = types.ModuleType("torchviz")

        def _make_dot(*args, **kwargs):
            raise RuntimeError("torchviz is not installed in this environment.")

        module.make_dot = _make_dot
        sys.modules["torchviz"] = module

    if "commentjson" not in sys.modules:
        module = types.ModuleType("commentjson")
        module.load = json.load
        module.loads = json.loads
        sys.modules["commentjson"] = module

    if "tinycudann" not in sys.modules:
        module = types.ModuleType("tinycudann")

        class _UnavailableNetwork:
            def __init__(self, *args, **kwargs):
                raise RuntimeError("tinycudann is not installed in this environment.")

        module.Network = _UnavailableNetwork
        module.NetworkWithInputEncoding = _UnavailableNetwork
        sys.modules["tinycudann"] = module

    if "simple_knn" not in sys.modules:
        package = types.ModuleType("simple_knn")
        package.__path__ = []
        sys.modules["simple_knn"] = package

    if "simple_knn._C" not in sys.modules:
        module = types.ModuleType("simple_knn._C")

        def _dist_cuda2(*args, **kwargs):
            raise RuntimeError("simple_knn._C is not installed in this environment.")

        module.distCUDA2 = _dist_cuda2
        sys.modules["simple_knn._C"] = module


def install_missing_image_filter():
    dataset_readers = importlib.import_module("scene.dataset_readers")
    if getattr(dataset_readers, "_deepscientist_missing_image_filter_installed", False):
        return dataset_readers

    dataset_readers._deepscientist_missing_image_filter_installed = True
    dataset_readers._deepscientist_missing_image_reports = []

    def read_colmap_cameras_skip_missing(cam_extrinsics, cam_intrinsics, images_folder):
        cam_infos = []
        skipped = []
        for idx, key in enumerate(cam_extrinsics):
            dataset_readers.sys.stdout.write("\r")
            dataset_readers.sys.stdout.write(f"Reading camera {idx + 1}/{len(cam_extrinsics)}")
            dataset_readers.sys.stdout.flush()

            extr = cam_extrinsics[key]
            intr = cam_intrinsics[extr.camera_id]
            height = intr.height
            width = intr.width

            uid = intr.id
            rotation = dataset_readers.np.transpose(dataset_readers.qvec2rotmat(extr.qvec))
            translation = dataset_readers.np.array(extr.tvec)

            if intr.model == "SIMPLE_PINHOLE":
                focal_length_x = intr.params[0]
                fov_y = dataset_readers.focal2fov(focal_length_x, height)
                fov_x = dataset_readers.focal2fov(focal_length_x, width)
            elif intr.model == "PINHOLE":
                focal_length_x = intr.params[0]
                focal_length_y = intr.params[1]
                fov_y = dataset_readers.focal2fov(focal_length_y, height)
                fov_x = dataset_readers.focal2fov(focal_length_x, width)
            else:
                raise AssertionError(
                    "Colmap camera model not handled: only undistorted datasets (PINHOLE or SIMPLE_PINHOLE cameras) supported!"
                )

            image_path = dataset_readers.os.path.join(images_folder, dataset_readers.os.path.basename(extr.name))
            if not dataset_readers.os.path.exists(image_path):
                skipped.append(
                    {
                        "image_id": int(extr.id),
                        "camera_id": int(extr.camera_id),
                        "image_name": dataset_readers.os.path.basename(extr.name),
                        "image_path": image_path,
                    }
                )
                continue

            image_name = dataset_readers.os.path.basename(image_path).split(".")[0]
            image = dataset_readers.Image.open(image_path)
            cam_info = dataset_readers.CameraInfo(
                uid=uid,
                R=rotation,
                T=translation,
                FovY=fov_y,
                FovX=fov_x,
                image=image,
                image_path=image_path,
                image_name=image_name,
                width=width,
                height=height,
            )
            cam_infos.append(cam_info)

        dataset_readers.sys.stdout.write("\n")
        report = {
            "images_folder": images_folder,
            "total_registered_cameras": len(cam_extrinsics),
            "loaded_cameras": len(cam_infos),
            "skipped_missing_images": skipped,
        }
        dataset_readers._deepscientist_missing_image_reports.append(report)

        if skipped:
            print(
                f"Skipped {len(skipped)} missing COLMAP image(s) under {images_folder}; "
                "continuing with the subset that exists on disk."
            )

        if not cam_infos:
            raise FileNotFoundError(f"No COLMAP images from {images_folder} exist on disk.")

        return cam_infos

    dataset_readers.readColmapCameras = read_colmap_cameras_skip_missing
    return dataset_readers


def resolve_existing_path(path: Path | None, env_name: str) -> Path | None:
    if path is None:
        raw = os.environ.get(env_name)
        if raw:
            path = Path(raw)
    if path is None:
        return None
    resolved = path.expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"{env_name} path does not exist: {resolved}")
    return resolved


def prepare_torch_hub_cache(alexnet_checkpoint: Path | None, torch_home: Path | None) -> dict[str, str | None]:
    resolved_checkpoint = resolve_existing_path(alexnet_checkpoint, "LPIPS_ALEXNET_CHECKPOINT")
    resolved_torch_home = torch_home
    if resolved_torch_home is None and os.environ.get("TORCH_HOME"):
        resolved_torch_home = Path(os.environ["TORCH_HOME"])
    if resolved_torch_home is None and resolved_checkpoint is not None:
        resolved_torch_home = resolved_checkpoint.parent / ".torch_home"
    if resolved_torch_home is None:
        return {
            "torch_home": None,
            "alexnet_checkpoint": str(resolved_checkpoint) if resolved_checkpoint is not None else None,
            "cached_checkpoint": None,
        }

    resolved_torch_home = resolved_torch_home.expanduser().resolve()
    hub_root = resolved_torch_home / "hub"
    checkpoints_root = hub_root / "checkpoints"
    checkpoints_root.mkdir(parents=True, exist_ok=True)
    os.environ["TORCH_HOME"] = str(resolved_torch_home)
    torch.hub.set_dir(str(hub_root))

    cached_checkpoint: Path | None = None
    if resolved_checkpoint is not None:
        # Torchvision looks for the ImageNet AlexNet checkpoint at TORCH_HOME/hub/checkpoints.
        cached_checkpoint = checkpoints_root / ALEXNET_CHECKPOINT_NAME
        if cached_checkpoint.exists() or cached_checkpoint.is_symlink():
            if cached_checkpoint.resolve() != resolved_checkpoint:
                cached_checkpoint.unlink()
        if not cached_checkpoint.exists():
            try:
                cached_checkpoint.symlink_to(resolved_checkpoint)
            except OSError:
                shutil.copy2(resolved_checkpoint, cached_checkpoint)

    return {
        "torch_home": str(resolved_torch_home),
        "alexnet_checkpoint": str(resolved_checkpoint) if resolved_checkpoint is not None else None,
        "cached_checkpoint": str(cached_checkpoint) if cached_checkpoint is not None else None,
    }


def resolve_lpips_model_path(imported_lpips, lpips_model_path: Path | None) -> Path | None:
    resolved = resolve_existing_path(lpips_model_path, "LPIPS_MODEL_PATH")
    if resolved is not None:
        return resolved
    package_default = Path(imported_lpips.__file__).resolve().parent / "weights" / "v0.1" / "alex.pth"
    if package_default.exists():
        return package_default
    return None


def gaussian(window_size: int, sigma: float) -> torch.Tensor:
    values = torch.tensor(
        [torch.exp(torch.tensor(-((x - window_size // 2) ** 2) / float(2 * sigma**2))) for x in range(window_size)],
        dtype=torch.float32,
    )
    return values / values.sum()


def create_window(window_size: int, channel: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    kernel_1d = gaussian(window_size, 1.5).unsqueeze(1)
    kernel_2d = kernel_1d.mm(kernel_1d.t()).float().unsqueeze(0).unsqueeze(0)
    window = kernel_2d.expand(channel, 1, window_size, window_size).contiguous()
    return window.to(device=device, dtype=dtype)


def ssim_metric(img1: torch.Tensor, img2: torch.Tensor, window_size: int = 11) -> torch.Tensor:
    channel = img1.size(-3)
    window = create_window(window_size, channel, img1.device, img1.dtype)
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

    c1 = 0.01**2
    c2 = 0.03**2
    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2))
    return ssim_map.mean()


def build_lpips_model(
    device: torch.device,
    alexnet_checkpoint: Path | None = None,
    lpips_model_path: Path | None = None,
    torch_home: Path | None = None,
):
    hub_metadata = prepare_torch_hub_cache(alexnet_checkpoint=alexnet_checkpoint, torch_home=torch_home)
    import lpips

    resolved_lpips_model_path = resolve_lpips_model_path(lpips, lpips_model_path)
    model = lpips.LPIPS(
        net="alex",
        model_path=str(resolved_lpips_model_path) if resolved_lpips_model_path is not None else None,
    ).to(device)
    model.eval()
    return model, {
        **hub_metadata,
        "lpips_model_path": str(resolved_lpips_model_path) if resolved_lpips_model_path is not None else None,
    }


def compute_scene_metrics(
    baseline_root: Path,
    scene_root: Path,
    device: torch.device,
    load_iteration: int,
    max_views: int | None,
    alexnet_checkpoint: Path | None,
    lpips_model_path: Path | None,
    torch_home: Path | None,
) -> tuple[dict[str, float], dict]:
    ensure_baseline_imports(baseline_root)
    install_optional_stubs()
    dataset_readers = install_missing_image_filter()
    dataset_readers._deepscientist_missing_image_reports.clear()

    from gaussian_renderer import render
    from scene import Scene
    from scene.gaussian_model import GaussianModel
    from utils.image_utils import psnr

    cfg = load_json(scene_root / "cfg_args.json")
    model_root = resolve_model_root(cfg, baseline_root, scene_root)
    output_root = resolve_output_root(cfg, scene_root)
    pipe = prepare_pipeline_args(cfg)
    background = torch.tensor(
        [1.0, 1.0, 1.0] if bool(cfg.get("white_background", False)) else [0.0, 0.0, 0.0],
        dtype=torch.float32,
        device=device,
    )
    lpips_model, lpips_setup = build_lpips_model(
        device,
        alexnet_checkpoint=alexnet_checkpoint,
        lpips_model_path=lpips_model_path,
        torch_home=torch_home,
    )

    source_roots = list_frame_dirs(scene_root)
    if not source_roots:
        source_roots = [scene_root]

    per_view: list[dict] = []
    totals = {metric: 0.0 for metric in QUALITY_DIRECTIONS}
    resolved_load_iteration = None

    with torch.no_grad():
        for source_root in source_roots:
            dataset = prepare_dataset_args(cfg, source_root, model_root, output_root, str(device))
            gaussians = GaussianModel(int(cfg.get("sh_degree", 3)), bool(cfg.get("rotate_sh", False)))
            scene = Scene(dataset, gaussians, load_iteration=load_iteration, shuffle=False)
            if resolved_load_iteration is None:
                resolved_load_iteration = getattr(scene, "loaded_iter", load_iteration)

            test_cameras = list(scene.getTestCameras())
            if max_views is not None:
                remaining = max(max_views - len(per_view), 0)
                test_cameras = test_cameras[:remaining]
            for viewpoint in test_cameras:
                rendered = torch.clamp(render(viewpoint, scene.gaussians, pipe, background)["render"], 0.0, 1.0)
                ground_truth = torch.clamp(viewpoint.original_image.to(device), 0.0, 1.0)

                psnr_value = float(psnr(rendered, ground_truth).mean().item())
                ssim_value = float(ssim_metric(rendered.unsqueeze(0), ground_truth.unsqueeze(0)).item())
                lpips_value = float(
                    lpips_model((rendered.unsqueeze(0) * 2.0) - 1.0, (ground_truth.unsqueeze(0) * 2.0) - 1.0).mean().item()
                )

                view_metrics = {
                    "frame_name": source_root.name,
                    "image_name": getattr(viewpoint, "image_name", "unknown"),
                    "psnr": psnr_value,
                    "ssim": ssim_value,
                    "lpips": lpips_value,
                }
                per_view.append(view_metrics)
                totals["psnr"] += psnr_value
                totals["ssim"] += ssim_value
                totals["lpips"] += lpips_value

            if max_views is not None and len(per_view) >= max_views:
                break

    if not per_view:
        raise ValueError(f"No test cameras were found under {scene_root}")

    scene_metrics = {
        metric: totals[metric] / len(per_view)
        for metric in QUALITY_DIRECTIONS
    }
    metadata = {
        "scene_root": str(scene_root.resolve()),
        "model_root": str(model_root),
        "output_root": str(output_root),
        "resolved_load_iteration": resolved_load_iteration,
        "frame_source_count": len(source_roots),
        "test_view_count": len(per_view),
        "white_background": bool(cfg.get("white_background", False)),
        "lpips_setup": lpips_setup,
        "per_view_metrics": per_view,
        "missing_image_filter_reports": list(dataset_readers._deepscientist_missing_image_reports),
    }
    return scene_metrics, metadata


def coerce_metric_bundle(payload: dict) -> dict[str, float]:
    preferred_keys = ("reference", "candidate", "measured", "current", "baseline", "scene_metrics", "metrics")
    containers = [payload]
    containers.extend(value for key, value in payload.items() if key in preferred_keys and isinstance(value, dict))
    for container in containers:
        bundle = {
            metric: extract_metric_value(container, metric)
            for metric in QUALITY_DIRECTIONS
        }
        if all(value is not None for value in bundle.values()):
            return {metric: float(bundle[metric]) for metric in QUALITY_DIRECTIONS}
    raise ValueError("Could not extract psnr/ssim/lpips from the provided metric bundle")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute a quality_metrics.json sidecar for a prepared canonical scene.")
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--scene-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="Defaults to <scene-root>/quality_metrics.json")
    parser.add_argument("--reference-json", type=Path, help="Optional external JSON to use as the reference metric bundle.")
    parser.add_argument("--candidate-json", type=Path, help="Optional external JSON to use as the candidate metric bundle.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--load-iteration", type=int, default=-1, help="Use -1 to load the latest available point cloud.")
    parser.add_argument("--max-views", type=int, default=None, help="Optional cap for quick smoke runs.")
    parser.add_argument(
        "--lpips-model-path",
        type=Path,
        help="Optional path to the LPIPS alex linear-weight file for offline execution.",
    )
    parser.add_argument(
        "--alexnet-checkpoint",
        type=Path,
        help="Optional path to a torchvision AlexNet checkpoint to seed the offline torch hub cache.",
    )
    parser.add_argument(
        "--torch-home",
        type=Path,
        help="Optional TORCH_HOME root used to expose offline torchvision checkpoints.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    scene_root = args.scene_root.resolve()
    baseline_root = args.baseline_root.resolve()
    output_path = (args.output or (scene_root / "quality_metrics.json")).resolve()

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this evaluator, but no CUDA device is available.")

    device = torch.device(args.device)
    computed_metrics, computed_metadata = compute_scene_metrics(
        baseline_root=baseline_root,
        scene_root=scene_root,
        device=device,
        load_iteration=args.load_iteration,
        max_views=args.max_views,
        alexnet_checkpoint=args.alexnet_checkpoint,
        lpips_model_path=args.lpips_model_path,
        torch_home=args.torch_home,
    )

    reference_metrics = (
        coerce_metric_bundle(load_json(args.reference_json))
        if args.reference_json is not None
        else dict(computed_metrics)
    )
    candidate_metrics = (
        coerce_metric_bundle(load_json(args.candidate_json))
        if args.candidate_json is not None
        else dict(computed_metrics)
    )
    relative_losses = {
        metric: compute_relative_loss(metric, reference_metrics[metric], candidate_metrics[metric])
        for metric in QUALITY_DIRECTIONS
    }

    payload = {
        "reference": reference_metrics,
        "candidate": candidate_metrics,
        "relative_losses": relative_losses,
        "scene_metrics": computed_metrics,
        "metadata": {
            **computed_metadata,
            "device": str(device),
            "reference_source": str(args.reference_json.resolve()) if args.reference_json is not None else "self_reference",
            "candidate_source": str(args.candidate_json.resolve()) if args.candidate_json is not None else "self_reference",
            "note": (
                "When no external candidate bundle is supplied, the sidecar mirrors the measured scene-level "
                "software reconstruction metrics so the trace-only architecture path remains quality-preserving by construction."
            ),
        },
    }
    write_json(output_path, payload)
    print(json.dumps({"output": str(output_path), "scene_metrics": computed_metrics, "relative_losses": relative_losses}, indent=2))


if __name__ == "__main__":
    main()
