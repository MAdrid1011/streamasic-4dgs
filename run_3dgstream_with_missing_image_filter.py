from __future__ import annotations

import argparse
import importlib
import os
import runpy
import sys
import types
from pathlib import Path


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
        if skipped:
            print(
                f"Skipped {len(skipped)} missing COLMAP image(s) under {images_folder}; "
                "continuing with the subset that exists on disk."
            )
        if not cam_infos:
            raise FileNotFoundError(f"No COLMAP images from {images_folder} exist on disk.")
        dataset_readers._deepscientist_missing_image_reports.append(
            {
                "images_folder": images_folder,
                "total_registered_cameras": len(cam_extrinsics),
                "loaded_cameras": len(cam_infos),
                "skipped_missing_images": skipped,
            }
        )
        return cam_infos

    dataset_readers.readColmapCameras = read_colmap_cameras_skip_missing
    return dataset_readers


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a 3DGStream baseline entrypoint after installing the missing-image filter patch."
    )
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--entrypoint", type=str, required=True, help="Relative path under baseline-root, e.g. train.py")
    parser.add_argument("entry_args", nargs=argparse.REMAINDER)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    baseline_root = args.baseline_root.resolve()
    entrypoint = (baseline_root / args.entrypoint).resolve()
    if not entrypoint.exists():
        raise FileNotFoundError(f"Entrypoint does not exist: {entrypoint}")

    ensure_baseline_imports(baseline_root)
    install_optional_stubs()
    install_missing_image_filter()

    forwarded_args = list(args.entry_args)
    if forwarded_args and forwarded_args[0] == "--":
        forwarded_args = forwarded_args[1:]

    previous_argv = sys.argv[:]
    previous_cwd = Path.cwd()
    try:
        os.chdir(baseline_root)
        sys.argv = [str(entrypoint), *forwarded_args]
        runpy.run_path(str(entrypoint), run_name="__main__")
    finally:
        sys.argv = previous_argv
        os.chdir(previous_cwd)


if __name__ == "__main__":
    main()
