from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path


DEFAULT_SCENE_NAMES = [
    "coffee_martini",
    "cook_spinach",
    "cut_roasted_beef",
    "flame_salmon",
    "sear_steak",
    "meet_room",
]

SKIP_DIR_NAMES = {
    ".git",
    ".hg",
    ".svn",
    ".tox",
    ".venv",
    ".mypy_cache",
    ".pytest_cache",
    "__pycache__",
    ".ds",
    "node_modules",
    "dist",
    "build",
}

ARCHIVE_SUFFIXES = {
    ".zip",
    ".tar",
    ".gz",
    ".tgz",
    ".bz2",
    ".xz",
    ".7z",
}

CONFIG_SUFFIXES = {".py", ".json", ".yaml", ".yml", ".txt"}
MEDIA_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv"}


def normalize_token(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def sanitize_output_stem(text: str) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "_", text.strip())
    sanitized = sanitized.strip("._")
    return sanitized or "scene"


def relative_string(path: Path, base: Path) -> str:
    try:
        return str(path.relative_to(base))
    except ValueError:
        return str(path)


def canonical_path_key(path: Path) -> str:
    return str(path.resolve()).lower()


def make_scene_aliases(scene_names: list[str]) -> dict[str, str]:
    aliases = {}
    for name in scene_names:
        canonical = name
        aliases[normalize_token(name)] = canonical
    return aliases


def match_scene_name(text: str, aliases: dict[str, str]) -> str | None:
    normalized = normalize_token(text)
    for alias, canonical in aliases.items():
        if alias and alias in normalized:
            return canonical
    return None


def find_prepared_images(frame_dir: Path) -> str | None:
    preferred = []
    preferred.append(frame_dir / "images")
    preferred.extend(sorted(p for p in frame_dir.iterdir() if p.is_dir() and p.name.startswith("images")))
    for candidate in preferred:
        if candidate.exists():
            return candidate.name
    return None


def collect_prepared_scene(scene_root: Path, root: Path, aliases: dict[str, str]) -> dict | None:
    cfg_path = scene_root / "cfg_args.json"
    if not cfg_path.exists():
        return None
    frame_dirs = sorted(p for p in scene_root.iterdir() if p.is_dir() and p.name.startswith("frame"))
    if not frame_dirs:
        return None
    sample_image_dirs = []
    for frame_dir in frame_dirs[:3]:
        image_dir_name = find_prepared_images(frame_dir)
        if image_dir_name:
            sample_image_dirs.append(image_dir_name)
    if not sample_image_dirs:
        return None
    canonical_scene_name = match_scene_name(scene_root.name, aliases)
    return {
        "scene_name": scene_root.name,
        "scene_root": str(scene_root),
        "discovered_under": str(root),
        "frame_count": len(frame_dirs),
        "sample_image_dirs": sample_image_dirs,
        "kind": "prepared_3dgstream_scene",
        "canonical_scene_name": canonical_scene_name,
        "canonical_candidate": canonical_scene_name is not None,
    }


def collect_layout_match(scene_root: Path, root: Path, layout: str, scene_name: str) -> dict:
    return {
        "scene_name": scene_name,
        "scene_root": str(scene_root),
        "discovered_under": str(root),
        "layout": layout,
    }


def collect_file_clue(path: Path, root: Path, scene_name: str, kind: str) -> dict:
    return {
        "scene_name": scene_name,
        "path": str(path),
        "discovered_under": str(root),
        "kind": kind,
    }


def iter_tree(root: Path):
    for dirpath, dirnames, filenames in os.walk(root, topdown=True):
        dirnames[:] = [name for name in dirnames if name not in SKIP_DIR_NAMES]
        yield Path(dirpath), dirnames, filenames


def search_root(root: Path, aliases: dict[str, str]) -> dict[str, list[dict]]:
    prepared_matches: dict[str, dict] = {}
    n3v_layout_matches: dict[str, dict] = {}
    dynerf_layout_matches: dict[str, dict] = {}
    meet_room_matches: dict[str, dict] = {}
    config_clues: dict[str, dict] = {}
    archive_clues: dict[str, dict] = {}
    media_clues: dict[str, dict] = {}

    for dirpath, _dirnames, filenames in iter_tree(root):
        prepared = collect_prepared_scene(dirpath, root, aliases)
        if prepared:
            prepared_matches[canonical_path_key(Path(prepared["scene_root"]))] = prepared

        parent_name = dirpath.parent.name
        scene_name = match_scene_name(dirpath.name, aliases)
        if scene_name and parent_name in {"N3V", "n3v"}:
            match = collect_layout_match(dirpath, root, "n3v", scene_name)
            n3v_layout_matches[match["scene_root"]] = match
        if scene_name and parent_name in {"dynerf", "DyNeRF"}:
            match = collect_layout_match(dirpath, root, "dynerf", scene_name)
            dynerf_layout_matches[match["scene_root"]] = match
        if scene_name == "meet_room":
            match = collect_layout_match(dirpath, root, "meet_room_candidate", scene_name)
            meet_room_matches[match["scene_root"]] = match

        for filename in filenames:
            path = dirpath / filename
            matched_scene = match_scene_name(path.stem, aliases)
            if not matched_scene:
                continue
            suffix = path.suffix.lower()
            clue = None
            if suffix in CONFIG_SUFFIXES:
                clue = collect_file_clue(path, root, matched_scene, "config_or_metadata")
                config_clues[str(path)] = clue
            elif suffix in ARCHIVE_SUFFIXES:
                clue = collect_file_clue(path, root, matched_scene, "archive")
                archive_clues[str(path)] = clue
            elif suffix in MEDIA_SUFFIXES:
                clue = collect_file_clue(path, root, matched_scene, "media")
                media_clues[str(path)] = clue

    return {
        "prepared_scene_matches": sorted(prepared_matches.values(), key=lambda item: item["scene_root"]),
        "n3v_layout_matches": sorted(n3v_layout_matches.values(), key=lambda item: item["scene_root"]),
        "dynerf_layout_matches": sorted(dynerf_layout_matches.values(), key=lambda item: item["scene_root"]),
        "meet_room_matches": sorted(meet_room_matches.values(), key=lambda item: item["scene_root"]),
        "config_clues": sorted(config_clues.values(), key=lambda item: item["path"]),
        "archive_clues": sorted(archive_clues.values(), key=lambda item: item["path"]),
        "media_clues": sorted(media_clues.values(), key=lambda item: item["path"]),
    }


def build_manifest_entries(prepared_matches: list[dict], manifest_root: Path, tile_size: int) -> list[dict]:
    entries = []
    for match in prepared_matches:
        if not match.get("canonical_candidate"):
            continue
        scene_root = Path(match["scene_root"])
        label = match.get("canonical_scene_name") or match["scene_name"]
        entry = {
            "label": label,
            "scene": relative_string(scene_root, manifest_root),
            "frames": 0,
            "tile_size": tile_size,
            "output_name": f"{sanitize_output_stem(label)}.json",
        }
        entries.append(entry)
    return entries


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))


def write_markdown(path: Path, report: dict) -> None:
    lines = [
        "# Canonical Asset Audit",
        "",
        "## Summary",
        "",
        f"- searched roots: {len(report['searched_roots'])}",
        f"- prepared 3DGStream-compatible scenes: {report['summary']['prepared_scene_count']}",
        f"- prepared canonical-scene candidates: {report['summary']['prepared_canonical_scene_count']}",
        f"- raw N3V layout matches: {report['summary']['n3v_layout_count']}",
        f"- raw DyNeRF layout matches: {report['summary']['dynerf_layout_count']}",
        f"- Meet Room candidates: {report['summary']['meet_room_count']}",
        f"- config clues: {report['summary']['config_clue_count']}",
        f"- archive clues: {report['summary']['archive_clue_count']}",
        f"- media clues: {report['summary']['media_clue_count']}",
        "",
        "## Searched Roots",
        "",
    ]
    for root in report["searched_roots"]:
        lines.append(f"- `{root}`")
    lines.extend(["", "## Prepared Scenes", ""])
    if report["prepared_scene_matches"]:
        for match in report["prepared_scene_matches"]:
            lines.append(
                f"- `{match['scene_root']}`: {match['frame_count']} frames, sample image dirs {match['sample_image_dirs']}, canonical candidate={match['canonical_candidate']}"
            )
    else:
        lines.append("- none")

    lines.extend(["", "## Raw N3V Layout Matches", ""])
    if report["n3v_layout_matches"]:
        for match in report["n3v_layout_matches"]:
            lines.append(f"- `{match['scene_root']}`")
    else:
        lines.append("- none")

    lines.extend(["", "## Raw DyNeRF Layout Matches", ""])
    if report["dynerf_layout_matches"]:
        for match in report["dynerf_layout_matches"]:
            lines.append(f"- `{match['scene_root']}`")
    else:
        lines.append("- none")

    lines.extend(["", "## Meet Room Candidates", ""])
    if report["meet_room_matches"]:
        for match in report["meet_room_matches"]:
            lines.append(f"- `{match['scene_root']}`")
    else:
        lines.append("- none")

    def add_clue_section(title: str, key: str) -> None:
        lines.extend(["", f"## {title}", ""])
        if report[key]:
            for match in report[key]:
                lines.append(f"- `{match['path']}`")
        else:
            lines.append("- none")

    add_clue_section("Config Clues", "config_clues")
    add_clue_section("Archive Clues", "archive_clues")
    add_clue_section("Media Clues", "media_clues")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit local roots for canonical N3DV / DyNeRF assets that can feed the StreamASIC trace path."
    )
    parser.add_argument(
        "--search-root",
        type=Path,
        action="append",
        required=True,
        help="Root to scan. Repeat this flag to search multiple locations.",
    )
    parser.add_argument(
        "--scene-name",
        action="append",
        default=None,
        help="Canonical scene name to search for. Repeat to extend the default list.",
    )
    parser.add_argument("--tile-size", type=int, default=16)
    parser.add_argument("--report-json", type=Path, required=True)
    parser.add_argument("--report-md", type=Path)
    parser.add_argument("--manifest-output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    scene_names = DEFAULT_SCENE_NAMES.copy()
    if args.scene_name:
        scene_names.extend(args.scene_name)
    aliases = make_scene_aliases(scene_names)
    searched_roots = [root.resolve() for root in args.search_root]

    prepared_scene_matches = []
    n3v_layout_matches = []
    dynerf_layout_matches = []
    meet_room_matches = []
    config_clues = []
    archive_clues = []
    media_clues = []

    prepared_by_key: dict[str, dict] = {}
    n3v_by_key: dict[str, dict] = {}
    dynerf_by_key: dict[str, dict] = {}
    meet_room_by_key: dict[str, dict] = {}
    config_by_key: dict[str, dict] = {}
    archive_by_key: dict[str, dict] = {}
    media_by_key: dict[str, dict] = {}

    for root in searched_roots:
        if not root.exists():
            continue
        root_report = search_root(root, aliases)
        for match in root_report["prepared_scene_matches"]:
            prepared_by_key[canonical_path_key(Path(match["scene_root"]))] = match
        for match in root_report["n3v_layout_matches"]:
            n3v_by_key[canonical_path_key(Path(match["scene_root"]))] = match
        for match in root_report["dynerf_layout_matches"]:
            dynerf_by_key[canonical_path_key(Path(match["scene_root"]))] = match
        for match in root_report["meet_room_matches"]:
            meet_room_by_key[canonical_path_key(Path(match["scene_root"]))] = match
        for match in root_report["config_clues"]:
            config_by_key[str(Path(match["path"]).resolve())] = match
        for match in root_report["archive_clues"]:
            archive_by_key[str(Path(match["path"]).resolve())] = match
        for match in root_report["media_clues"]:
            media_by_key[str(Path(match["path"]).resolve())] = match

    prepared_scene_matches = sorted(prepared_by_key.values(), key=lambda item: item["scene_root"])
    n3v_layout_matches = sorted(n3v_by_key.values(), key=lambda item: item["scene_root"])
    dynerf_layout_matches = sorted(dynerf_by_key.values(), key=lambda item: item["scene_root"])
    meet_room_matches = sorted(meet_room_by_key.values(), key=lambda item: item["scene_root"])
    config_clues = sorted(config_by_key.values(), key=lambda item: item["path"])
    archive_clues = sorted(archive_by_key.values(), key=lambda item: item["path"])
    media_clues = sorted(media_by_key.values(), key=lambda item: item["path"])

    report = {
        "searched_roots": [str(root) for root in searched_roots],
        "prepared_scene_matches": prepared_scene_matches,
        "n3v_layout_matches": n3v_layout_matches,
        "dynerf_layout_matches": dynerf_layout_matches,
        "meet_room_matches": meet_room_matches,
        "config_clues": config_clues,
        "archive_clues": archive_clues,
        "media_clues": media_clues,
        "summary": {
            "prepared_scene_count": len(prepared_scene_matches),
            "prepared_canonical_scene_count": sum(
                1 for match in prepared_scene_matches if match.get("canonical_candidate")
            ),
            "n3v_layout_count": len(n3v_layout_matches),
            "dynerf_layout_count": len(dynerf_layout_matches),
            "meet_room_count": len(meet_room_matches),
            "config_clue_count": len(config_clues),
            "archive_clue_count": len(archive_clues),
            "media_clue_count": len(media_clues),
        },
    }

    manifest_note = "not requested"
    if args.manifest_output:
        manifest_path = args.manifest_output.resolve()
        manifest_root = manifest_path.parent
        entries = build_manifest_entries(prepared_scene_matches, manifest_root, args.tile_size)
        if entries:
            manifest = {
                "surface_id": "streamasic-discovered-surface",
                "notes": [
                    "Generated automatically from discover_canonical_assets.py.",
                    "Entries are restricted to prepared 3DGStream-compatible scene roots.",
                ],
                "entries": entries,
            }
            write_json(manifest_path, manifest)
            manifest_note = f"wrote {manifest_path}"
        else:
            if manifest_path.exists():
                manifest_path.unlink()
                manifest_note = "skipped because no prepared canonical scenes were found; removed stale manifest"
            else:
                manifest_note = "skipped because no prepared canonical scenes were found"
    report["manifest_generation"] = manifest_note

    write_json(args.report_json.resolve(), report)
    if args.report_md:
        write_markdown(args.report_md.resolve(), report)

    print(json.dumps(report["summary"], indent=2))
    print(f"report_json={args.report_json.resolve()}")
    if args.report_md:
        print(f"report_md={args.report_md.resolve()}")
    print(f"manifest_generation={manifest_note}")


if __name__ == "__main__":
    main()
