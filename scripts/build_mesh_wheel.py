#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build the manipulapy-meshes wheel: the meshes that the bundled URDFs use.

The wheel installs them where a clone has them, next to the URDF files of the
ManipulaPy wheel, so that no loader needs to know about it. Only files that git
tracks go in, each mesh with the licence of its folder.

Usage:
    python scripts/build_mesh_wheel.py [outdir]    # default: dist/meshes
"""

from __future__ import annotations

import re
import shutil
import subprocess  # nosec B404  # dev/CI script, constant argv, no shell
import sys
import tempfile
import zipfile
from pathlib import Path
from xml.etree import ElementTree  # nosec B405  # reads our own tracked URDFs

ROOT = Path(__file__).resolve().parents[1]
DATA = "ManipulaPy/ManipulaPy_data"
PACKAGE = "scripts/mesh_package"
MAX_BYTES = 95_000_000  # PyPI refuses files over 100 MB
LFS_HEADER = b"version https://git-lfs"


def _find(name: str, folder: Path, data: Path) -> Path:
    """The file that the mesh ``name`` of a URDF in ``folder`` means."""
    if not name.startswith("package://"):
        candidates = [folder / name]
    else:
        package, _, relative = name[len("package://") :].partition("/")
        folders = [folder, *folder.parents]
        candidates = [
            base / part
            for base in folders[: folders.index(data)]
            for part in (f"{package}/{relative}", relative)
        ]
    for path in candidates:
        if path.is_file():
            return path
    raise SystemExit(f"mesh not found: {name} in {folder}")


def _needed(path: Path) -> list[str]:
    """Names of the material files and textures that ``path`` refers to."""
    patterns = {
        ".obj": rb"^mtllib[ \t]+(.+?)\s*$",
        ".mtl": rb"^\s*map_\S+[ \t]+(.+?)\s*$",
        ".dae": rb"<image\b[^>]*>\s*<init_from>\s*(.+?)\s*</init_from>",
    }
    pattern = patterns.get(path.suffix.lower())
    if pattern is None:
        return []
    return [n.decode() for n in re.findall(pattern, path.read_bytes(), re.M)]


def wheel_files(root: Path = ROOT) -> list[str]:
    """Sorted paths, relative to ``root``, of everything the wheel holds."""
    root = root.resolve()
    data = root / DATA
    git = shutil.which("git")
    if git is None:
        raise SystemExit("git is needed to tell which files are tracked")
    listed = subprocess.run(  # nosec B603  # constant argv, no shell
        [git, "ls-files", "-z"], cwd=root, check=True, capture_output=True, text=True
    ).stdout
    tracked = set(listed.split("\0"))

    meshes: set[Path] = set()
    for name in sorted(tracked):
        if not (name.startswith(f"{DATA}/") and name.endswith(".urdf")):
            continue
        if name.startswith(f"{DATA}/_source/"):
            continue
        urdf = root / name
        for mesh in ElementTree.parse(urdf).iter("mesh"):  # nosec B314
            meshes.add(_find(mesh.get("filename", ""), urdf.parent, data))

    queue = list(meshes)
    while queue:
        path = queue.pop()
        for name in _needed(path):
            other = path.parent / name
            if not other.is_file():
                raise SystemExit(f"file not found: {name}, needed by {path}")
            if other not in meshes:
                meshes.add(other)
                queue.append(other)

    files = set(meshes)
    for mesh in sorted(meshes):
        folders = [mesh.parent, *mesh.parent.parents]
        notes = [
            path
            for folder in folders[: folders.index(data)]
            for pattern in ("LICENSE*", "NOTICE*")
            for path in folder.glob(pattern)
        ]
        if not any(path.name == "LICENSE" for path in notes):
            raise SystemExit(f"no licence file for {mesh}")
        files.update(notes)

    names = sorted(path.relative_to(root).as_posix() for path in files)
    for name in names:
        if name not in tracked:
            raise SystemExit(f"not tracked by git: {name}")
        with open(root / name, "rb") as handle:
            if handle.read(len(LFS_HEADER)) == LFS_HEADER:
                raise SystemExit(f"Git LFS pointer, not the file: {name}")
    return names


def build(root: Path, outdir: Path) -> Path:
    """Stage the files in a temporary folder and build the wheel into ``outdir``."""
    names = wheel_files(root)
    outdir = outdir.resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temporary:
        stage = Path(temporary) / "stage"
        shutil.copytree(root / PACKAGE, stage)
        for name in names:
            target = stage / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / name, target)
        built = Path(temporary) / "wheel"
        subprocess.run(  # nosec B603  # this interpreter, constant code
            [
                sys.executable,
                "-c",
                "import sys; from setuptools import build_meta; "
                "build_meta.build_wheel(sys.argv[1])",
                str(built),
            ],
            cwd=stage,
            check=True,
        )
        (wheel,) = built.glob("*.whl")
        with zipfile.ZipFile(wheel) as archive:
            packed = sorted(n for n in archive.namelist() if ".dist-info/" not in n)
        if packed != names:
            differing = sorted(set(packed) ^ set(names))
            raise SystemExit(f"the wheel does not hold the staged files: {differing}")
        if wheel.stat().st_size > MAX_BYTES:
            raise SystemExit(f"{wheel.name} is larger than {MAX_BYTES} bytes")
        return Path(shutil.move(wheel, outdir / wheel.name))


if __name__ == "__main__":
    wheel = build(ROOT, Path(sys.argv[1] if len(sys.argv) > 1 else "dist/meshes"))
    print(f"{wheel} ({wheel.stat().st_size} bytes)")
