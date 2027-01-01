"""scripts/build_mesh_wheel.py: what goes into the manipulapy-meshes wheel."""

import importlib.util
import subprocess
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pytest

from ManipulaPy.urdf.resolver import PackageResolver

ROOT = Path(__file__).resolve().parents[1]
DATA = "ManipulaPy/ManipulaPy_data"

_spec = importlib.util.spec_from_file_location(
    "build_mesh_wheel", ROOT / "scripts" / "build_mesh_wheel.py"
)
script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(script)


def _repo(tmp_path, files, untracked=()):
    """A git repository with ``files`` (path below ManipulaPy_data -> text)."""
    root = tmp_path / "repo"
    for name, text in files.items():
        path = root / DATA / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    for command in (["init", "-q"], ["add", "-A"]):
        subprocess.run(["git", *command], cwd=root, check=True)
    for name in untracked:
        subprocess.run(
            ["git", "rm", "-q", "--cached", f"{DATA}/{name}"], cwd=root, check=True
        )
    return root


def _urdf(*meshes):
    shapes = "".join(f'<mesh filename="{name}"/>' for name in meshes)
    return f"<robot>{shapes}</robot>"


def _robot(**extra):
    return {
        "arm/one/one.urdf": _urdf(
            "package://one_support/meshes/b.obj", "package://one_support/meshes/a.stl"
        ),
        "arm/meshes/a.stl": "solid a",
        "arm/meshes/b.obj": "mtllib b.mtl\n",
        "arm/meshes/b.mtl": "newmtl x\nmap_Kd skin.png\n",
        "arm/meshes/skin.png": "png",
        "arm/meshes/unused.stl": "solid u",
        "arm/meshes/LICENSE": "licence",
        "arm/meshes/NOTICE": "notice",
        **extra,
    }


def test_the_list_holds_used_meshes_and_their_licences_in_order(tmp_path):
    root = _repo(tmp_path, _robot())

    files = script.wheel_files(root)

    assert files == [
        f"{DATA}/arm/meshes/{name}"
        for name in ("LICENSE", "NOTICE", "a.stl", "b.mtl", "b.obj", "skin.png")
    ]
    assert script.wheel_files(root) == files


def test_a_mesh_without_a_licence_file_fails(tmp_path):
    files = _robot()
    del files["arm/meshes/LICENSE"]
    # A licence above ManipulaPy_data, such as the repository's, does not count.
    files["../LICENSE"] = "AGPL"

    with pytest.raises(SystemExit, match="no licence file.*a.stl"):
        script.wheel_files(_repo(tmp_path, files))


@pytest.mark.parametrize("name", ["arm/meshes/a.stl", "arm/meshes/LICENSE"])
def test_an_untracked_file_fails(tmp_path, name):
    root = _repo(tmp_path, _robot(), untracked=[name])

    with pytest.raises(SystemExit, match="not tracked by git"):
        script.wheel_files(root)


def test_a_missing_mesh_fails(tmp_path):
    files = _robot()
    del files["arm/meshes/a.stl"]

    with pytest.raises(SystemExit, match="not found.*a.stl"):
        script.wheel_files(_repo(tmp_path, files))


def test_an_lfs_pointer_fails(tmp_path):
    files = _robot()
    files["arm/meshes/a.stl"] = "version https://git-lfs.github.com/spec/v1\noid x\n"

    with pytest.raises(SystemExit, match="Git LFS pointer.*a.stl"):
        script.wheel_files(_repo(tmp_path, files))


def test_the_bundled_list_is_what_the_loader_resolves():
    used = set()
    for urdf in (ROOT / DATA).rglob("*.urdf"):
        if "_source" in urdf.parts:
            continue
        resolver = PackageResolver.for_urdf(urdf)
        resolver.add_search_path(urdf.parent)
        for mesh in ET.parse(urdf).getroot().iter("mesh"):
            path = Path(resolver.resolve(mesh.get("filename")))
            assert path.is_file(), f"{urdf}: {mesh.get('filename')}"
            used.add(path.resolve().relative_to(ROOT).as_posix())
    files = script.wheel_files(ROOT)
    others = {name for name in files if name not in used}

    assert used <= set(files)
    assert {Path(name).name.split(".")[0] for name in others} == {
        "LICENSE",
        "NOTICE",
        "link2_vhacd2",  # the one .mtl that an OBJ file names
    }


def test_wheel_is_data_only(tmp_path):
    pytest.importorskip("setuptools", minversion="77")
    root = _repo(tmp_path, _robot())
    (root / "scripts").mkdir()
    (root / "scripts" / "mesh_package").symlink_to(ROOT / "scripts" / "mesh_package")

    wheel = script.build(root, tmp_path / "dist")

    names = zipfile.ZipFile(wheel).namelist()
    data = sorted(n for n in names if ".dist-info/" not in n)
    assert data == script.wheel_files(root)
    assert wheel.name == "manipulapy_meshes-1.0.0-py3-none-any.whl"
    assert any(n.endswith(f"licenses/{DATA}/arm/meshes/LICENSE") for n in names)


def test_a_wheel_over_the_size_limit_fails(tmp_path, monkeypatch):
    pytest.importorskip("setuptools", minversion="77")
    root = _repo(tmp_path, _robot())
    (root / "scripts").mkdir()
    (root / "scripts" / "mesh_package").symlink_to(ROOT / "scripts" / "mesh_package")
    monkeypatch.setattr(script, "MAX_BYTES", 100)

    with pytest.raises(SystemExit, match="larger than"):
        script.build(root, tmp_path / "dist")
    assert not list((tmp_path / "dist").glob("*.whl"))
