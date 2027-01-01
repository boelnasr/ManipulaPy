"""A user without the mesh files is told the extra that installs them."""

import logging
import shutil
import types

import pytest

from ManipulaPy.collision import CollisionModel
from ManipulaPy.ManipulaPy_data import get_robot_urdf
from ManipulaPy.potential_field import CollisionChecker
from ManipulaPy.urdf import URDF, resolver
from ManipulaPy.urdf._pybullet import load_urdf
from ManipulaPy.urdf.geometry.mesh_loader import load_mesh

EXTRA = 'pip install "ManipulaPy[meshes]"'


def _without_meshes(tmp_path, name="ur5"):
    copy = tmp_path / f"{name}.urdf"
    shutil.copy(get_robot_urdf(name), copy)
    return str(copy)


# ur5 names its meshes with package://, crx5ia with relative paths.
@pytest.mark.parametrize("name", ["ur5", "crx5ia"])
def test_collision_model_and_checker(tmp_path, name):
    path = _without_meshes(tmp_path, name)
    joints = URDF.load(path, load_meshes=False).actuated_joint_names

    for check in (lambda: CollisionModel(path, joints), lambda: CollisionChecker(path)):
        with pytest.raises(ValueError) as error:
            check()
        assert str(error.value).count(EXTRA) == 1


def test_mesh_loaders_and_validation(tmp_path, caplog):
    robot = URDF.load(_without_meshes(tmp_path), load_meshes=False)
    unresolved = robot.links[1].collisions[0].geometry
    issues = [i for i in robot.validate_physics().issues if "missing" in i.code]
    assert issues and all(EXTRA in i.remediation for i in issues)

    caplog.set_level(logging.WARNING)
    caplog.clear()
    assert unresolved.vertices is None
    assert load_mesh(str(tmp_path / "gone.stl")) is None
    assert [EXTRA in record.getMessage() for record in caplog.records] == [True, True]


def test_unresolved_package_of_a_bundled_robot(tmp_path, caplog, monkeypatch):
    # The bundled data of a PyPI install: URDF files and no meshes.
    (tmp_path / "ur5").mkdir()
    path = _without_meshes(tmp_path / "ur5")
    caplog.set_level(logging.WARNING)

    URDF.load(path, load_meshes=False)
    assert EXTRA not in caplog.text  # a robot of the user's own

    monkeypatch.setattr(resolver, "_BUNDLED_DATA", tmp_path.resolve())
    URDF.load(path, load_meshes=False)
    assert EXTRA in caplog.text


def test_pybullet_load_failure(tmp_path, caplog):
    p = pytest.importorskip("pybullet")
    if not isinstance(p, types.ModuleType):  # conftest's stand-in
        pytest.skip("needs the real pybullet")
    client = p.connect(p.DIRECT)
    try:
        with pytest.raises(p.error):
            load_urdf(p, _without_meshes(tmp_path), physicsClientId=client)
    finally:
        p.disconnect(client)
    assert EXTRA in caplog.text
