#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Wrong or missing mass data must not pass silently."""

import types
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from ManipulaPy import ManipulaPy_data
from ManipulaPy.urdf import URDF, validate_urdf
from ManipulaPy.urdf.types import JointType
from ManipulaPy.urdf_processor import URDFToSerialManipulator

DATA = Path(ManipulaPy_data.__file__).parent
ROBOTS = sorted(
    p.relative_to(DATA).as_posix()
    for p in DATA.rglob("*.urdf")
    if "_source" not in p.parts
)
GOOD = (0.02, 0.02, 0.01)


def _inertial(mass=1.0, moments=GOOD):
    ixx, iyy, izz = moments
    return (
        f'<inertial><origin xyz="0.2 0 0"/><mass value="{mass}"/><inertia '
        f'ixx="{ixx}" iyy="{iyy}" izz="{izz}" ixy="0" ixz="0" iyz="0"/></inertial>'
    )


def _write(tmp_path, arm=_inertial(), tool="", base=_inertial(2.0)):
    """One revolute joint about y; ``tool`` is fixed to the arm."""
    path = tmp_path / "arm.urdf"
    path.write_text(f"""<robot name="r">
  <link name="base">{base}</link>
  <link name="arm">{arm}</link>
  <link name="tool">{tool}</link>
  <joint name="j1" type="revolute">
    <parent link="base"/><child link="arm"/><axis xyz="0 1 0"/>
    <limit lower="-1" upper="1" effort="10" velocity="1"/>
  </joint>
  <joint name="fix" type="fixed">
    <parent link="arm"/><child link="tool"/><origin xyz="0.4 0 0"/>
  </joint>
</robot>""")
    return path


def _mass_warnings(build):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        build()
    return [str(w.message) for w in caught if "Dynamics" in str(w.message)]


def _issues(path):
    return [(i.severity.value, i.element_name) for i in _result(path).issues]


def _result(path):
    return validate_urdf(URDF.load(path))


@pytest.mark.parametrize("mass", ["-1", "nan", "inf"])
@pytest.mark.parametrize("link", ["base", "arm", "tool"])
def test_impossible_mass_is_refused_on_load(tmp_path, link, mass):
    path = _write(tmp_path, **{link: _inertial(mass)})
    with pytest.raises(ValueError, match=f"'{link}'"):
        URDF.load(path)


def test_nan_inertia_is_refused_on_load(tmp_path):
    path = _write(tmp_path, arm=_inertial(moments=("nan", 0.02, 0.01)))
    with pytest.raises(ValueError, match="'arm'"):
        URDF.load(path)


def test_negative_mass_set_later_is_an_error(tmp_path):
    robot = URDF.load(_write(tmp_path))
    robot._links["arm"].inertial.mass = -1.0
    result = validate_urdf(robot)
    assert not result.valid
    assert [i.element_name for i in result.errors] == ["arm"]
    with pytest.raises(ValueError, match="'arm'"):
        robot.to_manipulator_dynamics()


@pytest.mark.parametrize(
    "arm",
    ["", _inertial(0), _inertial(moments=(1, 1, 3)), _inertial(moments=(-1, 1, 1))],
    ids=["missing", "zero mass", "triangle inequality", "negative moment"],
)
def test_doubtful_data_warns_once_and_is_reported(tmp_path, arm):
    path = _write(tmp_path, arm=arm)
    for build in (
        lambda: URDFToSerialManipulator(path),
        lambda: URDF.load(path).to_manipulator_dynamics(),
    ):
        messages = _mass_warnings(build)
        assert len(messages) == 1
        assert "arm" in messages[0]
    result = _result(path)
    assert result.valid
    assert [i.element_name for i in result.warnings] == ["arm"]
    assert "arm" in result.warnings[0].message


def test_kinematics_alone_does_not_warn(tmp_path):
    robot = URDF.load(_write(tmp_path, arm=""))
    assert not _mass_warnings(robot.to_serial_manipulator)


@pytest.mark.parametrize(
    "links",
    [{}, {"base": ""}, {"arm": "", "tool": _inertial()}, {"tool": _inertial(0)}],
    ids=["complete", "fixed base", "mass on the fixed tool", "massless tool frame"],
)
def test_harmless_gaps_do_not_warn(tmp_path, links):
    path = _write(tmp_path, **links)
    assert not _mass_warnings(lambda: URDFToSerialManipulator(path))
    assert _issues(path) == []


@pytest.mark.parametrize(
    "path, warns",
    [
        ("abb/irb2400.urdf", True),
        ("fanuc/lrmate200ib.urdf", True),
        ("fanuc/m16ib.urdf", True),
        # Franka's own inertia of panda_link4 is 9.5 % past the limit.
        ("franka_panda/panda.urdf", True),
        ("universal_robots/ur5e/ur5e.urdf", False),
        ("xarm/xarm6_robot.urdf", False),
        ("kinova/gen3/gen3.urdf", False),
        ("fanuc_crx/crx10ia/crx10ia.urdf", False),
    ],
)
def test_bundled_robots(path, warns):
    (file,) = [p for p in DATA.rglob(Path(path).name) if "_source" not in p.parts][:1]
    assert bool(_mass_warnings(lambda: URDFToSerialManipulator(file))) == warns


def _pybullet():
    p = pytest.importorskip("pybullet")
    if not isinstance(p, types.ModuleType):  # conftest's stand-in
        pytest.skip("needs the real pybullet")
    return p


def test_pybullet_backend_does_not_invent_mass(tmp_path):
    _pybullet()
    robot = URDF.load(_write(tmp_path, arm=""), backend="pybullet")
    assert robot._links["arm"].inertial is None
    assert robot._links["tool"].inertial is None
    assert robot._links["base"].inertial.mass == pytest.approx(2.0)


def _without_meshes(path, tmp_path):
    """Copy that PyBullet can load without the ROS packages of the meshes."""
    tree = ET.parse(path)
    for link in tree.getroot().findall("link"):
        for part in link.findall("visual") + link.findall("collision"):
            link.remove(part)
    tree.write(tmp_path / path.name)
    return tmp_path / path.name


@pytest.mark.parametrize("path", ROBOTS)
def test_pybullet_backend_matches_the_builtin_one(tmp_path, path):
    """Same joints, poses and mass data for every bundled robot."""
    _pybullet()
    file = _without_meshes(DATA / path, tmp_path)
    want, got = URDF.load(file), URDF.load(file, backend="pybullet")

    assert got.actuated_joint_names == want.actuated_joint_names
    np.testing.assert_allclose(got.joint_limits, want.joint_limits)
    joints = {j.name: j for j in got.joints}
    for joint in want.joints:
        other = joints[joint.name]
        assert other.mimic == joint.mimic
        # PyBullet calls a continuous joint with limits (Jaco) revolute.
        if joint.joint_type != JointType.CONTINUOUS or joint.limit.range == (0, 0):
            assert other.joint_type == joint.joint_type

    for q in np.random.default_rng(0).uniform(-1, 1, (3, want.num_dofs)):
        cfg = dict(zip(want.actuated_joint_names, q))
        poses = got.link_fk(cfg, use_names=True)
        for name, pose in want.link_fk(cfg, use_names=True).items():
            np.testing.assert_allclose(poses[name], pose, atol=1e-9, err_msg=name)

    for name, link in want._links.items():
        inertial = got._links[name].inertial
        if link.inertial is None:
            assert inertial is None
            continue
        assert inertial.mass == link.inertial.mass
        np.testing.assert_allclose(inertial.inertia, link.inertial.inertia)
        np.testing.assert_allclose(inertial.origin.matrix, link.inertial.origin.matrix)


BOX = '<collision><geometry><box size="0.1 0.1 0.1"/></geometry></collision>'


@pytest.mark.parametrize("path", ["universal_robots/ur5e/ur5e.urdf", None])
def test_simulation_has_the_mass_of_the_file(tmp_path, path):
    """PyBullet gives links without data 1 kg; fixed frames must weigh nothing."""
    p = _pybullet()
    from ManipulaPy.sim import Simulation

    if path:
        path = _without_meshes(DATA / path, tmp_path)
    else:
        path = _write(tmp_path, tool=BOX)
    dynamics = URDFToSerialManipulator(path).dynamics
    n = len(dynamics.Glist)
    client = p.connect(p.DIRECT)
    try:
        sim = Simulation(str(path), [(-1, 1)] * n, physics_client=client)
        sim.setup_simulation()
        q = np.linspace(0.3, 0.8, n)
        still = [0.0] * n
        torque = p.calculateInverseDynamics(sim.robot_id, list(q), still, still)
        frames = [
            p.getDynamicsInfo(sim.robot_id, i)
            for i in range(p.getNumJoints(sim.robot_id))
            if p.getJointInfo(sim.robot_id, i)[12] in (b"tool", b"flange", b"tool0")
        ]
    finally:
        p.disconnect(client)
    want = dynamics.gravity_forces(q, np.array([0, 0, -9.81]))
    np.testing.assert_allclose(np.abs(torque), np.abs(want), atol=1e-3)
    assert frames
    for info in frames:
        assert info[0] == 0
        assert info[2] == (0, 0, 0)


@pytest.mark.parametrize("path", ROBOTS)
def test_simulation_adds_no_mass_to_fixed_frames(tmp_path, path):
    """Every bundled frame without mass, such as Gen3's ``EndEffector_Link``."""
    p = _pybullet()
    from ManipulaPy.sim import Simulation

    links = URDF.load(DATA / path, load_meshes=False)._links
    client = p.connect(p.DIRECT)
    try:
        sim = Simulation(
            str(_without_meshes(DATA / path, tmp_path)),
            [(-1, 1)],
            physics_client=client,
        )
        sim.setup_simulation()
        ids = range(p.getNumJoints(sim.robot_id))
        joints = [p.getJointInfo(sim.robot_id, i) for i in ids]
        masses = {
            j[12].decode(): p.getDynamicsInfo(sim.robot_id, j[0])[0]
            for j in joints
            if j[2] == p.JOINT_FIXED
        }
    finally:
        p.disconnect(client)
    empty = {
        name: mass
        for name, mass in masses.items()
        if links[name].inertial is None or links[name].inertial.mass == 0
    }
    assert empty == dict.fromkeys(empty, 0.0)
    if path == "kinova/gen3/gen3.urdf":
        assert "EndEffector_Link" in empty


@pytest.mark.parametrize(
    "path",
    [
        "universal_robots/ur5e/ur5e.urdf",
        "kinova/gen3/gen3.urdf",
        "franka_panda/panda.urdf",
    ],
)
def test_simulation_uses_the_inertias_of_the_file(tmp_path, path):
    """By default PyBullet estimates them from the collision shapes."""
    p = _pybullet()
    from ManipulaPy.sim import Simulation

    path = _without_meshes(DATA / path, tmp_path)
    links = URDF.load(path)._links
    client = p.connect(p.DIRECT)
    try:
        sim = Simulation(str(path), [(-1, 1)], physics_client=client)
        sim.setup_simulation()
        ids = range(p.getNumJoints(sim.robot_id))
        names = [p.getJointInfo(sim.robot_id, i)[12].decode() for i in ids]
        infos = [p.getDynamicsInfo(sim.robot_id, i) for i in ids]
        axes = [np.reshape(p.getMatrixFromQuaternion(i[4]), (3, 3)) for i in infos]
    finally:
        p.disconnect(client)
    for name, info, R in zip(names, infos, axes):
        inertial = links[name].inertial
        if inertial is None:
            continue
        A = inertial.origin.matrix[:3, :3]
        got, want = R @ np.diag(info[2]) @ R.T, A @ inertial.inertia @ A.T
        if name == "panda_link4":
            # PyBullet refuses this tensor (see IMPOSSIBLE_AT_VENDOR in
            # test_bundled_robot_data.py); only its diagonal can be restored.
            want = np.diag(np.diag(want))
        limit = 1e-3 * np.abs(want).max()
        np.testing.assert_allclose(got, want, atol=limit, err_msg=name)


@pytest.mark.skipif(
    not any(DATA.glob("*/meshes/**/*.stl")), reason="meshes are not installed"
)
@pytest.mark.parametrize("path", ROBOTS)
def test_simulation_loads_the_meshes(path):
    """PyBullet alone does not find the ``package://`` meshes of most robots."""
    p = _pybullet()
    from ManipulaPy.sim import Simulation

    client = p.connect(p.DIRECT)
    try:
        sim = Simulation(str(DATA / path), [(-1, 1)], physics_client=client)
        sim.setup_simulation()
        ids = range(p.getNumJoints(sim.robot_id))
        got = {
            p.getJointInfo(sim.robot_id, i)[12].decode()
            for i in ids
            if p.getCollisionShapeData(sim.robot_id, i)
        }
        if p.getCollisionShapeData(sim.robot_id, -1):
            got.add(p.getBodyInfo(sim.robot_id)[0].decode())
    finally:
        p.disconnect(client)
    links = ET.parse(DATA / path).getroot().findall("link")
    want = {
        k.get("name") for k in links if k.find("collision/geometry/mesh") is not None
    }
    assert want and want <= got


@pytest.mark.skipif(
    not any(DATA.glob("*/meshes/**/*.stl")), reason="meshes are not installed"
)
def test_meshes_that_pybullet_finds_itself_are_still_found(tmp_path):
    """The temporary copy must not cut the file off from its own folders."""
    p = _pybullet()
    from ManipulaPy.urdf._pybullet import load_urdf

    source = (DATA / "universal_robots/meshes/ur5/collision/wrist3.stl").read_bytes()
    names = [
        "package://ur_description/meshes/ur5/collision/wrist3.stl",
        "../meshes/part.stl",  # beside the folder of the file
        "local.stl",
        "package://my_robot/part.stl",  # a folder without package.xml
    ]
    (tmp_path / "ur_description").mkdir()
    (tmp_path / "ur_description/package.xml").write_text(
        "<package><name>ur_description</name></package>"
    )
    for file in [
        "ur_description/meshes/ur5/collision/wrist3.stl",
        "meshes/part.stl",
        "urdf/local.stl",
        "my_robot/part.stl",
    ]:
        (tmp_path / file).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / file).write_bytes(source)
    client = p.connect(p.DIRECT)
    try:
        for name in names:
            path = tmp_path / "urdf/robot.urdf"
            path.write_text(
                f'<robot name="r"><link name="a">{_inertial()}<collision><geometry>'
                f'<mesh filename="{names[0]}"/></geometry></collision><collision>'
                f'<geometry><mesh filename="{name}"/></geometry></collision></link>'
                "</robot>"
            )
            body = load_urdf(p, path)
            assert len(p.getCollisionShapeData(body, -1)) == 2, name
    finally:
        p.disconnect(client)


def test_pybullet_limits_need_no_ros_package():
    _pybullet()
    robot = URDFToSerialManipulator(
        DATA / "universal_robots/ur5e/ur5e.urdf", use_pybullet_limits=True
    )
    want = URDF.load(DATA / "universal_robots/ur5e/ur5e.urdf").joint_limits
    np.testing.assert_allclose(robot.robot_data["joint_limits"], want)
