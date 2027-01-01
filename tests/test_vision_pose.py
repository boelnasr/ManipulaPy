#!/usr/bin/env python3
"""
What a camera's "translation" and "rotation" mean, checked on real renderings.

They are the camera's pose in the world, with the OpenCV camera frame: +X right
in the image, +Y down, +Z forward.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from ManipulaPy import vision as vision_module
from ManipulaPy.vision import Vision

pb = vision_module.pb
cv2 = vision_module.cv2

# conftest.py installs stand-in modules when pybullet or OpenCV are missing.
pytestmark = pytest.mark.skipif(
    not all(isinstance(getattr(m, "__file__", None), str) for m in (pb, cv2)),
    reason="requires real pybullet and OpenCV",
)

RED, GREEN, BLUE = (1, 0, 0), (0, 1, 0), (0, 0, 1)


@pytest.fixture
def client():
    """A private DIRECT world."""
    client = pb.connect(pb.DIRECT)
    yield client
    pb.disconnect(client)


def _rotation(rpy_deg):
    """Rz(yaw) Ry(pitch) Rx(roll), written out independently of the library."""
    r, p, y = np.radians(rpy_deg)
    rx = [[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]]
    ry = [[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]]
    rz = [[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]]
    return np.array(rz) @ ry @ rx


def _add_ball(client, position, color=RED, radius=0.04):
    shape = pb.createVisualShape(
        pb.GEOM_SPHERE,
        radius=radius,
        rgbaColor=[*color, 1],
        physicsClientId=client,
    )
    pb.createMultiBody(
        baseVisualShapeIndex=shape, basePosition=position, physicsClientId=client
    )


def _mask(rgb, color):
    """Pixels whose hue is the given primary colour, shaded or not."""
    channel = color.index(1)
    others = np.delete(rgb.astype(int), channel, axis=2).max(axis=2)
    return rgb[:, :, channel].astype(int) > others + 40


def _centroid(rgb, color=RED):
    """Centre (u, v) in pixels of the area of one colour, on the pixel grid."""
    rows, cols = np.nonzero(_mask(rgb, color))
    assert rows.size, f"nothing of colour {color} in the picture"
    return np.array([cols.mean() + 0.5, rows.mean() + 0.5])


def _predicted_pixel(camera, point):
    """Pixel of a world point according to the extrinsic and intrinsic matrices."""
    p = np.linalg.inv(camera["extrinsic_matrix"]) @ np.append(point, 1.0)
    uvw = camera["intrinsic_matrix"] @ p[:3]
    return uvw[:2] / uvw[2]


def _vision(client, **config):
    return Vision(camera_configs=[config], physics_client=client, show_plot=False)


def test_camera_moved_after_construction(client):
    """Editing the stored pose moves the camera and keeps the matrix in step."""
    point = [1.0, 0.2, 0.0]
    _add_ball(client, point)
    vision = _vision(client, translation=[0, 0, 2], rotation=[180, 0, 0])
    camera = vision.cameras[0]
    camera["translation"] = [1.1, 0.0, 1.5]
    camera["rotation"] = [180, 0, 30]

    rgb, _ = vision.capture_image()

    np.testing.assert_allclose(camera["extrinsic_matrix"][:3, 3], [1.1, 0.0, 1.5])
    np.testing.assert_allclose(_centroid(rgb), _predicted_pixel(camera, point), atol=1)


@pytest.mark.parametrize("without", [{}, {"rotation": None}])
def test_stored_camera_without_rotation_looks_at_the_default_point(client, without):
    _add_ball(client, [0.0, 0.0, 0.5])
    vision = _vision(client, translation=[0, 0, 2], rotation=[0, 0, 0])
    vision.cameras[0] = {
        "translation": [1.2, -0.7, 0.9],
        "fov": 60,
        "near": 0.1,
        "far": 5.0,
        **without,
    }

    rgb, _ = vision.capture_image()

    np.testing.assert_allclose(_centroid(rgb), [320, 240], atol=1)


POSES = [
    ([0.0, 0.0, 0.0], [0, 0, 0]),  # straight up
    ([0.3, -0.2, 2.0], [180, 0, 0]),  # straight down
    ([1.2, -0.7, 0.9], [-115, 20, 55]),
    ([-0.5, 0.8, -0.3], [35, -50, -140]),
    ([0.0, 0.0, 1.0], [-135, 0, -90]),  # documented: 45 degrees down along +x
    ([1.0, 0.0, 0.5], [-90, 0, 90]),  # documented: sideways, towards -x
]


@pytest.mark.parametrize("translation, rotation", POSES)
def test_body_appears_where_the_camera_matrices_predict(client, translation, rotation):
    # Right of and above the image centre, 1.5 m ahead.
    point = translation + _rotation(rotation) @ [0.35, -0.25, 1.5]
    _add_ball(client, point)
    vision = _vision(client, translation=translation, rotation=rotation)

    rgb, depth = vision.capture_image()

    seen = _centroid(rgb)
    np.testing.assert_allclose(
        seen, _predicted_pixel(vision.cameras[0], point), atol=1.0
    )
    assert seen[0] > 320 and seen[1] < 240
    assert depth[int(seen[1]), int(seen[0])] == pytest.approx(1.46, abs=0.005)


@pytest.mark.parametrize(
    "rotation, forward, right, up",
    [
        ([180, 0, 0], [0, 0, -1], [1, 0, 0], [0, 1, 0]),
        ([0, 0, 0], [0, 0, 1], [1, 0, 0], [0, -1, 0]),
        ([-135, 0, -90], [1, 0, -1], [0, -1, 0], [1, 0, 1]),
        ([-90, 0, 90], [-1, 0, 0], [0, 1, 0], [0, 0, 1]),
    ],
)
def test_picture_is_neither_mirrored_nor_upside_down(
    client, rotation, forward, right, up
):
    eye = np.array([0.1, 0.2, 0.3])
    forward, right, up = (np.array(v) / np.linalg.norm(v) for v in (forward, right, up))
    centre = eye + 1.5 * forward
    _add_ball(client, centre, RED)
    _add_ball(client, centre + 0.4 * right, GREEN)
    _add_ball(client, centre + 0.3 * up, BLUE)

    rgb, _ = _vision(client, translation=list(eye), rotation=rotation).capture_image()

    focal = 240 / np.tan(np.radians(30))
    np.testing.assert_allclose(_centroid(rgb, RED), [320, 240], atol=1.0)
    np.testing.assert_allclose(
        _centroid(rgb, GREEN), [320 + focal * 0.4 / 1.5, 240], atol=1.5
    )
    np.testing.assert_allclose(
        _centroid(rgb, BLUE), [320, 240 - focal * 0.3 / 1.5], atol=1.5
    )


@pytest.mark.parametrize(
    "translation", [[-1.0, 0.0, 0.5], [0.8, -0.6, 1.4], [0.1, 0.0, 1.2]]
)
def test_without_rotation_the_camera_looks_at_the_same_point_as_before(
    client, translation
):
    balls = {RED: [0.0, 0.0, 0.5], GREEN: [0.2, 0.1, 0.4], BLUE: [-0.1, -0.2, 0.7]}
    for color, position in balls.items():
        _add_ball(client, position, color)
    vision = _vision(client, translation=translation)
    # The view ManipulaPy 1.5.2 rendered for every camera.
    view = pb.computeViewMatrix(
        translation, [0, 0, 0.5], [0, 0, 1], physicsClientId=client
    )
    projection = pb.computeProjectionMatrixFOV(
        60, 640 / 480, 0.1, 5.0, physicsClientId=client
    )
    _, _, rgba, _, _ = pb.getCameraImage(
        640, 480, view, projection, physicsClientId=client
    )
    before = np.array(rgba, dtype=np.uint8).reshape((480, 640, 4))[:, :, :3]

    rgb, _ = vision.capture_image()

    # float32 rounding may move single edge pixels.
    assert np.any(rgb != before, axis=2).sum() <= 20
    for color, position in balls.items():
        np.testing.assert_allclose(
            _centroid(rgb, color),
            _predicted_pixel(vision.cameras[0], position),
            atol=1.5,  # near spheres project to slightly off-centre ellipses
        )
    # What is stored is what is rendered.
    np.testing.assert_allclose(
        _rotation(vision.cameras[0]["rotation"]),
        vision.cameras[0]["extrinsic_matrix"][:3, :3],
        atol=1e-6,
    )


@pytest.mark.parametrize(
    "height, rotation",
    [(2.0, [180, 0, 0]), (-1.0, [0, 0, 0]), (0.5, [180, 0, 0])],
)
def test_on_the_vertical_axis_the_picture_right_is_world_x(client, height, rotation):
    # 0.5 is the looked-at point itself, where the camera looks down.
    ahead = 1.0 if height < 0.5 else -1.0
    _add_ball(client, [0.3, 0.0, height + ahead], GREEN)
    vision = _vision(client, translation=[0.0, 0.0, height])

    rgb, _ = vision.capture_image()

    assert vision.cameras[0]["rotation"] == rotation
    u, v = _centroid(rgb, GREEN)
    assert u > 420
    assert v == pytest.approx(240, abs=1.0)


def test_configuration_without_a_pose_keeps_the_identity_extrinsic():
    vision = Vision(camera_configs=[{"fov": 45}], show_plot=False)

    np.testing.assert_array_equal(vision.cameras[0]["extrinsic_matrix"], np.eye(4))


def test_explicit_zero_rotation_looks_up(client):
    _add_ball(client, [0.0, 0.0, 2.0])
    vision = _vision(client, translation=[0, 0, 0], rotation=[0, 0, 0])

    rgb, _ = vision.capture_image()

    np.testing.assert_allclose(_centroid(rgb), [320, 240], atol=1.0)


def test_default_camera_sees_the_origin(client):
    _add_ball(client, [0.0, 0.0, 0.0])
    vision = Vision(physics_client=client, show_plot=False)

    rgb, depth = vision.capture_image()

    np.testing.assert_allclose(_centroid(rgb), [320, 240], atol=1.0)
    assert depth[240, 320] == pytest.approx(1.96, abs=0.005)


def test_extrinsic_matrix_takes_obstacles_to_the_world(client):
    """The conversion shown for detect_obstacles, whose frame is the camera's."""
    cube = [0.3, -0.2, 0.05]
    shape = pb.createVisualShape(
        pb.GEOM_BOX,
        halfExtents=[0.025] * 3,
        rgbaColor=[*RED, 1],
        physicsClientId=client,
    )
    pb.createMultiBody(
        baseVisualShapeIndex=shape, basePosition=cube, physicsClientId=client
    )
    vision = _vision(client, translation=[0.1, 0, 1.2], rotation=[180, 0, 0])
    rgb, depth = vision.capture_image()
    rows, cols = np.nonzero(_mask(rgb, RED))
    xyxy = np.array([cols.min(), rows.min(), cols.max() + 1, rows.max() + 1])
    result = SimpleNamespace(boxes=[SimpleNamespace(xyxy=[xyxy])])
    vision.yolo_model = lambda image, conf=0.3: [result]

    positions, _ = vision.detect_obstacles(depth, rgb, step=1)
    T = vision.cameras[0]["extrinsic_matrix"]
    world = positions @ T[:3, :3].T + T[:3, 3]

    # Depth is the top face; two pixels of 2.8 mm are the renderer's offset.
    np.testing.assert_allclose(world[0], [0.3, -0.2, 0.075], atol=0.006)


def _add_textured_plate(client, tmp_path, centre, rotation):
    """A random block pattern, so that stereo matching has something to match."""
    rng = np.random.default_rng(0)
    pattern = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
    pattern = cv2.resize(pattern, (512, 512), interpolation=cv2.INTER_NEAREST)
    path = str(tmp_path / "pattern.png")
    cv2.imwrite(path, pattern)
    shape = pb.createVisualShape(
        pb.GEOM_BOX, halfExtents=[0.25, 0.2, 0.005], physicsClientId=client
    )
    quaternion = cv2.Rodrigues(_rotation(rotation))[0].ravel()
    angle = np.linalg.norm(quaternion)
    axis = quaternion / angle if angle else np.array([0.0, 0.0, 1.0])
    body = pb.createMultiBody(
        baseVisualShapeIndex=shape,
        basePosition=centre,
        baseOrientation=pb.getQuaternionFromAxisAngle(axis, angle),
        physicsClientId=client,
    )
    pb.changeVisualShape(
        body,
        -1,
        textureUniqueId=pb.loadTexture(path, physicsClientId=client),
        physicsClientId=client,
    )


@pytest.mark.parametrize(
    "left_rotation, right_rotation",
    [
        ([0, 0, 0], [0, 0, 0]),
        ([180, 0, 0], [180, 0, 0]),
        ([-115, 20, 55], [-115, 20, 55]),
        ([180, 0, 0], [177, 4, 2]),  # the right camera is turned against the left
    ],
)
def test_rendered_stereo_pair_gives_depth_and_position(
    client, tmp_path, left_rotation, right_rotation
):
    R_l, R_r = _rotation(left_rotation), _rotation(right_rotation)
    t_l = np.array([0.2, -0.1, 1.3])
    t_r = t_l + R_l @ [0.1, 0.0, 0.0]  # 10 cm to the left camera's right
    # Plate facing the left camera, its front 1.2 m ahead and off the axis.
    front = t_l + R_l @ [0.1, -0.05, 1.2]
    _add_textured_plate(client, tmp_path, front + R_l[:, 2] * 0.005, left_rotation)

    K = np.array([[415.69, 0, 320], [0, 415.69, 240], [0, 0, 1]])
    left, right = (
        {
            "translation": list(t),
            "rotation": r,
            "intrinsic_matrix": K,
            "distortion_coeffs": np.zeros(5),
        }
        for t, r in ((t_l, left_rotation), (t_r, right_rotation))
    )
    vision = Vision(
        camera_configs=[left, right],
        stereo_configs=(left, right),
        physics_client=client,
        show_plot=False,
    )
    vision.compute_stereo_rectification_maps()
    (left_rgb, depth), (right_rgb, _) = (vision.capture_image(i) for i in (0, 1))
    rectified = vision.rectify_stereo_images(left_rgb, right_rgb)
    disparity = vision.compute_disparity(*rectified)
    # Matching spreads the plate's disparity over the blank background.
    depth = cv2.remap(depth, vision.left_map_x, vision.left_map_y, cv2.INTER_NEAREST)
    disparity[depth >= 5.0] = 0
    cloud = vision.disparity_to_pointcloud(disparity)

    # The cloud is in the rectified left camera frame; R1 leads back from it.
    R1 = cv2.stereoRectify(
        K,
        np.zeros(5),
        K,
        np.zeros(5),
        (640, 480),
        R_r.T @ R_l,
        (R_r.T @ (t_l - t_r)).reshape(3, 1),
        flags=cv2.CALIB_ZERO_DISPARITY,
        alpha=0,
    )[0]
    if left_rotation == right_rotation:  # documented: no turn to undo
        np.testing.assert_allclose(R1, np.eye(3), atol=1e-6)
    world = cloud @ R1 @ R_l.T + t_l

    assert len(cloud) > 15000  # the plate covers about 24000 pixels
    off_plane = np.abs((world - front) @ R_l[:, 2])
    # One pixel of disparity is 35 mm here; edges are rendered on whole pixels.
    assert np.median(off_plane) < 0.015  # m
    assert np.percentile(off_plane, 90) < 0.025
    on_plate = world[off_plane < 0.02]
    extent = (on_plate - front) @ R_l[:, :2]  # along the plate's two edges
    middle = (np.percentile(extent, 99, axis=0) + np.percentile(extent, 1, axis=0)) / 2
    np.testing.assert_allclose(middle, [0, 0], atol=0.015)
