#!/usr/bin/env python3
"""
Metric depth of Vision.capture_image / detect_obstacles, against real PyBullet.

PyBullet's depth buffer is non-linear, so these tests check absolute distances
along the optical axis rather than ordering or shapes.
"""

from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest

from ManipulaPy import vision as vision_module
from ManipulaPy.vision import Vision

pb = vision_module.pb

# conftest.py installs a stand-in module when pybullet is not installed.
pytestmark = pytest.mark.skipif(
    not isinstance(getattr(pb, "__file__", None), str),
    reason="requires real pybullet",
)

CAMERA_X = -1.0  # world x of the camera [m]; it looks along +x
HALF_THICKNESS = 0.01  # plate half extent along the optical axis [m]


@pytest.fixture
def scene(monkeypatch):
    """A private DIRECT world that capture_image renders from."""
    client = pb.connect(pb.DIRECT)
    # capture_image passes no physicsClientId; keep it off other tests' clients.
    monkeypatch.setattr(
        pb, "getCameraImage", partial(pb.getCameraImage, physicsClientId=client)
    )
    yield client
    pb.disconnect(client)


def _add_plate(client, distance, half_width=0.2):
    """Plate whose near face is `distance` metres along the optical axis."""
    shape = pb.createVisualShape(
        pb.GEOM_BOX,
        halfExtents=[HALF_THICKNESS, half_width, half_width],
        physicsClientId=client,
    )
    pb.createMultiBody(
        baseVisualShapeIndex=shape,
        basePosition=[CAMERA_X + distance + HALF_THICKNESS, 0, 0.5],
        physicsClientId=client,
    )


def _vision(near=0.1, far=5.0):
    return Vision(
        camera_configs=[
            {
                "translation": [CAMERA_X, 0, 0.5],
                "near": near,
                "far": far,
                "intrinsic_matrix": np.array(
                    [[500, 0, 320], [0, 500, 240], [0, 0, 1]], dtype=np.float32
                ),
            }
        ],
        show_plot=False,
    )


def _detect_everything(vision):
    """Replace YOLO with one box covering the whole frame."""
    box = SimpleNamespace(xyxy=[np.array([0, 0, 640, 480])])
    vision.yolo_model = lambda image, conf=0.3: [SimpleNamespace(boxes=[box])]


@pytest.mark.parametrize("distance", [1.0, 2.0, 3.0])
def test_capture_image_depth_is_metric(scene, distance):
    _add_plate(scene, distance)

    _, depth = _vision().capture_image()

    assert depth.dtype == np.float32
    np.testing.assert_allclose(depth[220:260, 300:340], distance, atol=1e-3)


@pytest.mark.parametrize("near, far", [(0.1, 5.0), (0.01, 100.0), (0.1, 2.0)])
def test_capture_image_background_reads_far(scene, near, far):
    _, depth = _vision(near, far).capture_image()

    np.testing.assert_array_equal(depth, np.float32(far))


@pytest.mark.parametrize(
    "far, threshold", [(5.0, 5.0), (5.0, 10.0), (2.0, 5.0), (2.1, np.inf)]
)
def test_background_is_never_an_obstacle(scene, far, threshold):
    vision = _vision(far=far)
    _detect_everything(vision)
    rgb, depth = vision.capture_image()

    positions, orientations = vision.detect_obstacles(
        depth, rgb, depth_threshold=threshold
    )

    assert positions.shape == (0, 3)
    assert orientations.shape == (0,)


def test_object_in_front_of_background_is_detected_at_its_depth(scene):
    # The plate fills only a small part of the box, so the median must not be
    # taken over the background pixels.
    _add_plate(scene, 2.0)
    vision = _vision()
    _detect_everything(vision)
    rgb, depth = vision.capture_image()

    positions, _ = vision.detect_obstacles(depth, rgb)

    assert positions.shape == (1, 3)
    assert positions[0, 2] == pytest.approx(2.0, abs=1e-3)


@pytest.mark.parametrize("far", ["missing", None, np.inf, np.nan, 0.0])
def test_camera_without_usable_far_keeps_every_depth(far):
    vision = _vision()
    if far == "missing":
        del vision.cameras[0]["far"]
    else:
        vision.cameras[0]["far"] = far
    _detect_everything(vision)
    depth = np.full((480, 640), 7.0, dtype=np.float32)
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)

    positions, _ = vision.detect_obstacles(depth, rgb, depth_threshold=10.0)

    assert positions[0, 2] == pytest.approx(7.0)


@pytest.mark.parametrize("distance", [4.9, 5.1, 7.0])
def test_supplied_depth_beyond_far_is_kept(distance):
    """``far`` is a rendering setting; a real sensor can see past it."""
    vision = _vision(far=5.0)
    _detect_everything(vision)
    depth = np.full((480, 640), distance, dtype=np.float32)
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)

    positions, _ = vision.detect_obstacles(depth, rgb, depth_threshold=10.0)

    assert positions[0, 2] == pytest.approx(distance)


@pytest.mark.parametrize("invalid", [np.inf, np.nan, 0.0])
def test_invalid_readings_do_not_hide_an_obstacle(invalid):
    vision = _vision()
    _detect_everything(vision)
    depth = np.full((480, 640), invalid, dtype=np.float32)
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    assert vision.detect_obstacles(depth, rgb, depth_threshold=np.inf)[0].size == 0

    depth[:, :160] = 2.0  # a quarter of the box
    positions, _ = vision.detect_obstacles(depth, rgb, depth_threshold=10.0)

    assert positions[0, 2] == pytest.approx(2.0)
