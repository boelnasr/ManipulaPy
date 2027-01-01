#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""``URDF.show`` and ``URDF.animate`` draw with trimesh only.

The PyBullet side is a stub, so no message may offer it, or another call that
ends in the same code, as a way to see the robot.
"""

import pytest

from ManipulaPy.urdf.visualization import pybullet_viz


@pytest.mark.parametrize("name", ["show_pybullet", "animate_pybullet"])
def test_pybullet_stub_says_it_is_not_implemented(monkeypatch, name) -> None:
    monkeypatch.setattr(pybullet_viz, "PYBULLET_AVAILABLE", True)
    draw = getattr(pybullet_viz, name)

    with pytest.raises(NotImplementedError) as error:
        draw(None, None)

    message = str(error.value)
    assert "not implemented" in message
    assert "pyglet<2" in message
    # URDFToSerialManipulator has no viewer of its own.
    assert "URDFToSerialManipulator" not in message
