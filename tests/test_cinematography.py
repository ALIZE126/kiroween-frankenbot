"""Audience cameras keep the physical event in frame without changing the world."""
import mujoco
import numpy as np
import pytest

from frankenbot.simulation import cinematography


@pytest.fixture
def scene():
    model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <camera name="overview" pos="7 -8 9"/>
      <body name="chassis" pos="0 0 .12"><joint name="x" type="slide" axis="1 0 0"/>
      <joint name="y" type="slide" axis="0 1 0"/><geom type="box" size=".18 .18 .1"/></body>
    </worldbody></mujoco>''')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def _move(model, data, xy):
    data.qpos[:2] = xy
    mujoco.mj_forward(model, data)


def _inside_frame(model, data, camera, points):
    """Project event landmarks using MuJoCo's actual perspective camera."""
    scene = mujoco.MjvScene(model, maxgeom=100)
    mujoco.mjv_updateScene(model, data, mujoco.MjvOption(), None, camera,
                          mujoco.mjtCatBit.mjCAT_ALL, scene)
    eye = scene.camera[0]
    forward, up = np.asarray(eye.forward), np.asarray(eye.up)
    right = np.cross(forward, up)
    delta = np.asarray(points) - eye.pos
    depth = delta @ forward
    vertical = (delta @ up) / depth
    horizontal = (delta @ right) / depth
    half_height = eye.frustum_top / eye.frustum_near
    assert np.all(depth > 0)
    assert np.max(np.abs(vertical)) < .94 * half_height
    assert np.max(np.abs(horizontal)) < .94 * half_height * 16 / 9


@pytest.mark.parametrize('robot', [(0., 0.), (-.5, 2.4), (-1.15, 2.9), (-2.2, 2.9)])
def test_auto_shows_robot_and_whole_falling_crate_path(scene, robot):
    model, data = scene
    _move(model, data, robot)
    before = data.qpos.copy()
    camera = cinematography.camera_for(model, data)
    assert isinstance(camera, mujoco.MjvCamera)
    assert camera.azimuth == 180
    assert -55 <= camera.elevation <= -40
    assert camera.distance < 5.0
    _inside_frame(model, data, camera, [(*robot, .12), (*robot, .85),
                                      (-1.8, 2.0, .95), (-1.8, 3.8, .95),
                                      (-1.8, 2.54, .2), (-1.8, 3.26, .2)])
    np.testing.assert_array_equal(data.qpos, before)


def test_auto_tracks_a_target_outside_the_rack(scene):
    model, data = scene
    _move(model, data, (2.0, -2.0))
    camera = cinematography.camera_for(model, data, focus=(2.5, -2.3))
    assert camera.distance <= 3.6
    _inside_frame(model, data, camera, [(2., -2., .12), (2.5, -2.3, .022)])


def test_grip_is_close_and_follows_robot(scene):
    model, data = scene
    _move(model, data, (-2.2, 2.9))
    camera = cinematography.camera_for(model, data, mode='grip', focus=(-2.6, 2.9))
    assert camera.distance <= 2.1
    _inside_frame(model, data, camera, [(-2.2, 2.9, .12), (-2.6, 2.9, .022), (-2.2, 2.9, .85)])


@pytest.mark.parametrize('mode', ['arena', 'overview'])
def test_arena_retains_the_authored_whole_room_camera(scene, mode):
    assert cinematography.camera_for(*scene, mode=mode) == 'overview'


def test_invalid_mode_fails_clearly(scene):
    with pytest.raises(ValueError, match='camera mode'):
        cinematography.camera_for(*scene, mode='unknown')


@pytest.mark.parametrize('focus', [(float('nan'), 1.), (1.,), (1., 2., 3., 4.)])
def test_invalid_focus_rejected_before_rendering(scene, focus):
    with pytest.raises(ValueError, match='finite world xy or xyz'):
        cinematography.camera_for(*scene, focus=focus)


def test_annotations_label_only_caller_supplied_positions(scene):
    model, data = scene
    view = mujoco.MjvScene(model, maxgeom=10)
    before = data.qpos.copy()
    annotations = [('green target', (-2.6, 2.9, .022), (.15, 1., .25, 1.)),
                   ('c02 fragile', (-1.8, 3.26, .2), (1., .35, .2, 1.))]
    assert cinematography.annotate_scene(view, annotations) == 2
    assert view.ngeom == 2
    assert [view.geoms[i].label for i in range(2)] == ['green target', 'c02 fragile']
    np.testing.assert_allclose(view.geoms[0].pos, [-2.6, 2.9, .142], atol=1e-6)
    np.testing.assert_array_equal(data.qpos, before)


def test_annotations_respect_scene_capacity(scene):
    model, _ = scene
    view = mujoco.MjvScene(model, maxgeom=1)
    annotations = [('green', (1., 2., .022), (0., 1., 0., 1.))] * 2
    assert cinematography.annotate_scene(view, annotations) == 1
    assert view.ngeom == 1
