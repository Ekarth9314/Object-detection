import math

import pytest

from visionguard.alerts import AlertManager
from visionguard.geometry import Camera, bearing_to_clock, bearing_to_side, calibrate_focal, is_truncated
from visionguard.modes import AssistMode, DriverMode, SafetyMode
from visionguard.modes.base import fmt_m
from visionguard.modes.safety import point_in_polygon
from visionguard.tracking import MotionTracker, time_to_collision
from visionguard.types import Alert, Detection

# ---------------------------------------------------------------- geometry


def test_fov_focal_length():
    cam = Camera.from_fov(1280, hfov_deg=90)
    assert cam.focal_px == pytest.approx(640)


def test_distance_round_trip():
    cam = Camera(focal_px=700, ref_width=1280)
    # A 1.7 m person 3.5 m away is 1.7*700/3.5 = 340 px tall.
    assert cam.distance_m(1.7, 340, 1280) == pytest.approx(3.5)


def test_focal_scales_with_resolution():
    cam = Camera(focal_px=700, ref_width=1280)
    # Same scene at half resolution: box is half as tall, focal is half as long.
    assert cam.distance_m(1.7, 170, 640) == pytest.approx(3.5)


def test_calibrate_then_measure():
    f = calibrate_focal(pixel_height=400, known_distance_m=2.0, real_height_m=1.7)
    cam = Camera(focal_px=f, ref_width=1280)
    assert cam.distance_m(1.7, 400, 1280) == pytest.approx(2.0)
    with pytest.raises(ValueError):
        calibrate_focal(0, 2, 1.7)


def test_bearing_side_and_clock():
    cam = Camera(focal_px=640, ref_width=1280)
    assert cam.bearing_deg(640, 1280) == pytest.approx(0)
    assert cam.bearing_deg(1280, 1280) == pytest.approx(45)
    assert bearing_to_side(-30) == "left"
    assert bearing_to_side(5) == "ahead"
    assert bearing_to_side(30) == "right"
    assert bearing_to_clock(0) == 12
    assert bearing_to_clock(30) == 1
    assert bearing_to_clock(-60) == 10


def test_truncation():
    assert is_truncated(0, 300, 720)
    assert is_truncated(100, 719, 720)
    assert not is_truncated(100, 600, 720)


# ---------------------------------------------------------------- tracking


def test_approach_speed_and_ttc():
    mt = MotionTracker(alpha=1.0)  # no smoothing, exact slope
    speed = None
    for i in range(10):
        t = i * 0.1
        _, speed = mt.update(1, t, 10 - 2 * t)  # approaching at 2 m/s
    assert speed == pytest.approx(-2.0, abs=1e-6)
    assert time_to_collision(4.0, speed) == pytest.approx(2.0)
    assert time_to_collision(4.0, 0.5) is None  # moving away
    assert time_to_collision(4.0, None) is None


def test_speed_needs_enough_history():
    mt = MotionTracker()
    _, speed = mt.update(1, 0.0, 5.0)
    assert speed is None


def test_prune_forgets_old_tracks():
    mt = MotionTracker(forget_s=1.0)
    mt.update(1, 0.0, 5.0)
    mt.prune(5.0)
    assert not mt._tracks


# ---------------------------------------------------------------- alerts


def test_alert_cooldown_and_escalation():
    am = AlertManager(cooldown_s=4, danger_cooldown_s=2)
    warn = Alert("warning", "obstacle", "x", key="k")
    assert am.filter([warn], 0) == [warn]
    assert am.filter([warn], 1) == []  # cooling down
    danger = Alert("danger", "obstacle", "x", key="k")
    assert am.filter([danger], 1.5) == [danger]  # escalation passes
    assert am.filter([warn], 5.6) == [warn]


# ---------------------------------------------------------------- modes


def det(cls, dist=None, side="ahead", tid=1, **kw):
    return Detection(cls=cls, conf=0.9, box=(100, 100, 200, 400), track_id=tid, distance_m=dist, side=side,
                     bearing_deg={"left": -30, "ahead": 0, "right": 30}[side], **kw)


def test_fmt_m():
    assert fmt_m(0.42) == "40 centimetres"
    assert fmt_m(1.0) == "1 metre"
    assert fmt_m(2.3) == "2.5 metres"
    assert fmt_m(14.4) == "14 metres"


def test_assist_warns_only_nearest_ahead():
    m = AssistMode()
    alerts = m.evaluate([det("person", 2.0, tid=1), det("chair", 1.0, tid=2), det("car", 30, tid=3)], 1280, 720)
    warnings = [a for a in alerts if a.kind != "announce"]
    assert [a.message for a in warnings] == ["Chair ahead, 1 metre."]
    assert warnings[0].level == "danger"
    # The person is announced calmly; the far-away car is not mentioned at all.
    assert [a.message for a in alerts if a.kind == "announce"] == ["Person ahead, 2 metres."]


def test_assist_side_and_approach():
    m = AssistMode()
    alerts = m.evaluate([det("person", 1.0, side="left", speed_mps=-1.5)], 1280, 720)
    kinds = {a.kind for a in alerts}
    assert kinds == {"obstacle", "approaching"}


def test_assist_summary_uses_clock():
    s = AssistMode().summarize([det("person", 2.0, side="right")])
    assert "1 o'clock" in s and "person" in s


def test_point_in_polygon():
    sq = [[0, 0], [1, 0], [1, 1], [0, 1]]
    assert point_in_polygon(0.5, 0.5, sq)
    assert not point_in_polygon(1.5, 0.5, sq)


def test_safety_zone_uses_feet():
    m = SafetyMode(zones=[{"name": "Loading bay", "points": [[0, 0.5], [1, 0.5], [1, 1], [0, 1]]}])
    # box bottom at y=400 of 720 -> 0.56, inside the lower-half zone
    alerts = m.evaluate([det("person")], 1280, 720)
    assert [a.message for a in alerts] == ["Person in Loading bay."]


def test_safety_ppe_and_occupancy():
    m = SafetyMode(max_people=1)
    alerts = m.evaluate([det("person", tid=1), det("person", tid=2), det("NO-Hardhat", tid=3)], 1280, 720)
    assert {a.kind for a in alerts} == {"occupancy", "ppe"}


def test_driver_ttc_levels():
    m = DriverMode()
    a = m.evaluate([det("car", 10, ttc_s=1.5)], 1280, 720)
    assert a[0].kind == "collision" and a[0].level == "danger"
    a = m.evaluate([det("car", 10, ttc_s=3.0)], 1280, 720)
    assert a[0].level == "warning"
    a = m.evaluate([det("car", 5)], 1280, 720)
    assert a[0].kind == "tailgating"
    a = m.evaluate([det("car", 5, side="left")], 1280, 720)
    assert a == []


def test_mode_param_update_casts():
    m = AssistMode()
    m.update_params(alert_distance="3", bogus=1)
    assert m.params["alert_distance"] == 3.0 and "bogus" not in m.params
    assert math.isclose(m.params["side_distance"], 1.5)


def test_safety_groups_people_per_zone():
    m = SafetyMode(zones=[{"name": "Bay", "points": [[0, 0], [1, 0], [1, 1], [0, 1]]}])
    alerts = m.evaluate([det("person", tid=1), det("person", tid=2)], 1280, 720)
    assert [a.message for a in alerts] == ["2 people in Bay."]


# ---------------------------------------------------------------- depth & descriptions
np = pytest.importorskip("numpy")


def test_box_depth_ignores_background():
    from visionguard.depth import box_depth

    depth = np.full((100, 100), 9.0, dtype=np.float32)  # far background
    depth[20:80, 30:70] = 2.0  # object at 2 m
    # Box is a bit larger than the object, so its edges include background.
    assert box_depth(depth, (25, 15, 75, 85)) == pytest.approx(2.0)
    assert box_depth(depth, (0, 0, 1, 1)) is None  # too small


def test_describe_filters_and_orders_by_distance():
    from types import SimpleNamespace

    from visionguard.describe import describe, filter_items

    names = {0: "chair", 1: "floor", 2: "stop sign"}
    boxes = SimpleNamespace(
        cls=np.array([0, 1, 2, 0]),
        conf=np.array([0.9, 0.95, 0.8, 0.2]),  # last chair is low confidence
        xyxy=np.array([[600, 300, 700, 500], [0, 400, 1280, 720], [100, 100, 160, 160], [10, 10, 60, 60]]),
    )
    items = filter_items(names, boxes, (720, 1280))
    assert [i["label"] for i in items] == ["chair", "stop sign"]  # floor and weak chair dropped

    depth = np.full((720, 1280), 6.0, dtype=np.float32)
    depth[300:500, 600:700] = 1.5
    cam = Camera(focal_px=640, ref_width=1280)
    text, _ = describe(items, 1280, cam, depth)
    assert text.startswith("I see a chair at 12 o'clock, 1.5 metres; a stop sign at 11 o'clock, 6 metres")


def test_assist_announces_new_objects_once():
    m = AssistMode()
    am = AlertManager()
    dets = [det("chair", 3.0, side="left", tid=7)]
    first = am.filter(m.evaluate(dets, 1280, 720), now=0)
    assert [a.message for a in first] == ["Chair on your left, 3 metres."]
    assert first[0].level == "info" and first[0].speak
    assert am.filter(m.evaluate(dets, 1280, 720), now=10) == []  # still within the 20 s cooldown
    assert len(am.filter(m.evaluate(dets, 1280, 720), now=21)) == 1


def test_search_ranking_and_labels():
    from visionguard.search import Track, VideoIndex, match_label, rank_tracks

    q = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    same = np.array([0.9, 0.436, 0.0], dtype=np.float32)  # cos 0.9
    other = np.array([0.5, 0.866, 0.0], dtype=np.float32)  # cos 0.5
    tracks = {
        1: Track(1, "person", 2.0, 8.0, embs=[same, other]),
        2: Track(2, "person", 5.0, 9.0, embs=[other]),
        3: Track(3, "car", 1.0, 3.0, embs=[same]),  # wrong type: excluded
    }
    res = rank_tracks(VideoIndex(10, 25, 4, tracks), q, "person")
    assert [r["track_id"] for r in res] == [1, 2]
    assert res[0]["match"] == "possible"  # mean of top embeddings (0.9, 0.5) = 0.7
    assert res[1]["match"] == "weak"
    assert match_label(0.85) == "strong"
    assert match_label(0.85, z=1.0) == "possible"  # doesn't stand out in a busy scene
