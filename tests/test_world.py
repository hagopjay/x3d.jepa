"""Fast checks for the Crossing world (no training). Run: python3 -I tests/test_world.py
Each test must pass before any number from poc/crossing is trusted."""
import os, sys, tempfile
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "poc", "crossing"))
import x3d_jepa_poc as P  # noqa: E402

SCENE = os.path.join(ROOT, "poc", "crossing", "crossing.x3d")


def test_loader_reads_the_scene():
    s = P.load_x3d(SCENE)
    assert {b[0] for b in s["boxes"]} == {"Wall_L", "Wall_R", "Occluder_01"}
    assert s["clocks"]["PedClock"] == 2.0


def test_loader_rejects_outside_subset():
    for body in ('<Group DEF="G"/>',
                 '<Transform DEF="A" rotation="0 1 0 1"/><Transform DEF="Agent_Start"/>',
                 '<Transform DEF="A"/><Transform DEF="A"/>'):
        with tempfile.NamedTemporaryFile("w", suffix=".x3d", delete=False) as f:
            f.write(f"<X3D><Scene>{body}</Scene></X3D>")
        try:
            P.load_x3d(f.name)
        except ValueError:
            continue
        raise AssertionError(f"accepted: {body}")


def test_determinism():
    s = P.load_x3d(SCENE)
    a, b = P.make_groups(s, 15, 3, True), P.make_groups(s, 15, 3, True)
    assert all(np.array_equal(x["fut"][k], y["fut"][k]) for x, y in zip(a, b) for k in range(P.NA))


def test_counterfactual_branches_share_history():
    s = P.load_x3d(SCENE)
    for g in P.make_groups(s, 30, 4, True):
        assert len(g["fut"]) == P.NA and g["prog"][0] >= g["prog"][1] >= g["prog"][2]


def test_timesensor_laws():
    """Mirrors X3D.Time.elapsed_mono and X3D.Time.frac_le_one / frac_pos from the Lean x3d-spec."""
    ts = P.TimeSensor(2.0); last = -1.0
    for _ in range(100):
        f = ts.tick(0.15)
        assert 0.0 < f <= 1.0 and ts.elapsed > last
        last = ts.elapsed


def test_x3d_is_load_bearing():
    m = P.mutation_test(SCENE, 120)
    assert m["occluder_deleted"]["hidden_frac_active"] == 0.0
    assert m["original"]["hidden_frac_active"] > 0.05
    assert len({v["obs_hash"] for v in m.values()}) == 3


def test_voe_clips_differ():
    s = P.load_x3d(SCENE)
    for c in P.voe_clips(s, 12, 5):
        assert np.abs(c["ok"] - c["bad"]).sum() > 0, c["kind"]


def test_estimated_slots_tracker():
    """Perfect masks keep identity; merged and missed masks lose it, most in crowds."""
    import estimated_slots as E
    s = P.load_x3d(SCENE)
    acc = {}
    for real in (False, True):
        E.REAL = real
        gs = [g for g in E.make_groups2(s, 80, 11, "tracker_real" if real else "tracker") if g["vis"]]
        acc[real] = sum(bool(g["id_ok"]) for g in gs) / len(gs)
    E.REAL = False
    assert acc[False] > 0.95 and acc[True] < acc[False], acc


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print("ok  ", name)
            except Exception as e:  # noqa: BLE001
                fails += 1; print("FAIL", name, repr(e))
    sys.exit(1 if fails else 0)
