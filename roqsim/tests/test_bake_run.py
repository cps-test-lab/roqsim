# Copyright (C) 2026 Frederik Pasch
#
# SPDX-License-Identifier: Apache-2.0
"""``roqsim bake``: its errors say what to do (no Blender, an old one, a GPU type that is not there, a
bake over ``max_mb``), the pipeline from Blender's passes to the stored bake works against a stand-in
for Blender, and -- where Blender is installed -- a small world bakes on the CPU and loads baked."""

from __future__ import annotations

import json
import re
import shutil
import stat
import sys
from pathlib import Path

import numpy as np
import pytest
from test_bake_compose import write_world

from roqsim.bake import run
from roqsim.bake.run import BakeRunError, find_blender
from roqsim.config import load_config
from roqsim.engine import Engine

#: A stand-in for Blender: answers --version, and run as a bake writes what blender_bake.py writes --
#: a grid layout, passes of the given light with noise and each entity's done.json -- or exits with
#: the given code, or (``FAKE_BLENDER_STOP_AFTER=k``) stops after k entities and exits 0, as Blender
#: does without ``--python-exit-code`` when the script raises. ``FAKE_BLENDER_CALLS=file`` appends
#: the entities each bake process is given to *file*, one line per process.
#: ``FAKE_BLENDER_FAIL=a,b`` says it cannot bake those (``<e>.failed.json``) and goes on.
FAKE = r"""#!{python}
import json, math, os, sys
from pathlib import Path
import numpy as np
args = sys.argv[1:]
if "--version" in args:
    print("Blender {version}")
    sys.exit(0)
code = int(os.environ.get("FAKE_BLENDER_EXIT", "0"))
if code:
    print(os.environ.get("FAKE_BLENDER_SAY", "roqsim-bake: failed"))
    sys.exit(code)
opts = dict(zip(args[args.index("--") + 1 :][0::2], args[args.index("--") + 1 :][1::2]))
work, out = Path(opts["--work"]), Path(opts["--out"])
out.mkdir(parents=True, exist_ok=True)
man = json.loads((work / "manifest.json").read_text())
rng = np.random.default_rng(0)
noise = float(os.environ.get("FAKE_BLENDER_NOISE", "0"))
if os.environ.get("FAKE_BLENDER_CALLS"):
    with open(os.environ["FAKE_BLENDER_CALLS"], "a") as f:
        f.write(opts["--entities"] + "\n")
stop_after = int(os.environ.get("FAKE_BLENDER_STOP_AFTER", "-1"))
for k, e in enumerate(opts["--entities"].split(",")):
    if k == stop_after:
        print("Traceback (most recent call last):\nRuntimeError: fake fault")
        sys.exit(0)  # as Blender does without --python-exit-code
    if e in os.environ.get("FAKE_BLENDER_FAIL", "").split(","):
        (out / f"{{e}}.failed.json").write_text(json.dumps({{"reason": f"RuntimeError: {{e}} will not bake"}}))
        print(f"roqsim-bake: cannot bake {{e}}: RuntimeError: {{e}} will not bake")
        continue
    spec = man["entities"][e]
    s, n = spec["size"], spec["triangles"]
    g = math.ceil(math.sqrt(n))
    cell = 1.0 / g
    base = np.array([[0.15, 0.15], [0.85, 0.15], [0.15, 0.85]]) * cell
    i = np.arange(n)
    uv = (np.stack([(i % g) * cell, (i // g) * cell], 1)[:, None] + base[None]).astype(np.float32)
    np.save(out / f"{{e}}.uv2.npy", uv)
    sides = ["", "_back"] if spec["two_sided"] else [""]
    for side in sides:
        light = np.full((s, s, 3), 2.0, np.float32) + noise * rng.random((s, s, 3), np.float32)
        np.save(out / f"{{e}}.light{{side}}.npy", light.astype(np.float16))
        np.save(out / f"{{e}}.direct{{side}}.npy", (light * 0.6).astype(np.float16))
        np.save(out / f"{{e}}.ao{{side}}.npy", np.ones((s, s, 3), np.float16))
        nrm = np.zeros((s, s, 3), np.float16)
        nrm[..., 0] = 1.0
        nrm[..., 2] = 0.5
        np.save(out / f"{{e}}.normal{{side}}.npy", nrm)
    done = {{"size": s, "uv_s": 0.0, "bake_s": {{}}, "device": opts["--device"], "blender": "4.2.0"}}
    (out / f"{{e}}.done.json").write_text(json.dumps(done))
    print(f"roqsim-bake: baked {{e}}")
"""


@pytest.fixture(autouse=True)
def _cache(tmp_path, monkeypatch):
    """A bake without --work keeps its passes in the user's cache: here, the test's own."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))


#: The island arithmetic the bake script loads from beside itself (a copy of the script needs it).
_ISLANDS = Path(run.blender_script()).with_name("islands.py")


@pytest.fixture
def fake_blender(tmp_path):
    def make(version="4.2.0"):
        path = tmp_path / "bin" / "blender"
        path.parent.mkdir(exist_ok=True)
        path.write_text(FAKE.format(python=sys.executable, version=version))
        path.chmod(path.stat().st_mode | stat.S_IEXEC)
        return str(path)

    return make


def _plugin(world):
    from roqsim.plugins.baked_lighting import BAKING, BakedLightingPlugin

    engine = Engine(load_config(str(world)), preview=True)
    engine.ctx.blackboard.set(BAKING, True)
    engine.setup()
    plugin = next(p for p in engine.plugins if isinstance(p, BakedLightingPlugin))
    return engine, plugin


def test_no_blender_says_where_to_get_it(monkeypatch, tmp_path):
    monkeypatch.delenv("BLENDER", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(BakeRunError, match=r"blender\.org.*--blender PATH"):
        find_blender()


def test_an_old_blender_is_refused(fake_blender):
    with pytest.raises(BakeRunError, match="needs 4.2 or later"):
        find_blender(fake_blender("3.6.5"))


def test_a_gpu_type_that_is_not_there_names_the_cpu(fake_blender, tmp_path, monkeypatch):
    world = write_world(tmp_path)
    engine, plugin = _plugin(world)
    monkeypatch.setenv("FAKE_BLENDER_EXIT", "3")
    monkeypatch.setenv(
        "FAKE_BLENDER_SAY", "roqsim-bake: no OPTIX device found; --device cpu bakes on the CPU"
    )
    try:
        with pytest.raises(BakeRunError, match="--device cpu"):
            run.bake(plugin, device="optix", blender=fake_blender())
    finally:
        engine.shutdown()


def test_the_passes_become_a_bake_the_world_loads(fake_blender, tmp_path):
    world = write_world(tmp_path)
    engine, plugin = _plugin(world)
    try:
        summary = run.bake(plugin, blender=fake_blender(), jobs=2)
    finally:
        engine.shutdown()
    assert summary["path"] == str(tmp_path / "room.bake") and summary["jobs"] == 2
    meta = json.loads((tmp_path / "room.bake" / "bake.json").read_text())
    assert (
        meta["blender"] == "4.2.0"
        and meta["device"] == "cpu"
        and set(meta["entities"]) == {"floor", "shell", "P"}
    )
    # The light is 2 everywhere: the exposure puts the shell's at SHELL_P95.
    assert meta["exposure"] == pytest.approx(0.55 / 2.0, rel=0.02)
    engine = Engine(load_config(str(world)), preview=True)
    engine.setup()
    try:
        assert [c["code"] for c in engine.ctx.conditions] == ["bake_used"]
    finally:
        engine.shutdown()


def test_a_rebake_reuses_the_layout_of_what_did_not_change(fake_blender, tmp_path):
    world = write_world(tmp_path)
    for _ in range(2):
        engine, plugin = _plugin(world)
        try:
            summary = run.bake(plugin, blender=fake_blender())
        finally:
            engine.shutdown()
    assert sorted(summary["uv_reused"]) == ["P", "floor", "shell"]


def test_a_shell_layout_is_not_reused_across_a_change_of_shrink_unseen(fake_blender, tmp_path):
    """The shell's layout shrank its unseen faces, or did not: laid out afresh when that changes."""
    for shrink in (True, False):
        world = write_world(tmp_path, shrink_unseen=shrink)
        engine, plugin = _plugin(world)
        try:
            summary = run.bake(plugin, blender=fake_blender())
        finally:
            engine.shutdown()
    assert sorted(summary["uv_reused"]) == ["P", "floor"]


def test_a_layout_made_before_texels_were_kept_apart_is_not_reused(fake_blender, tmp_path):
    """Its faces may share texels; laid out afresh, and the bake it belongs to is stale."""
    from roqsim.bake import fingerprint as fp

    world = write_world(tmp_path)
    engine, plugin = _plugin(world)
    try:
        run.bake(plugin, blender=fake_blender())
    finally:
        engine.shutdown()
    path = tmp_path / "room.bake" / "bake.json"
    meta = json.loads(path.read_text())
    for record in (meta["settings"], meta["fingerprint"]["settings"]):
        del record["layout"]  # as a bake made before the layout was recorded
    path.write_text(json.dumps(meta))
    engine, plugin = _plugin(world)
    try:
        verdict = fp.compare(meta["fingerprint"], plugin.analysis.fingerprint)
        summary = run.bake(plugin, blender=fake_blender())
    finally:
        engine.shutdown()
    assert summary["uv_reused"] == []
    assert verdict["status"] == "stale"
    assert verdict["reasons"] == [
        "its light maps were laid out before faces were kept off shared texels"
    ]


def test_a_layout_taken_over_keeps_the_earlier_bakes_faces_shrunk(fake_blender, tmp_path):
    """The faces shrunk are counted where the layout is made; one taken over keeps that count."""
    world = write_world(tmp_path)
    engine, plugin = _plugin(world)
    try:
        run.bake(plugin, blender=fake_blender())
    finally:
        engine.shutdown()
    path = tmp_path / "room.bake" / "bake.json"
    meta = json.loads(path.read_text())
    meta["entities"]["shell"]["times"]["faces_shrunk"] = 7  # as the earlier layout counted
    path.write_text(json.dumps(meta))
    engine, plugin = _plugin(world)
    try:
        summary = run.bake(plugin, blender=fake_blender())
    finally:
        engine.shutdown()
    assert "shell" in summary["uv_reused"]
    assert summary["faces_shrunk"]["shell"] == 7
    again = json.loads(path.read_text())
    assert again["faces_shrunk"]["shell"] == 7
    assert again["entities"]["shell"]["times"]["faces_shrunk"] == 7


def test_a_layout_taken_over_carries_the_faces_it_laid_out_apart(fake_blender, tmp_path):
    """The faces laid out apart are counted where the layout is made; the bake that takes the
    layout over is handed that count with it, so its ``bake.json`` records it again."""
    world = write_world(tmp_path)
    engine, plugin = _plugin(world)
    try:
        run.bake(plugin, blender=fake_blender())
    finally:
        engine.shutdown()
    path = tmp_path / "room.bake" / "bake.json"
    meta = json.loads(path.read_text())
    meta["entities"]["shell"]["times"]["faces_overlapping"] = 3  # as the earlier layout counted
    path.write_text(json.dumps(meta))
    engine, plugin = _plugin(world)
    try:
        summary = run.bake(plugin, blender=fake_blender(), work=tmp_path / "work", keep_work=True)
    finally:
        engine.shutdown()
    assert "shell" in summary["uv_reused"]
    (carried,) = (tmp_path / "work").rglob("shell.layout.json")
    assert json.loads(carried.read_text())["faces_overlapping"] == 3


def test_a_layout_taken_over_still_counts_the_faces_that_borrow(fake_blender, tmp_path):
    """The layout a rebake takes over lays the borrowing faces on their lenders' texels, where they
    stand: the earlier count goes with the layout, and the rebake counts them again."""
    world = write_world(tmp_path)
    engine, plugin = _plugin(world)
    try:
        run.bake(plugin, blender=fake_blender())
    finally:
        engine.shutdown()
    path = tmp_path / "room.bake" / "bake.json"
    meta = json.loads(path.read_text())
    meta["entities"]["P"]["faces_borrowing"] = 5  # as the earlier bake counted
    path.write_text(json.dumps(meta))
    work = tmp_path / "work"
    engine, plugin = _plugin(world)
    try:
        run.bake(plugin, blender=fake_blender(), work=work, keep_work=True)
        carried = json.loads((work / "uv_from" / "P.layout.json").read_text())
        assert carried["faces_borrowing"] == 5
        # Blender writes what the layout carried into the light map's record, as it does the
        # density it reached; the bake then counts the earlier borrowers with the new ones.
        passes = work / "passes"
        _, now, _ = run.finish(plugin.analysis, passes)
        done = json.loads((passes / "P.done.json").read_text())
        done.update(uv_reused=True, faces_borrowing=5)
        (passes / "P.done.json").write_text(json.dumps(done))
        _, again, _ = run.finish(plugin.analysis, passes)
    finally:
        engine.shutdown()
    assert again["P"]["faces_borrowing"] == now["P"]["faces_borrowing"] + 5


def test_a_light_map_too_large_to_search_for_lenders_is_refused_before_blender(
    fake_blender, tmp_path
):
    """Its faces' middles span more cells of 1 mm than one search key holds: refused naming it,
    with nothing baked."""
    from test_bake_export import room

    xml = room().replace(
        "<worldbody>",
        '<worldbody><geom name="far" type="box" size="0.2 0.2 0.2" pos="1800 1800 1800"/>',
        1,
    )
    world = write_world(tmp_path, xml=xml)
    engine, plugin = _plugin(world)
    try:
        held = [
            n
            for n, e in plugin.analysis.export.entities.items()
            if any(plugin.analysis.export.geoms[int(g)].name == "far" for g in set(e.geom.tolist()))
        ]
        with pytest.raises(BakeRunError, match=rf"light map\(s\) {held[0]}\b.*1\.6 km"):
            run.bake(plugin, blender=fake_blender(), work=tmp_path / "work")
    finally:
        engine.shutdown()
    assert not list((tmp_path / "work").glob("passes/*.npy"))  # Blender baked nothing


def test_a_bake_over_max_mb_is_refused_naming_its_largest_maps(fake_blender, tmp_path, monkeypatch):
    """Over once encoded (noise does not compress), above what its sizes alone say: refused after
    Blender, the passes kept, and a second run with max_mb raised only encodes them."""
    world = write_world(tmp_path, max_mb=0.5)
    work, calls = tmp_path / "work", tmp_path / "calls"
    monkeypatch.setenv("FAKE_BLENDER_NOISE", "1.0")
    monkeypatch.setenv("FAKE_BLENDER_CALLS", str(calls))
    with pytest.raises(
        BakeRunError,
        match=r"over max_mb 0\.5.*light\.png.*texels_per_m.*kept in .*work: the same command "
        r"again goes on from them; with max_mb raised it only encodes them",
    ):
        _bake(world, blender=fake_blender(), work=work)
    assert not (tmp_path / "room.bake").exists()
    first = json.loads((work / "work.json").read_text())["runs"][0]["blender_s"]
    processes = len(_calls(calls))
    world = write_world(tmp_path, max_mb=5.0)
    said = []
    summary = _bake(world, blender=fake_blender(), work=work, log=said.append)
    assert len(_calls(calls)) == processes, "Blender ran again"
    assert any("encoding only" in s for s in said)
    assert summary["times"]["blender_s"] == pytest.approx(first)


def test_a_bake_surely_over_max_mb_is_refused_before_blender(fake_blender, tmp_path, monkeypatch):
    world = write_world(tmp_path, max_mb=0.01)
    calls = tmp_path / "calls"
    monkeypatch.setenv("FAKE_BLENDER_CALLS", str(calls))
    with pytest.raises(
        BakeRunError,
        match=r"at least 0\.\d+ MB \(from its light maps' sizes, before baking\), "
        r"over max_mb 0\.01: largest \w+ \d+ px",
    ):
        _bake(world, blender=fake_blender(), work=tmp_path / "work")
    assert not calls.exists()


def test_the_size_estimate_takes_the_worlds_last_bake(tmp_path):
    from types import SimpleNamespace

    from roqsim.bake.settings import BakeSettings
    from roqsim.bake.store import write as write_bake

    ent = SimpleNamespace(size=100, cls="props")
    analysis = SimpleNamespace(
        export=SimpleNamespace(entities={"a": ent, "b": ent}), settings=BakeSettings()
    )
    low, high, _ = run.estimate_bytes(analysis, tmp_path / "none.bake")
    assert (low, high) == pytest.approx((0.08 * 2e4, 0.25 * 2e4))
    meta = {
        "format": run.FORMAT_VERSION,
        "settings": BakeSettings().as_record(),
        "entities": {"a": {"size": 100, "class": "props", "files": ["a.light.png"]}},
    }
    write_bake(tmp_path / "w.bake", meta, {"a.light.png": b"x" * 5000})  # 0.5 B per texel
    low, high, _ = run.estimate_bytes(analysis, tmp_path / "w.bake")
    assert (low, high) == pytest.approx((0.4 * 2e4, 0.625 * 2e4))
    # A last bake with other settings (no denoiser: several times the bytes) says nothing of this one.
    write_bake(
        tmp_path / "w.bake",
        {**meta, "settings": BakeSettings(denoise=False).as_record()},
        {"a.light.png": b"x" * 50000},
    )
    low, high, _ = run.estimate_bytes(analysis, tmp_path / "w.bake")
    assert (low, high) == pytest.approx((0.08 * 2e4, 0.25 * 2e4))


def test_a_world_without_the_component_is_told_how_to_add_it(tmp_path, capsys, fake_blender):
    (tmp_path / "w.yaml").write_text("sim: {world: empty_room}\n")
    assert run.main([str(tmp_path / "w.yaml"), "--blender", fake_blender()]) == 1
    assert "- baked_lighting: {}" in capsys.readouterr().err


def test_dry_run_says_what_it_would_bake(tmp_path, capsys):
    world = write_world(tmp_path)
    assert run.main([str(world), "--dry-run"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert set(out["entities"]) == {"floor", "shell", "P"} and out["lights"] == "fixtures"
    assert out["path"] == str(tmp_path / "room.bake")


def _no_blender() -> str:
    """Why no Blender the bake can use runs here, or ``""``: ``BLENDER`` (which the Makefile always
    exports, as ``blender`` when unset) or ``blender`` on ``PATH``, at 4.2 or later
    (:func:`roqsim.bake.run.find_blender`)."""
    try:
        find_blender()
    except BakeRunError as err:
        return str(err)
    return ""


_NO_BLENDER = _no_blender()


@pytest.mark.skipif(bool(_NO_BLENDER), reason=_NO_BLENDER or "Blender runs here")
def test_a_small_world_bakes_on_the_cpu_and_loads_baked(tmp_path):
    """The real thing: Cycles on the CPU, at a coarse resolution so it takes seconds."""
    world = write_world(tmp_path, texels_per_m={"shell": 8, "floor": 16, "props": 60}, samples=16)
    engine, plugin = _plugin(world)
    try:
        summary = run.bake(plugin, device="cpu", jobs=3)
    finally:
        engine.shutdown()
    assert summary["times"]["blender_s"] > 0 and summary["bytes"] < 5e6
    engine = Engine(load_config(str(world)), preview=True)
    engine.setup()
    try:
        assert [c["code"] for c in engine.ctx.conditions] == ["bake_used"]
    finally:
        engine.shutdown()


def test_a_primitive_keeps_its_front_however_its_back_is_lit():
    """A prop's face is drawn from the side that sees more light, as a mesh's winding is not known;
    a primitive's is, so its faces keep their front. A hidden face, dark on both sides, would
    otherwise turn by the samples' noise and face the same way as the face it rests on."""
    uv = np.array(
        [[[0.1, 0.1], [0.4, 0.1], [0.1, 0.4]], [[0.6, 0.6], [0.9, 0.6], [0.6, 0.9]]], np.float32
    )
    front = np.full((16, 16, 3), 0.01, np.float32)
    back = np.full((16, 16, 3), 0.02, np.float32)
    flip, side = run.choose_sides(front, back, uv, 16)
    assert flip.tolist() == [True, True] and side.any()
    flip, side = run.choose_sides(front, back, uv, 16, outward=[True, False])
    assert flip.tolist() == [False, True]


def test_the_primitive_triangles_are_those_of_the_primitive_geoms(tmp_path):
    world = write_world(tmp_path)
    engine, plugin = _plugin(world)
    try:
        analysis = plugin.analysis
        ent = analysis.export.entities["P"]  # a table of a box and a cylinder
        assert run.primitive_triangles(analysis, ent).all()
    finally:
        engine.shutdown()


def _bake(world, **kw):
    engine, plugin = _plugin(world)
    try:
        return run.bake(plugin, **kw)
    finally:
        engine.shutdown()


def test_a_process_that_stops_early_with_exit_0_fails_naming_the_entity(
    fake_blender, tmp_path, monkeypatch
):
    """Blender exits 0 when the bake script raises: the bake judges a process by what it baked."""
    world = write_world(tmp_path)
    monkeypatch.setenv("FAKE_BLENDER_STOP_AFTER", "1")
    with pytest.raises(BakeRunError, match=r"(?s)stopped on \w+ \(exit 0, 1 of 3.*fake fault"):
        _bake(world, blender=fake_blender(), jobs=1)
    assert not (tmp_path / "room.bake").exists()


def test_passes_an_earlier_run_left_are_never_mixed_in(fake_blender, tmp_path, monkeypatch):
    """A kept --work holding a whole bake, then a run with other settings that stops early: it
    fails, rather than taking the earlier run's passes for the entities it did not bake."""
    world = write_world(tmp_path)
    _bake(world, blender=fake_blender(), jobs=1, work=tmp_path / "work", keep_work=True)
    world = write_world(tmp_path, samples=16)
    monkeypatch.setenv("FAKE_BLENDER_STOP_AFTER", "1")
    with pytest.raises(BakeRunError, match=r"holds the passes of another bake.*samples"):
        _bake(world, blender=fake_blender(), jobs=1, work=tmp_path / "work", keep_work=True)
    assert (
        json.loads((tmp_path / "room.bake" / "bake.json").read_text())["settings"]["samples"] == 64
    )


@pytest.mark.skipif(bool(_NO_BLENDER), reason=_NO_BLENDER or "Blender runs here")
def test_blender_raising_in_the_bake_script_fails_the_bake(tmp_path, monkeypatch):
    """The real Blender, the real script with an error injected before its entity loop: one no
    entity's own, so the process ends (exit 2) without a word for any entity."""
    script = Path(run.blender_script()).read_text()
    marker = "for ename in ENTITIES:\n"
    assert marker in script
    faulty = tmp_path / "faulty_bake.py"
    faulty.write_text(script.replace(marker, 'raise RuntimeError("injected fault")\n' + marker, 1))
    monkeypatch.setattr(run, "blender_script", lambda: str(faulty))
    # The script loads the island arithmetic from beside itself.
    shutil.copy(_ISLANDS, faulty.parent)
    world = write_world(tmp_path, texels_per_m={"shell": 8, "floor": 16, "props": 60}, samples=4)
    with pytest.raises(BakeRunError, match=r"(?s)stopped on .*exit 2.*injected fault"):
        _bake(world, device="cpu", jobs=1)


def _calls(path) -> list[set[str]]:
    return [set(ln.split(",")) for ln in path.read_text().splitlines()] if path.exists() else []


def test_a_bake_given_the_same_work_bakes_only_what_is_missing(fake_blender, tmp_path, monkeypatch):
    world = write_world(tmp_path)
    work, calls = tmp_path / "work", tmp_path / "calls"
    monkeypatch.setenv("FAKE_BLENDER_CALLS", str(calls))
    monkeypatch.setenv("FAKE_BLENDER_STOP_AFTER", "1")
    with pytest.raises(BakeRunError, match="stopped on"):
        _bake(world, blender=fake_blender(), jobs=1, work=work)
    first = _calls(calls)[0]
    done = {p.name.split(".")[0] for p in (work / "passes").glob("*.done.json")}
    assert len(done) == 1 and done < first
    monkeypatch.delenv("FAKE_BLENDER_STOP_AFTER")
    said = []
    summary = _bake(world, blender=fake_blender(), jobs=2, work=work, log=said.append)
    assert set().union(*_calls(calls)[1:]) == first - done
    assert any("going on from" in s and "1 of 3 light maps there, baking 2" in s for s in said)
    assert summary["entities"] == 3
    engine = Engine(load_config(str(world)), preview=True)
    engine.setup()
    try:
        assert [c["code"] for c in engine.ctx.conditions] == ["bake_used"]
    finally:
        engine.shutdown()


def test_a_work_of_another_size_is_refused_naming_the_light_map(fake_blender, tmp_path):
    world = write_world(tmp_path)
    work = tmp_path / "work"
    _bake(world, blender=fake_blender(), work=work)
    record = json.loads((work / "work.json").read_text())
    record["entities"]["P"]["size"] += 1
    (work / "work.json").write_text(json.dumps(record))
    with pytest.raises(BakeRunError, match=r"light maps of another size: P \d+ -> \d+ px"):
        _bake(world, blender=fake_blender(), work=work)


def test_a_work_without_a_record_is_refused_and_left_alone(fake_blender, tmp_path):
    """An older roqsim bake's --work (``out<i>`` per process) or any directory not a bake's."""
    world = write_world(tmp_path)
    work = tmp_path / "work"
    (work / "out0").mkdir(parents=True)
    (work / "out0" / "P.light.npy").write_bytes(b"old")
    with pytest.raises(BakeRunError, match="has no work.json"):
        _bake(world, blender=fake_blender(), work=work)
    assert (work / "out0" / "P.light.npy").read_bytes() == b"old"


def test_an_entity_blender_cannot_bake_is_named_after_the_rest_are_baked(
    fake_blender, tmp_path, monkeypatch
):
    world = write_world(tmp_path)
    work = tmp_path / "work"
    monkeypatch.setenv("FAKE_BLENDER_FAIL", "P")
    with pytest.raises(
        BakeRunError,
        match=r"could not bake 1 light map\(s\): P: RuntimeError: P will not bake\. The other 2 are "
        r"done\. The passes are kept in .*work: the same command again goes on from them",
    ):
        _bake(world, blender=fake_blender(), jobs=1, work=work)
    assert {p.name for p in (work / "passes").glob("*.done.json")} == {
        "shell.done.json",
        "floor.done.json",
    }
    calls = tmp_path / "calls"
    monkeypatch.setenv("FAKE_BLENDER_CALLS", str(calls))
    monkeypatch.delenv("FAKE_BLENDER_FAIL")
    _bake(world, blender=fake_blender(), work=work)
    assert _calls(calls) == [{"P"}]


@pytest.mark.skipif(bool(_NO_BLENDER), reason=_NO_BLENDER or "Blender runs here")
def test_blender_names_an_entity_it_cannot_bake_and_bakes_the_rest(tmp_path, monkeypatch):
    """The real Blender, the real script, an error raised while one entity's passes are baked."""
    script = Path(run.blender_script()).read_text()
    marker = "    t = passes(ename, ob, size, texels_per_m=tpm)\n"
    assert marker in script
    faulty = tmp_path / "faulty_bake.py"
    faulty.write_text(
        script.replace(
            marker,
            '    if ename == "P":\n        raise RuntimeError("injected fault")\n' + marker,
            1,
        )
    )
    monkeypatch.setattr(run, "blender_script", lambda: str(faulty))
    # The script loads the island arithmetic from beside itself.
    shutil.copy(_ISLANDS, faulty.parent)
    world = write_world(tmp_path, texels_per_m={"shell": 8, "floor": 16, "props": 60}, samples=4)
    work = tmp_path / "work"
    with pytest.raises(
        BakeRunError, match=r"could not bake 1 light map\(s\): P: RuntimeError: injected"
    ):
        _bake(world, device="cpu", jobs=1, work=work)
    assert len(list((work / "passes").glob("*.done.json"))) == 2


@pytest.mark.skipif(bool(_NO_BLENDER), reason=_NO_BLENDER or "Blender runs here")
def test_an_entity_failing_in_its_direct_pass_leaves_the_others_their_bounced_light(
    tmp_path, monkeypatch
):
    """The direct pass bakes with no bounces; an error in it must not leave the light maps the
    process bakes after it without their bounced light (``light`` equal to ``direct``)."""
    script = Path(run.blender_script()).read_text()
    marker = "    target(ob, img)\n"  # in bake_pass, for every pass
    assert script.count(marker) == 1
    fault = (
        '    if kind == "direct" and not globals().get("faulted"):  # the first entity\'s\n'
        "        globals()['faulted'] = True\n"
        '        raise RuntimeError("injected fault")\n'
    )
    faulty = tmp_path / "faulty_bake.py"
    faulty.write_text(script.replace(marker, fault + marker))
    monkeypatch.setattr(run, "blender_script", lambda: str(faulty))
    # The script loads the island arithmetic from beside itself.
    shutil.copy(_ISLANDS, faulty.parent)
    world = write_world(tmp_path, texels_per_m={"shell": 8, "floor": 16, "props": 60}, samples=4)
    work = tmp_path / "work"
    with pytest.raises(BakeRunError, match=r"could not bake 1 light map\(s\)"):
        _bake(world, device="cpu", jobs=1, work=work)
    done = [f.name[: -len(".done.json")] for f in (work / "passes").glob("*.done.json")]
    assert len(done) == 2
    for name in done:
        light = np.load(work / "passes" / f"{name}.light.npy")
        direct = np.load(work / "passes" / f"{name}.direct.npy")
        assert not np.array_equal(light, direct), name


@pytest.mark.skipif(bool(_NO_BLENDER), reason=_NO_BLENDER or "Blender runs here")
def test_an_entity_whose_layout_fails_in_edit_mode_stays_in_the_scene(tmp_path, monkeypatch):
    """A layout raising in edit mode fails its light map alone: the entity keeps its exact mesh in
    the scene, so the light maps the process bakes after it are lit with it there."""
    script = Path(run.blender_script()).read_text()
    marker = "    # No margin here: Smart UV Project spends it per island; Pack Islands keeps it.\n"
    # ^ in layout, in edit mode
    end = "os._exit(0)\n"
    assert script.count(marker) == 1 and script.endswith(end)
    fault = (
        "    if not globals().get('faulted'):  # the first entity laid out\n"
        "        globals()['faulted'] = name\n"
        '        raise RuntimeError("injected fault")\n'
    )
    dump = (
        "(OUT / 'scene.json').write_text(json.dumps({o.name: len(o.data.polygons) for o in "
        "bpy.data.objects if o.type == 'MESH'}))\n"
    )
    faulty = tmp_path / "faulty_bake.py"
    faulty.write_text(script.replace(marker, fault + marker)[: -len(end)] + dump + end)
    shutil.copy(_ISLANDS, faulty.parent)
    monkeypatch.setattr(run, "blender_script", lambda: str(faulty))
    world = write_world(tmp_path, texels_per_m={"shell": 8, "floor": 16, "props": 60}, samples=4)
    work = tmp_path / "work"
    with pytest.raises(BakeRunError, match=r"could not bake 1 light map\(s\): \w+: RuntimeError"):
        _bake(world, device="cpu", jobs=1, work=work)
    failed = [f.name[: -len(".failed.json")] for f in (work / "passes").glob("*.failed.json")]
    assert len(failed) == 1 and len(list((work / "passes").glob("*.done.json"))) == 2
    scene = json.loads((work / "passes" / "scene.json").read_text())
    assert scene.get(failed[0]), f"{failed[0]} left the scene: {sorted(scene)}"


def test_bake_json_times_every_run_that_made_it(fake_blender, tmp_path, monkeypatch):
    world = write_world(tmp_path)
    work = tmp_path / "work"
    monkeypatch.setenv("FAKE_BLENDER_STOP_AFTER", "1")
    with pytest.raises(BakeRunError, match="stopped on"):
        _bake(world, blender=fake_blender(), jobs=1, work=work)
    monkeypatch.delenv("FAKE_BLENDER_STOP_AFTER")
    said = []
    summary = _bake(world, blender=fake_blender(), jobs=1, work=work, log=said.append)
    meta = json.loads((tmp_path / "room.bake" / "bake.json").read_text())
    runs = meta["runs"]
    assert [r["light_maps"] for r in runs] == [1, 2] and summary["runs"] == 2
    assert meta["times"]["blender_s"] == pytest.approx(sum(r["blender_s"] for r in runs), abs=0.02)
    assert meta["times"]["blender_s"] > runs[1]["blender_s"] > 0
    assert [s for s in said if " of 3 light maps" in s][-1].startswith(
        "roqsim bake: 3 of 3 light maps"
    )


def test_progress_says_done_of_all_time_so_far_and_what_is_left(tmp_path):
    from types import SimpleNamespace

    ent = SimpleNamespace(size=512, two_sided=False, pos=np.zeros((0, 3, 3)))
    analysis = SimpleNamespace(
        export=SimpleNamespace(entities={"a": ent, "b": ent, "c": ent, "d": ent})
    )
    now = [0.0]
    said = []
    progress = run.Progress(analysis, tmp_path, ["b", "c", "d"], said.append, clock=lambda: now[0])
    progress.tick()
    assert said == []  # nothing new
    (tmp_path / "b.done.json").write_text("{}")
    now[0] = 60.0
    progress.tick()
    (tmp_path / "c.failed.json").write_text("{}")
    now[0] = 65.0
    progress.tick()  # within PROGRESS_S of the last line
    progress.tick(final=True)
    assert said == [
        "roqsim bake: 2 of 4 light maps, 1:00 so far, about 2:00 left",
        "roqsim bake: 2 of 4 light maps, 1:05 so far, 1 Blender cannot bake, about 0:32 left",
    ]


def test_a_bake_without_work_goes_on_from_the_cache_and_clears_it(
    fake_blender, tmp_path, monkeypatch
):
    world = write_world(tmp_path)
    calls = tmp_path / "calls"
    monkeypatch.setenv("FAKE_BLENDER_CALLS", str(calls))
    monkeypatch.setenv("FAKE_BLENDER_STOP_AFTER", "1")
    work = run.default_work(tmp_path / "room.bake")
    assert work.parent == tmp_path / "cache" / "roqsim" / "bake"
    with pytest.raises(BakeRunError, match=rf"(?s)stopped on.*kept in {work}: the same command"):
        _bake(world, blender=fake_blender(), jobs=1)
    assert len(list((work / "passes").glob("*.done.json"))) == 1
    monkeypatch.delenv("FAKE_BLENDER_STOP_AFTER")
    _bake(world, blender=fake_blender(), jobs=1)
    assert [len(c) for c in _calls(calls)] == [3, 2]
    assert not work.exists()


def test_a_default_work_of_another_bake_is_baked_afresh(fake_blender, tmp_path, monkeypatch):
    """The cache is the bake's own: what no longer fits is cleared, saying why, not refused."""
    world = write_world(tmp_path)
    monkeypatch.setenv("FAKE_BLENDER_STOP_AFTER", "1")
    with pytest.raises(BakeRunError):
        _bake(world, blender=fake_blender(), jobs=1)
    monkeypatch.delenv("FAKE_BLENDER_STOP_AFTER")
    world = write_world(tmp_path, samples=16)
    said = []
    _bake(world, blender=fake_blender(), jobs=1, log=said.append)
    assert any("of another bake" in s and "samples" in s and "baking afresh" in s for s in said)
    assert not any("going on from" in s for s in said)


#: Runs blender_bake.py and, as it exits, writes each mesh object's vertices to $BAKE_DUMP.
_DUMP_AT_EXIT = r"""
import json, os, runpy
import bpy
real_exit = os._exit
def _exit(code):
    objs = {o.name: [list(v.co) for v in o.data.vertices] for o in bpy.data.objects if o.type == "MESH"}
    with open(os.environ["BAKE_DUMP"], "w") as fh:
        json.dump(objs, fh)
    real_exit(code)
os._exit = _exit
runpy.run_path(os.environ["BAKE_SCRIPT"], run_name="__main__")
"""

#: A static tetrahedron with a fifth corner 5 um from its first, placed (below) so both lie in one
#: 10 um cell of the layout's weld.
_FINE = """
    <mesh name="fine" vertex="0 0 0  0.2 0 0  0 0.2 0  0 0 0.2  0.000004 0.000003 0  0.1 0.05 0.15"
          face="0 2 1  0 1 3  0 3 2  1 2 3  4 5 3"/>
"""


@pytest.mark.skipif(bool(_NO_BLENDER), reason=_NO_BLENDER or "Blender runs here")
def test_the_light_is_baked_on_every_corner_where_it_is(tmp_path):
    """The layout welds corners to 10 um so a part is islands; the bake itself must not move one."""
    import os
    import subprocess

    from test_bake_export import room

    xml = room().replace("<asset>", "<asset>" + _FINE, 1)
    xml = xml.replace(
        "<worldbody>",
        '<worldbody><geom name="fine" type="mesh" mesh="fine" pos="-0.000002 -1.0000015 0.5"/>',
        1,
    )
    world = write_world(
        tmp_path, xml=xml, texels_per_m={"shell": 8, "floor": 16, "props": 60}, samples=1
    )
    engine, plugin = _plugin(world)
    try:
        work = tmp_path / "work"
        run.write_work(plugin.analysis, work)
    finally:
        engine.shutdown()
    (tmp_path / "driver.py").write_text(_DUMP_AT_EXIT)
    exe, _version = find_blender()
    env = dict(os.environ, BAKE_SCRIPT=run.blender_script(), BAKE_DUMP=str(tmp_path / "dump.json"))
    cmd = [exe, "-b", "--factory-startup", "--python", str(tmp_path / "driver.py"), "--"]
    cmd += ["--work", str(work), "--out", str(tmp_path / "out"), "--entities", "shell"]
    proc = subprocess.run(cmd + ["--threads", "2"], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    baked = np.array(json.loads((tmp_path / "dump.json").read_text())["shell"], np.float32)
    corners = np.load(work / "entities" / "shell.npz")["pos"].reshape(-1, 3).astype(np.float32)
    distinct = np.unique(corners, axis=0)
    # The world holds two corners the layout's weld makes one (else this proves nothing) ...
    assert len(np.unique(np.round(distinct.astype(np.float64), 5), axis=0)) < len(distinct)
    # ... and the baked mesh has every corner where it is.
    assert {tuple(c) for c in distinct} <= {tuple(v) for v in baked}


#: A static square sheet drawn from both sides: two coincident, opposite triangles per side.
_SHEET = """
    <mesh name="sheet" inertia="shell" vertex="0 0 0  0.3 0 0  0.3 0.3 0  0 0.3 0"
          face="0 1 2  0 2 3  0 2 1  0 3 2"/>
"""


def test_a_sheet_is_drawn_where_it_is_and_baked_from_both_sides(tmp_path):
    """Blender gets a two-sided sheet's sides apart, to light each as itself; the world's visual
    meshes, built from the analysis, keep them where the model has them."""
    from test_bake_export import room

    xml = room().replace("<asset>", "<asset>" + _SHEET, 1)
    xml = xml.replace(
        "<worldbody>",
        '<worldbody><geom name="sheet" type="mesh" mesh="sheet" pos="0 -1 1" contype="0" conaffinity="0"/>',
        1,
    )
    world = write_world(tmp_path, xml=xml)
    engine, plugin = _plugin(world)
    try:
        shell = plugin.analysis.export.entities["shell"]
        run.write_work(plugin.analysis, tmp_path / "work")
    finally:
        engine.shutdown()
    index = [i for i, r in enumerate(plugin.analysis.export.geoms) if r.name == "sheet"][0]
    mine = shell.geom == index
    assert len(np.unique(shell.pos[mine][..., 2])) == 1  # drawn flat, at its height
    baked = np.load(tmp_path / "work" / "entities" / "shell.npz")["pos"][mine]
    assert sorted(np.unique(np.round(baked[..., 2] - 1.0, 6))) == [-0.0005, 0.0005]


def _bits(n=400, size=0.02):
    """A static mesh of *n* separate small triangles: as many islands as triangles."""
    verts, faces = [], []
    for i in range(n):
        x, y = (i % 20) * 0.05, (i // 20) * 0.05
        verts += [f"{x} {y} 0", f"{x + size} {y} 0", f"{x} {y + size} 0"]
        faces.append(f"{3 * i} {3 * i + 1} {3 * i + 2}")
    return (
        f'<mesh name="bits" inertia="shell" vertex="{"  ".join(verts)}" face="{"  ".join(faces)}"/>'
    )


@pytest.mark.skipif(bool(_NO_BLENDER), reason=_NO_BLENDER or "Blender runs here")
def test_many_small_islands_get_the_map_they_need(tmp_path):
    """Their least sizes and margins need more texels than their area: the layout lays out again on a
    larger map until the room's walls reach the texels per metre asked."""
    from test_bake_export import room

    from roqsim.bake import islands

    tpm = 8.0
    xml = room().replace("<asset>", "<asset>" + _bits(), 1)
    xml = xml.replace(
        "<worldbody>",
        '<worldbody><geom name="bits" type="mesh" mesh="bits" pos="-1 -1 0.3" '
        'contype="0" conaffinity="0"/>',
        1,
    )
    world = write_world(
        tmp_path, xml=xml, texels_per_m={"shell": tpm, "floor": 16, "props": 60}, samples=1
    )
    engine, plugin = _plugin(world)
    try:
        asked = plugin.analysis.export.entities["shell"].size
        run.bake(plugin, device="cpu", jobs=1, work=tmp_path / "work", keep_work=True)
    finally:
        engine.shutdown()
    out = tmp_path / "work" / "passes"
    uv = np.load(out / "shell.uv2.npy").reshape(-1, 3, 2).astype(np.float64)
    size = np.load(out / "shell.light.npy").shape[0]
    pos = np.load(tmp_path / "work" / "entities" / "shell.npz")["pos"].reshape(-1, 3, 3)
    fn = np.cross(pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0])
    area = 0.5 * np.linalg.norm(fn, axis=1)
    centre = pos.mean(1)
    # The walls' faces that look into the room (their outsides are laid out smaller on purpose).
    walls = (np.abs(fn[:, 2]) < 1e-9) & ((fn * ([0, 0, 1.25] - centre)).sum(1) > 0)
    walls &= (np.abs(centre[:, 0]) > 1.9) | (np.abs(centre[:, 1]) > 1.9)
    assert size > asked
    assert islands.reached_density(uv, area, size, walls) >= islands.MIN_REACHED * tpm
    # Baked again, the grown layout is taken over, and baked at the size it was made for.
    engine, plugin = _plugin(world)
    try:
        summary = run.bake(plugin, device="cpu", jobs=1, work=tmp_path / "again", keep_work=True)
    finally:
        engine.shutdown()
    assert "shell" in summary["uv_reused"]
    assert np.load(tmp_path / "again" / "passes" / "shell.light.npy").shape[0] == size


@pytest.mark.skipif(bool(_NO_BLENDER), reason=_NO_BLENDER or "Blender runs here")
def test_a_light_map_at_its_cap_under_half_the_density_asked_fails_naming_the_cap(tmp_path):
    """Many small islands under a map_cap of the size the export asked: the map does not grow past
    it, and as its faces reach under half the texels per metre asked, the bake fails, naming the
    map, the cap to raise and the density the cap holds, rather than bake a map that is all margin.
    Asked that density, the same map is baked."""
    import re
    from dataclasses import replace

    from test_bake_export import room

    xml = room().replace("<asset>", "<asset>" + _bits(), 1)
    xml = xml.replace(
        "<worldbody>",
        '<worldbody><geom name="bits" type="mesh" mesh="bits" pos="-1 -1 0.3" '
        'contype="0" conaffinity="0"/>',
        1,
    )
    world = write_world(
        tmp_path, xml=xml, texels_per_m={"shell": 8, "floor": 16, "props": 60}, samples=1
    )
    engine, plugin = _plugin(world)
    try:
        asked = plugin.analysis.export.entities["shell"].size
        plugin.analysis.settings = replace(plugin.analysis.settings, map_cap=asked)
        with pytest.raises(
            BakeRunError,
            match=rf"shell: .*at its cap \(map_cap {asked} px\).* of the .*8 asked.*raise "
            r"baked_lighting's map_cap, or ask texels_per_m\.shell for no more than [\d.]+",
        ) as failed:
            run.bake(plugin, device="cpu", jobs=1, work=tmp_path / "work")
    finally:
        engine.shutdown()
    assert not (tmp_path / "room.bake" / "bake.json").exists()
    holds = float(re.search(r"for no more than (\d+(?:\.\d+)?)", str(failed.value)).group(1))
    assert 0 < holds < 8
    world = write_world(
        tmp_path, xml=xml, texels_per_m={"shell": holds, "floor": 16, "props": 60}, samples=1
    )
    engine, plugin = _plugin(world)
    try:
        plugin.analysis.settings = replace(plugin.analysis.settings, map_cap=asked)
        run.bake(plugin, device="cpu", jobs=1, work=tmp_path / "again")
    finally:
        engine.shutdown()
    entry = json.loads((tmp_path / "room.bake" / "bake.json").read_text())["entities"]["shell"]
    assert entry["size"] == asked and entry["times"]["texels_per_m"] >= holds / 2


@pytest.mark.skipif(bool(_NO_BLENDER), reason=_NO_BLENDER or "Blender runs here")
def test_a_too_sparse_light_map_at_the_largest_cap_is_told_only_the_density(tmp_path, monkeypatch):
    """At the largest cap a world may set there is no larger map to ask for: the failure names only
    the density to ask."""
    from dataclasses import replace

    from test_bake_export import room

    xml = room().replace("<asset>", "<asset>" + _bits(), 1)
    xml = xml.replace(
        "<worldbody>",
        '<worldbody><geom name="bits" type="mesh" mesh="bits" pos="-1 -1 0.3" '
        'contype="0" conaffinity="0"/>',
        1,
    )
    world = write_world(
        tmp_path, xml=xml, texels_per_m={"shell": 8, "floor": 16, "props": 60}, samples=1
    )
    engine, plugin = _plugin(world)
    try:
        asked = plugin.analysis.export.entities["shell"].size
        plugin.analysis.settings = replace(plugin.analysis.settings, map_cap=asked)
        monkeypatch.setattr(run, "CAP_MAX", asked)
        with pytest.raises(BakeRunError) as failed:
            run.bake(plugin, device="cpu", jobs=1, work=tmp_path / "work")
    finally:
        engine.shutdown()
    said = str(failed.value)
    assert re.search(
        rf"shell: .*at its cap \(map_cap {asked} px\).*: it is the largest light map a bake "
        r"composes: ask texels_per_m\.shell for no more than [\d.]+",
        said,
    ), said
    assert "raise" not in said


@pytest.mark.skipif(bool(_NO_BLENDER), reason=_NO_BLENDER or "Blender runs here")
def test_a_light_map_at_a_worlds_cap_keeps_what_it_reached_and_says_so(tmp_path):
    """A world's prop_cap in place of the preset's: the prop's map stays within it, and where its faces
    reach under the density asked but over half of it, the bake keeps the map, says the density it
    reached and records it."""
    tpm = 12.0
    world = write_world(
        tmp_path, texels_per_m={"shell": 8, "floor": 16, "props": tpm}, prop_cap=64, samples=1
    )
    engine, plugin = _plugin(world)
    said = []
    try:
        assert plugin.analysis.settings.prop_cap == 64
        summary = run.bake(
            plugin, device="cpu", jobs=1, work=tmp_path / "work", keep_work=True, log=said.append
        )
    finally:
        engine.shutdown()
    entry = json.loads((tmp_path / "room.bake" / "bake.json").read_text())["entities"]["P"]
    reached = entry["times"]["texels_per_m"]
    assert entry["size"] == entry["times"]["capped"] == 64
    assert tpm / 2 <= reached < tpm
    assert any(
        f"P reaches {reached:g} texels/m of the {tpm:g} asked" in s and "prop_cap" in s
        for s in said
    )
    assert summary["entities"] == 3
    # Baked again, the layout is taken over with what it reached: said and recorded again.
    engine, plugin = _plugin(world)
    said = []
    try:
        summary = run.bake(
            plugin, device="cpu", jobs=1, work=tmp_path / "again", keep_work=True, log=said.append
        )
    finally:
        engine.shutdown()
    assert "P" in summary["uv_reused"]
    again = json.loads((tmp_path / "room.bake" / "bake.json").read_text())["entities"]["P"]
    assert again["times"]["texels_per_m"] == reached and again["times"]["capped"] == 64
    assert any(f"P reaches {reached:g} texels/m" in s for s in said)


@pytest.mark.skipif(bool(_NO_BLENDER), reason=_NO_BLENDER or "Blender runs here")
def test_a_large_plain_prop_at_its_cap_by_area_alone_is_baked(tmp_path):
    """A prop of some 17 m² in a few large faces, at the preset's prop_cap: the cap holds far less of
    its area than the density asked, and its faces reach most of what it holds, so the bake keeps
    the map rather than failing it, and records both. Baked again, the layout is taken over; from a
    bake that did not record what the cap holds, it is laid out afresh and baked."""
    from test_bake_export import room

    xml = room().replace('size="0.4 0.3 0.02" pos="0 0 0.7"', 'size="1.4 1.0 0.3" pos="0 0 0.7"', 1)
    assert 'size="1.4 1.0 0.3"' in xml
    world = write_world(tmp_path, xml=xml, samples=1)
    engine, plugin = _plugin(world)
    try:
        cap = plugin.analysis.settings.prop_cap
        tpm = float(plugin.analysis.settings.texels_per_m["props"])
        run.bake(plugin, device="cpu", jobs=1, work=tmp_path / "work")
    finally:
        engine.shutdown()
    entry = json.loads((tmp_path / "room.bake" / "bake.json").read_text())["entities"]["P"]
    times = entry["times"]
    assert entry["size"] == times["capped"] == cap
    assert times["texels_per_m"] < tpm / 2 < tpm
    assert times["texels_per_m"] >= times["texels_per_m_at_cap"] / 2
    record = tmp_path / "room.bake" / "bake.json"
    for samples, recorded in ((2, True), (1, False)):
        meta = json.loads(record.read_text())
        if not recorded:
            del meta["entities"]["P"]["times"]["texels_per_m_at_cap"]
            record.write_text(json.dumps(meta))
        engine, plugin = _plugin(write_world(tmp_path, xml=xml, samples=samples))
        try:
            summary = run.bake(plugin, device="cpu", jobs=1, work=tmp_path / f"again{samples}")
        finally:
            engine.shutdown()
        assert ("P" in summary["uv_reused"]) is recorded
        again = json.loads(record.read_text())["entities"]["P"]["times"]
        assert again["texels_per_m_at_cap"] == times["texels_per_m_at_cap"]


def test_the_density_a_failed_map_is_told_to_ask_for_holds():
    """The density the failure names is rounded down: asked that, the map reaches half of it."""
    from roqsim.bake import islands

    for kept in (0.2, 0.7, 0.8, 0.9, 1.3, 195.3, 980.6):
        held = islands.density_held(kept)
        assert 0 < held and islands.MIN_KEPT * held <= kept, (kept, held)


def test_a_world_sets_the_caps_over_the_preset_and_a_cap_no_map_can_be_is_refused():
    """prop_cap and map_cap over the preset's, recorded in the settings a bake's fingerprint is
    made of; a cap that is no multiple of the smallest map, or larger than the texture it is
    composed into, is refused by the settings and by the component's check."""
    from roqsim.bake.settings import PRESETS, settings_for
    from roqsim.plugins.baked_lighting import BakedLightingPlugin

    s = settings_for("default", prop_cap=4096, map_cap=2048)
    assert (s.prop_cap, s.map_cap) == (4096, 2048)
    assert s.as_record()["prop_cap"] == 4096
    assert settings_for("high").prop_cap == PRESETS["high"].prop_cap
    # 8192: a light map no texture the bake composes it into could hold.
    for bad in (100, 0, 8192):
        with pytest.raises(ValueError, match="prop_cap: a multiple of 64 from 64 to 4096"):
            settings_for("default", prop_cap=bad)
    check = BakedLightingPlugin.validate_config
    assert check(None, {"prop_cap": 4096, "map_cap": 0}) == []
    assert check(None, {"map_cap": 100}) == [
        "map_cap: a multiple of 64 from 64 to 4096 texels, or 0 for the preset's; not 100"
    ]


def test_the_settings_record_shrink_unseen_either_way():
    """What the default chose is recorded as any other setting is."""
    from roqsim.bake.settings import settings_for

    assert settings_for("default").as_record()["shrink_unseen"] is True
    assert settings_for("default", shrink_unseen=False).as_record()["shrink_unseen"] is False


@pytest.mark.skipif(bool(_NO_BLENDER), reason=_NO_BLENDER or "Blender runs here")
@pytest.mark.parametrize("shrink", [True, False])
def test_the_faces_laid_out_smaller_are_counted_and_said(tmp_path, shrink):
    """The room's outer walls face nothing: laid out at a twentieth by default, and said so."""
    world = write_world(
        tmp_path,
        texels_per_m={"shell": 8, "floor": 16, "props": 60},
        samples=1,
        shrink_unseen=shrink,
    )
    engine, plugin = _plugin(world)
    said = []
    try:
        summary = run.bake(plugin, device="cpu", jobs=1, log=said.append)
    finally:
        engine.shutdown()
    meta = json.loads((tmp_path / "room.bake" / "bake.json").read_text())
    shrunk = summary["faces_shrunk"]["shell"]
    assert (shrunk > 0) is shrink and meta["faces_shrunk"]["shell"] == shrunk
    assert meta["entities"]["shell"]["times"]["faces_shrunk"] == shrunk
    line = next(s for s in said if "twentieth" in s)
    assert f"{shrunk} shell face" in line and f"shrink_unseen: {str(shrink).lower()}" in line


#: Runs blender_bake.py up to its entities, gives the shell a lightmap layout that overlaps (each
#: face projected along its main axis, so a room's opposite walls lie on one another), separates it and
#: writes what Blender's Select Overlap finds before and after to $BAKE_DUMP.
_SEPARATE = r"""
import json, os
import numpy as np
src = open(os.environ["BAKE_SCRIPT"]).read()
ns = {"__file__": os.environ["BAKE_SCRIPT"], "__name__": "test"}
exec(compile(src[: src.index("for ename in ENTITIES:")], "blender_bake", "exec"), ns)
ob = ns["objects"]["shell"]
me = ob.data
layer = me.uv_layers.new(name="lightmap")
me.uv_layers.active = layer
co = np.empty(len(me.vertices) * 3)
me.vertices.foreach_get("co", co)
vid = np.empty(len(me.loops), np.int64)
me.loops.foreach_get("vertex_index", vid)
p = co.reshape(-1, 3)[vid].reshape(-1, 3, 3)
n = np.abs(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])).argmax(1)  # each face's main axis
keep = np.array([[1, 2], [0, 2], [0, 1]])[n]  # project it onto the other two
uv = np.take_along_axis(p, np.repeat(keep[:, None, :], 3, 1), 2)
layer.data.foreach_set("uv", (uv * 0.1 + 0.5).astype(np.float32).ravel())
before = int(ns["overlapping_faces"](ob).sum())
separated = int(ns["separate_overlaps"]("shell", ob, 4096).sum())
left = ns["overlapping_faces"](ob)
after = int(left.sum())
uv = ns["uv_array"](me.uv_layers["lightmap"])
uv_area = np.abs((uv[:, 1, 0] - uv[:, 0, 0]) * (uv[:, 2, 1] - uv[:, 0, 1]) - (uv[:, 2, 0] - uv[:, 0, 0]) * (uv[:, 1, 1] - uv[:, 0, 1])) / 2
area = np.empty(len(me.polygons)); me.polygons.foreach_get("area", area)
with open(os.environ["BAKE_DUMP"], "w") as fh:
    json.dump({"before": before, "separated": separated, "after": after, "faces": len(me.polygons),
               "left_uv_area": sorted(uv_area[left].tolist())[:8], "left_area": sorted(area[left].tolist())[:8]}, fh)
"""


@pytest.mark.skipif(bool(_NO_BLENDER), reason=_NO_BLENDER or "Blender runs here")
def test_faces_that_share_lightmap_texels_are_given_their_own(tmp_path):
    """A face sharing texels with another is baked with the other's light; the layout separates
    every such face, and Blender then finds none."""
    import os
    import subprocess

    world = write_world(tmp_path, texels_per_m={"shell": 8, "floor": 16, "props": 60}, samples=1)
    engine, plugin = _plugin(world)
    try:
        run.write_work(plugin.analysis, tmp_path / "work")
    finally:
        engine.shutdown()
    (tmp_path / "driver.py").write_text(_SEPARATE)
    exe, _version = find_blender()
    env = dict(os.environ, BAKE_SCRIPT=run.blender_script(), BAKE_DUMP=str(tmp_path / "dump.json"))
    cmd = [exe, "-b", "--factory-startup", "--python", str(tmp_path / "driver.py"), "--"]
    cmd += ["--work", str(tmp_path / "work"), "--out", str(tmp_path / "out"), "--entities", "shell"]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    got = json.loads((tmp_path / "dump.json").read_text())
    assert got["before"] > 0 and got["separated"] == got["before"]
    assert got["after"] == 0, got


#: A print: a square 0.1 mm in front of the west wall's inside, drawn, colliding with nothing.
_PRINT = """
    <mesh name="print" inertia="shell" vertex="0 -0.15 -0.15  0 0.15 -0.15  0 0.15 0.15  0 -0.15 0.15"
          face="0 1 2  0 2 3"/>
"""


def _light_at(light, uv, pos, sel, point):
    """The light map's value where *point* lies on one of the triangles *sel*."""
    for t in np.flatnonzero(sel):
        a, b, c = pos[t]
        v0, v1, v2 = b - a, c - a, point - a
        d00, d01, d11 = v0 @ v0, v0 @ v1, v1 @ v1
        d20, d21 = v2 @ v0, v2 @ v1
        den = d00 * d11 - d01 * d01
        if den == 0:
            continue
        w1 = (d11 * d20 - d01 * d21) / den
        w2 = (d00 * d21 - d01 * d20) / den
        if w1 < 0 or w2 < 0 or w1 + w2 > 1 or abs(np.cross(v0, v1) @ v2) > 1e-6:
            continue
        u = (1 - w1 - w2) * uv[t, 0] + w1 * uv[t, 1] + w2 * uv[t, 2]
        n = light.shape[0]
        return float(light[int(u[1] * n), int(u[0] * n)].mean())
    raise AssertionError(f"no triangle holds {point}")


@pytest.mark.skipif(bool(_NO_BLENDER), reason=_NO_BLENDER or "Blender runs here")
def test_a_surface_under_a_thin_print_takes_its_neighbours_light(tmp_path):
    """Its texel's sample point lies under the print, whose shadow is not what the surface shows
    around it: the texel takes the light of the wall next to it, and the bake says how many did."""
    from test_bake_export import room

    xml = room().replace("<asset>", "<asset>" + _PRINT, 1)
    xml = xml.replace(
        "<worldbody>",
        '<worldbody><geom name="print" type="mesh" mesh="print" pos="-1.9499 0 1.2" '
        'contype="0" conaffinity="0" rgba="0 0 0 1"/>',
        1,
    )
    world = write_world(
        tmp_path, xml=xml, texels_per_m={"shell": 16, "floor": 16, "props": 60}, samples=16
    )
    engine, plugin = _plugin(world)
    try:
        summary = run.bake(plugin, device="cpu", jobs=1, work=tmp_path / "work", keep_work=True)
        export = plugin.analysis.export
    finally:
        engine.shutdown()
    out = tmp_path / "work" / "passes"
    uv = np.load(out / "shell.uv2.npy").reshape(-1, 3, 2).astype(np.float64)
    light = np.load(out / "shell.light.npy").astype(np.float32)
    z = np.load(tmp_path / "work" / "entities" / "shell.npz")
    pos = z["pos"].reshape(-1, 3, 3).astype(np.float64)
    wall = z["geom"] == [i for i, r in enumerate(export.geoms) if r.name == "wall_w"][0]
    inside = wall & (np.abs(pos[..., 0] + 1.95).max(1) < 1e-6)
    under = _light_at(light, uv, pos, inside, np.array([-1.95, 0.0, 1.2]))
    beside = _light_at(light, uv, pos, inside, np.array([-1.95, 0.4, 1.2]))
    assert summary["texels_buried_filled"]["shell"] > 0
    assert under > 0.5 * beside


_OPEN = """<mujoco><visual><headlight ambient="0.31831 0.31831 0.31831" diffuse="0 0 0"/></visual>
<worldbody>
  <geom name="floor" type="plane" size="3 3 0.1" rgba="0.02 0.02 0.02 1"/>
  <body name="box"><geom name="box" type="box" size="0.2 0.2 0.2" pos="0 0 0.2" rgba="1 1 1 1"/></body>
</worldbody></mujoco>"""


@pytest.mark.skipif(bool(_NO_BLENDER), reason=_NO_BLENDER or "Blender runs here")
def test_the_sky_is_as_bright_as_the_worlds_ambient_gives(tmp_path):
    """A sun straight down lights a box's top alone; an ambient of 1/pi is a sky of radiance 1/pi
    (roqsim.sky.SKY_RADIANCE), which gives the top as much again and each side half of it: a side
    over the top is about a quarter (the floor is black)."""
    world = write_world(
        tmp_path,
        xml=_OPEN,
        texels_per_m={"shell": 40, "floor": 4, "props": 40},
        samples=32,
        lights=[{"type": "sun", "dir": [0, 0, -1], "strength": 1.0}],
    )
    engine, plugin = _plugin(world)
    try:
        run.bake(plugin, device="cpu", jobs=1, work=tmp_path / "work", keep_work=True)
        export = plugin.analysis.export
    finally:
        engine.shutdown()
    (name,) = [n for n, e in export.entities.items() if e.cls != "floor"]
    out = tmp_path / "work" / "passes"
    uv = np.load(out / f"{name}.uv2.npy").reshape(-1, 3, 2).astype(np.float64)
    light = np.load(out / f"{name}.light.npy").astype(np.float32)
    pos = np.load(tmp_path / "work" / "entities" / f"{name}.npz")["pos"]
    pos = pos.reshape(-1, 3, 3).astype(np.float64)
    top = _light_at(light, uv, pos, np.abs(pos[..., 2] - 0.4).max(1) < 1e-6, np.array([0, 0, 0.4]))
    side_sel = np.abs(pos[..., 0] - 0.2).max(1) < 1e-6
    side = _light_at(light, uv, pos, side_sel, np.array([0.2, 0, 0.3]))
    assert 0.15 < side / top < 0.4


def _sharing_script(tmp_path, monkeypatch, body: str) -> None:
    """The real bake script with its texel-sharing check replaced by *body* for the prop ``P``."""
    script = Path(run.blender_script()).read_text()
    marker = "def _sharing(ob, size) -> np.ndarray:\n"
    assert marker in script
    patched = script.replace(marker, "def _real_sharing(ob, size) -> np.ndarray:\n", 1)
    patched += (
        "\n\nCALLS = {}\n\n\ndef _sharing(ob, size):\n"
        "    out = _real_sharing(ob, size)\n"
        "    if not ob.name.startswith('P'):\n"
        "        return out\n"
        "    CALLS[ob.name] = CALLS.get(ob.name, 0) + 1\n" + body
    )
    faulty = tmp_path / "sharing_bake.py"
    # the replaced check must be defined before the entity loop runs
    loop = "for ename in ENTITIES:\n"
    head, tail = patched.split(loop, 1)
    extra = patched[patched.index("\n\nCALLS = {}") :]
    faulty.write_text(head + extra + "\n\n" + loop + tail[: tail.index("\n\nCALLS = {}")])
    monkeypatch.setattr(run, "blender_script", lambda: str(faulty))
    shutil.copy(_ISLANDS, faulty.parent)


@pytest.mark.skipif(bool(_NO_BLENDER), reason=_NO_BLENDER or "Blender runs here")
def test_faces_still_sharing_after_the_settling_rounds_fail_that_light_map(tmp_path, monkeypatch):
    _sharing_script(tmp_path, monkeypatch, "    out[:] = True\n    return out\n")
    world = write_world(tmp_path, texels_per_m={"shell": 8, "floor": 16, "props": 60}, samples=1)
    work = tmp_path / "work"
    with pytest.raises(
        BakeRunError,
        match=r"could not bake 1 light map\(s\): P: EntityError: .* faces still share a light-map "
        r"texel with another face after 3 rounds",
    ):
        _bake(world, device="cpu", jobs=1, work=work)
    assert len(list((work / "passes").glob("*.done.json"))) == 2


@pytest.mark.skipif(bool(_NO_BLENDER), reason=_NO_BLENDER or "Blender runs here")
def test_faces_sharing_for_two_rounds_are_settled_by_the_third(tmp_path, monkeypatch):
    _sharing_script(
        tmp_path,
        monkeypatch,
        "    if CALLS[ob.name] <= 2:\n        out[0] = True\n    return out\n",
    )
    world = write_world(tmp_path, texels_per_m={"shell": 8, "floor": 16, "props": 60}, samples=1)
    summary = _bake(world, device="cpu", jobs=1)
    assert summary["entities"] == 3


@pytest.mark.skipif(bool(_NO_BLENDER), reason=_NO_BLENDER or "Blender runs here")
def test_a_failed_covering_pass_leaves_the_next_light_map_its_full_ao_distance(
    tmp_path, monkeypatch
):
    """The covering pass shortens the AO distance; failing inside it, it gives the distance back."""
    script = Path(run.blender_script()).read_text()
    marker = "def bake_pass(ob, size, kind, **kw):\n"
    entry = "def bake_entity(ename):\n"
    assert marker in script and entry in script
    patched = script.replace(
        marker,
        marker + '    if kind == "ao_near" and ob.name == ENTITIES[0]:\n'
        '        raise RuntimeError("injected fault")\n',
        1,
    ).replace(
        entry,
        entry + '    print("AO_DISTANCE", ename, world.light_settings.distance, flush=True)\n',
        1,
    )
    faulty = tmp_path / "faulty_bake.py"
    faulty.write_text(patched)
    monkeypatch.setattr(run, "blender_script", lambda: str(faulty))
    shutil.copy(_ISLANDS, faulty.parent)
    world = write_world(tmp_path, texels_per_m={"shell": 8, "floor": 16, "props": 60}, samples=1)
    work = tmp_path / "work"
    with pytest.raises(BakeRunError, match=r"could not bake 1 light map\(s\)"):
        _bake(world, device="cpu", jobs=1, work=work)
    said = [
        ln.split()
        for log in work.glob("*.log")
        for ln in log.read_text().splitlines()
        if ln.startswith("AO_DISTANCE")
    ]
    assert len(said) == 3 and all(float(w[2]) == 1.0 for w in said)


@pytest.mark.skipif(bool(_NO_BLENDER), reason=_NO_BLENDER or "Blender runs here")
def test_faces_laid_out_apart_are_grown_to_the_least_island_size(tmp_path, monkeypatch):
    """Every face of the prop shares in the first round: laid out apart, each its own island, and
    each of those grown as any small island is, not left under a texel."""
    from roqsim.bake import islands

    _sharing_script(
        tmp_path,
        monkeypatch,
        "    if CALLS[ob.name] <= 1:\n        out[:] = True\n    return out\n",
    )
    world = write_world(tmp_path, texels_per_m={"shell": 8, "floor": 16, "props": 20}, samples=1)
    engine, plugin = _plugin(world)
    try:
        run.bake(plugin, device="cpu", jobs=1, work=tmp_path / "work", keep_work=True)
    finally:
        engine.shutdown()
    out = tmp_path / "work" / "passes"
    uv = np.load(out / "P.uv2.npy").reshape(-1, 3, 2).astype(np.float64)
    size = np.load(out / "P.light.npy").shape[0]
    pos = np.load(tmp_path / "work" / "entities" / "P.npz")["pos"].reshape(-1, 3)
    _, vid = np.unique(np.round(pos, 7), axis=0, return_inverse=True)
    lab = islands.uv_islands(vid.reshape(-1, 3), uv)
    # small_islands asks for 1.5 times the least size: under that factor, an island has it.
    tri = pos.reshape(-1, 3, 3)
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    small = islands.small_islands(lab, uv, size, area < 1e-6, 6.0, 3.0)  # as the bake skips
    under = {i: f for i, f in small.items() if f >= 1.5}
    assert not under, f"{len(under)} of {lab.max() + 1} islands under the least size on {size} px"


@pytest.mark.parametrize("term", ["cap", "texels_per_m_asked"])
def test_a_layout_made_for_another_cap_or_density_is_laid_out_again(fake_blender, tmp_path, term):
    world = write_world(tmp_path)
    engine, plugin = _plugin(world)
    try:
        run.bake(plugin, blender=fake_blender())
    finally:
        engine.shutdown()
    path = tmp_path / "room.bake" / "bake.json"
    meta = json.loads(path.read_text())
    meta["entities"]["P"][term] *= 2  # as made under another cap or density
    path.write_text(json.dumps(meta))
    engine, plugin = _plugin(world)
    try:
        summary = run.bake(plugin, blender=fake_blender())
    finally:
        engine.shutdown()
    assert sorted(summary["uv_reused"]) == ["floor", "shell"]


@pytest.mark.skipif(bool(_NO_BLENDER), reason=_NO_BLENDER or "Blender runs here")
def test_every_entity_occluder_and_emitter_is_in_the_scene_where_it_is(tmp_path):
    """Baking the floor alone, the shell around it, an occluder and an emitter cast and bounce its
    light: each holds its corners where they are, the two 5 um apart among them."""
    import os
    import subprocess

    from test_bake_export import room

    fine = _FINE.replace('name="fine"', 'name="{n}"')
    xml = room().replace(
        "<asset>",
        "<asset>"
        + fine.format(n="fine")
        + fine.format(n="fine_occ")
        + fine.format(n="fine_glow")
        + '<material name="fine_lamp" emission="1" rgba="1 1 1 1"/>',
        1,
    )
    xml = xml.replace(
        "<worldbody>",
        '<worldbody><geom name="fine" type="mesh" mesh="fine" pos="-0.000002 -1.0000015 0.5"/>'
        '<body name="fine_arm" pos="0.5 0.5 0.5"><joint name="fine_hinge" type="hinge"/>'
        '<geom name="fine_occ" type="mesh" mesh="fine_occ" pos="-0.000002 -0.0000015 0"/></body>'
        '<geom name="fine_glow" type="mesh" mesh="fine_glow" material="fine_lamp" '
        'pos="-0.500002 0.4999985 2.0"/>',
        1,
    )
    world = write_world(
        tmp_path, xml=xml, texels_per_m={"shell": 8, "floor": 16, "props": 60}, samples=1
    )
    engine, plugin = _plugin(world)
    try:
        work = tmp_path / "work"
        run.write_work(plugin.analysis, work)
    finally:
        engine.shutdown()
    (tmp_path / "driver.py").write_text(_DUMP_AT_EXIT)
    exe, _version = find_blender()
    env = dict(os.environ, BAKE_SCRIPT=run.blender_script(), BAKE_DUMP=str(tmp_path / "dump.json"))
    cmd = [exe, "-b", "--factory-startup", "--python", str(tmp_path / "driver.py"), "--"]
    cmd += ["--work", str(work), "--out", str(tmp_path / "out"), "--entities", "floor"]
    proc = subprocess.run(cmd + ["--threads", "2"], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    dumped = json.loads((tmp_path / "dump.json").read_text())
    sources = {
        "shell": work / "entities" / "shell.npz",
        "occluders": work / "occluders.npz",
        "emitters": work / "emitters.npz",
    }
    for name, path in sources.items():
        corners = np.load(path)["pos"].reshape(-1, 3).astype(np.float32)
        distinct = np.unique(corners, axis=0)
        welded = np.unique(np.round(distinct.astype(np.float64), 5), axis=0)
        assert len(welded) < len(distinct), f"{name}: no two corners the weld makes one"
        held = {tuple(v) for v in np.array(dumped[name], np.float32)}
        assert {tuple(c) for c in distinct} <= held, f"{name}: a corner moved"


@pytest.mark.skipif(bool(_NO_BLENDER), reason=_NO_BLENDER or "Blender runs here")
def test_faces_laid_out_apart_in_a_settling_round_are_counted(tmp_path, monkeypatch):
    """bake.json counts the faces laid out apart, as its docs say: every face of the prop is, in
    the round where all of them share."""
    _sharing_script(
        tmp_path,
        monkeypatch,
        "    if CALLS[ob.name] <= 1:\n        out[:] = True\n    return out\n",
    )
    # Under a cap of the smallest map, the prop's map is at its cap from the first: the layout of
    # that round is the one kept, not laid out again larger.
    world = write_world(
        tmp_path, texels_per_m={"shell": 8, "floor": 16, "props": 4}, prop_cap=64, samples=1
    )
    _bake(world, device="cpu", jobs=1)
    entry = json.loads((tmp_path / "room.bake" / "bake.json").read_text())["entities"]["P"]
    assert entry["times"]["capped"] == entry["size"]
    assert entry["times"]["faces_overlapping"] == entry["triangles"]


def test_a_two_sided_floor_is_pushed_apart_across_the_maps_its_sides_lie_in(tmp_path):
    """A two-sided sheet on the floor: its top is the floor's light map, its underside the
    shell's; Blender still gets the two sides apart."""
    from test_bake_export import room

    xml = room().replace("<asset>", "<asset>" + _SHEET, 1)
    xml = xml.replace(
        "<worldbody>",
        '<worldbody><geom name="sheet" type="mesh" mesh="sheet" pos="0 -1 0" contype="0" '
        'conaffinity="0"/>',
        1,
    )
    world = write_world(tmp_path, xml=xml)
    engine, plugin = _plugin(world)
    try:
        export = plugin.analysis.export
        run.write_work(plugin.analysis, tmp_path / "work")
    finally:
        engine.shutdown()
    index = [i for i, r in enumerate(export.geoms) if r.name == "sheet"][0]
    heights = {}
    for name in ("floor", "shell"):
        mine = export.entities[name].geom == index
        assert mine.any(), f"no side of the sheet in {name}"
        baked = np.load(tmp_path / "work" / "entities" / f"{name}.npz")["pos"][mine]
        heights[name] = sorted(np.unique(np.round(baked[..., 2], 6)))
    assert heights == {"floor": [0.0005], "shell": [-0.0005]}


def _drawn_stats(world, cache=True):
    from test_assets import model_signature

    from roqsim.plugins.baked_lighting import BakedLightingPlugin

    overrides = {"components": {"baked_lighting": {"cache": cache}}}
    engine = Engine(load_config(str(world), overrides), preview=True)
    engine.setup()
    try:
        assert [c["code"] for c in engine.ctx.conditions][-1] == "bake_used"
        (plugin,) = [p for p in engine.plugins if isinstance(p, BakedLightingPlugin)]
        return model_signature(engine.ctx.model), plugin.compose_stats
    finally:
        engine.shutdown()


def test_without_store_composed_the_bake_has_no_composed_textures(fake_blender, tmp_path):
    world = write_world(tmp_path)
    summary = _bake(world, blender=fake_blender())
    meta = json.loads((tmp_path / "room.bake" / "bake.json").read_text())
    assert "composed" not in meta and summary["composed_bytes"] == 0
    assert not list((tmp_path / "room.bake").glob("*.composed.webp"))


def test_store_composed_keeps_what_a_load_would_compose(fake_blender, tmp_path, monkeypatch):
    """With store_composed the bake holds every light map's composed texture, counted in its size,
    and a load reads them, drawing what composing draws."""
    from roqsim.bake import compose as compose_module

    world = write_world(tmp_path, store_composed=True)
    summary = _bake(world, blender=fake_blender())
    root = tmp_path / "room.bake"
    meta = json.loads((root / "bake.json").read_text())
    assert meta["composed"]["version"] == compose_module.COMPOSE_VERSION
    files = sorted(p.name for p in root.glob("*.composed.webp"))
    assert files == sorted(f"{e}.composed.webp" for e in meta["entities"])
    assert summary["composed_bytes"] == sum((root / f).stat().st_size for f in files)
    assert meta["bytes"] == sum(p.stat().st_size for p in root.iterdir() if p.name != "bake.json")
    assert "compose_s" in summary["times"]
    stored, stats = _drawn_stats(world, cache=False)
    assert stats["composed"]["composed"] == 0
    monkeypatch.setattr(compose_module, "COMPOSE_VERSION", compose_module.COMPOSE_VERSION + 1)
    composed, stats = _drawn_stats(world, cache=False)
    assert stats["composed"]["stored"] == 0
    assert stored == composed


def test_a_bake_over_max_mb_with_its_composed_textures_writes_them_without_blender_once_raised(
    fake_blender, tmp_path, monkeypatch
):
    """The composed textures count in max_mb: a bake its light maps alone would fit is refused with
    them, naming them, its passes kept; with max_mb raised it encodes and composes, without
    Blender."""
    world = write_world(tmp_path, max_mb=5.0)
    work, calls = tmp_path / "work", tmp_path / "calls"
    monkeypatch.setenv("FAKE_BLENDER_NOISE", "1.0")
    monkeypatch.setenv("FAKE_BLENDER_CALLS", str(calls))
    light_only = _bake(world, blender=fake_blender(), work=tmp_path / "work0")["bytes"]
    world = write_world(tmp_path, max_mb=light_only / 1e6 * 1.01, store_composed=True)
    with pytest.raises(
        BakeRunError,
        match=r"MB of it composed textures\), over max_mb .*composed\.webp.*store_composed: false"
        r".*with max_mb raised it only encodes and composes them, without baking",
    ):
        _bake(world, blender=fake_blender(), work=work)
    processes = len(_calls(calls))
    world = write_world(tmp_path, max_mb=50.0, store_composed=True)
    said = []
    summary = _bake(world, blender=fake_blender(), work=work, log=said.append)
    assert len(_calls(calls)) == processes, "Blender ran again"
    assert any("encoding only" in s for s in said)
    assert summary["composed_bytes"] > 0


def test_a_rebake_without_the_key_removes_the_composed_textures(fake_blender, tmp_path):
    world = write_world(tmp_path, store_composed=True)
    _bake(world, blender=fake_blender())
    assert list((tmp_path / "room.bake").glob("*.composed.webp"))
    world = write_world(tmp_path)
    _bake(world, blender=fake_blender())
    assert not list((tmp_path / "room.bake").glob("*.composed.webp"))
    assert "composed" not in json.loads((tmp_path / "room.bake" / "bake.json").read_text())


def test_the_size_estimate_counts_composed_textures(fake_blender, tmp_path):
    """With store_composed the estimate adds each light map's composed texels at the most, at the
    default rate for a world baked before without them and at what its last bake's took, per class of
    surface, once it has some. At the least, which refuses a bake, it adds nothing."""
    from roqsim.bake.compose import detail_upscale

    world = write_world(tmp_path, store_composed=True)
    engine, plugin = _plugin(world)
    try:
        root, export = plugin.root, plugin.analysis.export
        fine = {
            n: float(
                e.size
                * detail_upscale(e.pos, e.uv1, e.mat, export.materials, export.textures, e.size)
            )
            ** 2
            for n, e in export.entities.items()
        }
        low0, high0, per0 = run.estimate_bytes(plugin.analysis, root)
        low, high, per = run.estimate_bytes(plugin.analysis, root, store_composed=True)
        assert high == pytest.approx(high0 + run.COMPOSED_BYTES_PER_TEXEL * sum(fine.values()))
        assert low == low0 and per == per0
        run.bake(plugin, blender=fake_blender())
        meta = json.loads((root / "bake.json").read_text())
        stored = sum(
            (root / e["composed"]["file"]).stat().st_size for e in meta["entities"].values()
        )
        # The same world again: each class takes what it took, so the most is that and the slack.
        assert {n: float(e["composed"]["size"]) ** 2 for n, e in meta["entities"].items()} == fine
        low0, high0, _ = run.estimate_bytes(plugin.analysis, root)
        low, high, _ = run.estimate_bytes(plugin.analysis, root, store_composed=True)
        assert low == low0
        assert high == pytest.approx(high0 + stored * run.RATE_SLACK, rel=1e-6)
    finally:
        engine.shutdown()


def test_a_refusal_before_blender_judges_the_light_maps_alone(fake_blender, tmp_path):
    """Leaving the composed textures out would not help there, so it does not say so."""
    said = []
    for store_composed in (False, True):
        world = write_world(tmp_path, max_mb=0.01, store_composed=store_composed)
        with pytest.raises(BakeRunError, match="at least") as err:
            _bake(world, blender=fake_blender())
        said.append(str(err.value))
    assert said[0] == said[1] and "store_composed" not in said[0]


@pytest.mark.parametrize("size", [None, "x", [1], -3])
def test_a_damaged_composed_record_does_not_stop_the_next_bake(fake_blender, tmp_path, size):
    """The estimate measures the last bake's composed textures; a record that is none, or whose
    size is none, measures nothing, and baking again writes it whole."""
    world = write_world(tmp_path, store_composed=True)
    _bake(world, blender=fake_blender())
    path = tmp_path / "room.bake" / "bake.json"
    whole = json.loads(path.read_text())
    meta = json.loads(path.read_text())
    first, second, *_ = meta["entities"].values()
    first["composed"]["size"] = size
    second["composed"] = ["not a record"]
    path.write_text(json.dumps(meta))
    _bake(world, blender=fake_blender())
    again = json.loads(path.read_text())["entities"]
    assert {n: e["composed"] for n, e in again.items()} == {
        n: e["composed"] for n, e in whole["entities"].items()
    }


def test_compose_only_adds_the_composed_textures_and_leaves_the_light_maps(
    fake_blender, tmp_path, monkeypatch, capsys
):
    """A bake made without them gains its composed textures without Blender: its light maps and its
    fingerprint stay byte for byte, and a load then reads what a bake with store_composed holds."""
    world = write_world(tmp_path)
    _bake(world, blender=fake_blender())
    root = tmp_path / "room.bake"
    before = {p.name: p.read_bytes() for p in root.iterdir() if p.name != "bake.json"}
    old = json.loads((root / "bake.json").read_text())
    world = write_world(tmp_path, store_composed=True)
    monkeypatch.setenv("BLENDER", str(tmp_path / "no-blender"))
    assert run.main([str(world), "--compose-only"]) == 0
    summary = json.loads(capsys.readouterr().out)
    after = {p.name: p.read_bytes() for p in root.iterdir() if p.name != "bake.json"}
    assert {n: b for n, b in after.items() if not n.endswith(".composed.webp")} == before
    meta = json.loads((root / "bake.json").read_text())
    assert meta["fingerprint"] == old["fingerprint"] and meta["digest"] == old["digest"]
    assert summary["composed_bytes"] == sum(
        len(b) for n, b in after.items() if n.endswith(".composed.webp")
    )
    assert meta["bytes"] == sum(len(b) for b in after.values())
    _, stats = _drawn_stats(world, cache=False)
    assert stats["composed"] == {"stored": 3, "composed": 0, "why": {}}
    # And what it wrote is what the bake writes with the key on.
    composed_only = {n: b for n, b in after.items() if n.endswith(".composed.webp")}
    _bake(world, blender=fake_blender())
    rebaked = {p.name: p.read_bytes() for p in root.glob("*.composed.webp")}
    assert rebaked == composed_only


def _compose_only(world):
    engine, plugin = _plugin(world)
    try:
        return run.compose_only(plugin)
    finally:
        engine.shutdown()


def test_composed_textures_a_stopped_compose_only_left_are_not_read(
    fake_blender, tmp_path, monkeypatch
):
    """--compose-only stopped after its textures and before bake.json: the records there are the
    last bake's, which the new files do not match, so a load composes each light map, with a warning,
    and draws what composing draws."""
    from roqsim.bake import compose, store

    world = write_world(tmp_path, store_composed=True)
    _bake(world, blender=fake_blender())
    want, stats = _drawn_stats(world, cache=False)
    assert stats["composed"]["stored"] == 3
    real = compose.compose_bake

    def other_textures(*args, **kwargs):
        files, records = real(*args, **kwargs)
        sizes = {records[n]["file"]: records[n]["size"] for n in records}
        gray = {
            f: store.encode_composed(np.full((s, s, 3), 90, np.uint8)) for f, s in sizes.items()
        }
        return gray, records

    def stop(*_):
        raise KeyboardInterrupt

    monkeypatch.setattr(compose, "compose_bake", other_textures)
    monkeypatch.setattr(store, "_write_meta", stop)
    with pytest.raises(KeyboardInterrupt):
        _compose_only(world)
    monkeypatch.undo()
    got, stats = _drawn_stats(world, cache=False)
    assert got == want
    assert stats["composed"] == {
        "stored": 0,
        "composed": 3,
        "why": {"a composed texture cannot be read": 3},
    }


@pytest.mark.parametrize("writer", ["compose-only", "bake"])
def test_a_bake_json_the_disk_cannot_hold_draws_no_other_light(
    fake_blender, tmp_path, monkeypatch, writer
):
    """A full disk while bake.json is written leaves no part of one. --compose-only changed no light
    map, so the one there was stays and the bake loads as before; a bake replaced them, so it leaves
    none: the world is drawn unbaked and says so, not with new light maps under the old scales."""
    import errno

    world = write_world(tmp_path, store_composed=True)
    _bake(world, blender=fake_blender())
    root = tmp_path / "room.bake"
    old = (root / "bake.json").read_bytes()
    write_text = Path.write_text

    def full(self, text, *args, **kwargs):
        if self.name.startswith("bake.json"):
            write_text(self, text[: len(text) // 2], *args, **kwargs)
            raise OSError(errno.ENOSPC, "No space left on device")
        return write_text(self, text, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", full)
    with pytest.raises(OSError, match="No space left"):
        if writer == "compose-only":
            _compose_only(world)
        else:
            _bake(world, blender=fake_blender())
    monkeypatch.undo()
    left = sorted(p.name for p in root.iterdir() if p.name.startswith("bake.json"))
    if writer == "bake":
        assert left == []
        engine = Engine(load_config(str(world)), preview=True)
        try:
            engine.setup()
            assert [c["code"] for c in engine.ctx.conditions] == ["bake_missing"]
        finally:
            engine.shutdown()
        return
    assert left == ["bake.json"] and (root / "bake.json").read_bytes() == old
    _, stats = _drawn_stats(world, cache=False)
    assert stats["composed"]["stored"] == 3


@pytest.mark.parametrize("case", ["key off", "no bake", "stale", "partial"])
def test_compose_only_refuses_a_world_it_cannot_compose_whole(fake_blender, tmp_path, capsys, case):
    if case != "no bake":
        _bake(write_world(tmp_path), blender=fake_blender())
    world = write_world(tmp_path, store_composed=case != "key off")
    if case == "stale":
        xml = (tmp_path / "room.xml").read_text()
        (tmp_path / "room.xml").write_text(
            xml.replace(
                '<body name="P/table" pos="0.5 0.5 0">', '<body name="P/table" pos="0.7 0.5 0">'
            )
        )
    elif case == "partial":
        world.write_text(world.read_text() + "  - ceiling: {keep: false, above_z: 2.495}\n")
    says = {
        "key off": "store_composed is false",
        "no bake": "no bake at",
        "stale": "is stale",
        "partial": "not in the world as it loads",
    }[case]
    assert run.main([str(world), "--compose-only"]) == 1
    assert says in capsys.readouterr().err
    assert not list((tmp_path / "room.bake").glob("*.composed.webp"))
