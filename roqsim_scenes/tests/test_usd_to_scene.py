"""usd-to-scene against small stages written here: units, per-face materials, MDL, hidden prims."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(shutil.which("blender") is None, reason="needs Blender on PATH")

#: The roqsim command of the Python running the tests, whether or not its venv is on PATH.
_ROQSIM = [sys.executable, "-m", "roqsim.commands"]

_QUAD = """
    def Mesh "{name}" ({api})
    {{
        int[] faceVertexCounts = [3, 3]
        int[] faceVertexIndices = [0, 1, 2, 0, 2, 3]
        point3f[] points = [(0, 0, 0), (100, 0, 0), (100, 50, 0), (0, 50, 0)]
        {extra}
    }}"""

_MATERIALS = """
    def Scope "Looks"
    {
        def Material "Red"
        {
            token outputs:surface.connect = </W/Looks/Red/S.outputs:surface>
            def Shader "S"
            {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = (0.8, 0.1, 0.1)
                token outputs:surface
            }
        }
        def Material "Sheet"
        {
            token outputs:mdl:surface.connect = </W/Looks/Sheet/S.outputs:out>
            def Shader "S"
            {
                uniform token info:implementationSource = "sourceAsset"
                uniform asset info:mdl:sourceAsset = @OmniSurface.mdl@
                uniform token info:mdl:sourceAsset:subIdentifier = "OmniSurface"
                color3f inputs:diffuse_reflection_color = (0.2, 0.4, 0.6)
                token outputs:out
            }
        }
        def Material "Chrome"
        {
            token outputs:mdl:surface.connect = </W/Looks/Chrome/S.outputs:out>
            def Shader "S"
            {
                uniform token info:implementationSource = "sourceAsset"
                uniform asset info:mdl:sourceAsset = @https://example.com/Chrome.mdl@
                uniform token info:mdl:sourceAsset:subIdentifier = "Chrome"
                token outputs:out
            }
        }
    }"""


def _stage(path: Path, meters_per_unit: float | None, body: str) -> Path:
    unit = f"    metersPerUnit = {meters_per_unit}\n" if meters_per_unit is not None else ""
    path.write_text(f'#usda 1.0\n(\n{unit}    upAxis = "Z"\n)\n\ndef Xform "W"\n{{{body}\n}}\n')
    return path


def _subset(name: str, faces: str, material: str) -> str:
    return f"""
        def GeomSubset "{name}" (prepend apiSchemas = ["MaterialBindingAPI"])
        {{
            uniform token elementType = "face"
            uniform token familyName = "materialBind"
            int[] indices = [{faces}]
            rel material:binding = </W/Looks/{material}>
        }}"""


def _bind(material: str) -> str:
    return f"rel material:binding = </W/Looks/{material}>"


def _import(tmp_path: Path, usd: Path, *extra: str) -> dict:
    out = tmp_path / "scene"
    cmd = [
        *_ROQSIM,
        "scenes",
        "usd-to-scene",
        str(usd),
        str(out),
        "t",
        *extra,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    manifest = json.loads((out / "scene.json").read_text())
    manifest["_log"] = proc.stdout
    manifest["_dir"] = out
    return manifest


def _verts(scene_dir: Path, entry: dict) -> list[list[float]]:
    lines = (scene_dir / entry["mesh"]).read_text().splitlines()
    return [[float(v) for v in ln.split()[1:]] for ln in lines if ln.startswith("v ")]


def test_the_stage_unit_scales_the_scene(tmp_path):
    """A stage in metres stays in metres; one that authors no unit is centimetres, USD's fallback."""
    body = _QUAD.format(name="Q", api="", extra="")
    metres = _import(tmp_path / "m", _stage(tmp_path / "m.usda", 1.0, body))
    assert metres["unit_scale"] == 1.0 and metres["unit_scale_from"] == "metersPerUnit"
    assert metres["bounds_max"][:2] == [100.0, 50.0]
    assert metres["version"] == 1  # nothing double-sided: readable by any bake
    (tmp_path / "c").mkdir()
    cm = _import(tmp_path / "c", _stage(tmp_path / "c.usda", None, body))
    assert cm["unit_scale"] == 0.01 and cm["bounds_max"][:2] == [1.0, 0.5]


def test_unit_scale_overrides_the_stage(tmp_path):
    usd = _stage(tmp_path / "m.usda", 1.0, _QUAD.format(name="Q", api="", extra=""))
    scene = _import(tmp_path, usd, "--unit-scale", "0.001")
    assert scene["unit_scale_from"] == "--unit-scale" and scene["bounds_max"][:2] == [0.1, 0.05]


def test_positions_keep_single_precision(tmp_path):
    """A coordinate below a micrometre survives: the OBJ is not rounded to six decimals."""
    body = _QUAD.format(name="Q", api="", extra="").replace("100,", "0.12345678,")
    scene = _import(tmp_path, _stage(tmp_path / "m.usda", 1.0, body))
    xs = sorted(v[0] for v in _verts(scene["_dir"], scene["objects"][0]))
    assert xs[-1] == pytest.approx(0.12345678, abs=1e-8)


def test_each_material_of_a_mesh_is_an_object_of_its_own(tmp_path):
    """Two face subsets bound to two materials: two objects, one triangle each, each its colour."""
    extra = _subset("a", "0", "Red") + _subset("b", "1", "Sheet")
    api = 'prepend apiSchemas = ["MaterialBindingAPI"]'
    scene = _import(
        tmp_path,
        _stage(tmp_path / "m.usda", 1.0, _MATERIALS + _QUAD.format(name="Q", api=api, extra=extra)),
    )
    by_mat = {o["material"]: o for o in scene["objects"]}
    assert set(by_mat) == {"Red", "Sheet"}
    assert all(o["triangles"] == 1 for o in scene["objects"])
    assert by_mat["Red"]["rgba_from"] == "preview" and by_mat["Red"]["rgba"][:3] == pytest.approx(
        [0.8, 0.1, 0.1], abs=1e-3
    )
    sheet = by_mat["Sheet"]
    assert sheet["mdl"] == "OmniSurface.mdl" and sheet["rgba_from"] == "mdl-input"
    assert sheet["rgba"] == pytest.approx([0.2, 0.4, 0.6, 1.0], abs=1e-4)
    assert "'Sheet' (OmniSurface.mdl) cannot be carried" in scene["_log"]


def test_an_mdl_material_without_a_colour_takes_the_stated_stand_in(tmp_path):
    api = 'prepend apiSchemas = ["MaterialBindingAPI"]'
    usd = _stage(
        tmp_path / "m.usda",
        1.0,
        _MATERIALS + _QUAD.format(name="Q", api=api, extra=_bind("Chrome")),
    )
    plain = _import(tmp_path / "a", usd)["objects"][0]
    assert plain["mdl"] == "Chrome.mdl" and plain["rgba_from"] == "default"
    stated = _import(tmp_path / "b", usd, "--material-rgba", "Chrome=0.5,0.5,0.55")["objects"][0]
    assert stated["rgba_from"] == "--material-rgba" and stated["rgba"] == [0.5, 0.5, 0.55, 1.0]


def test_a_hidden_mesh_is_listed_not_drawn(tmp_path):
    body = _QUAD.format(name="Q", api="", extra="") + _QUAD.format(
        name="Lid", api="", extra='token visibility = "invisible"'
    )
    scene = _import(tmp_path, _stage(tmp_path / "m.usda", 1.0, body))
    assert [o["name"] for o in scene["objects"]] == ["Q"]
    assert scene["hidden"] == [{"prim": "/W/Lid", "triangles": 2}]


def test_a_double_sided_mesh_says_so_and_is_counted(tmp_path):
    body = _QUAD.format(name="Two", api="", extra="uniform bool doubleSided = 1") + _QUAD.format(
        name="One", api="", extra=""
    )
    scene = _import(tmp_path, _stage(tmp_path / "m.usda", 1.0, body))
    by_name = {o["name"]: o for o in scene["objects"]}
    assert by_name["Two"].get("double_sided") is True and "double_sided" not in by_name["One"]
    assert "1 of 2 object(s) are double-sided" in scene["_log"]


def _faces(scene_dir: Path, entry: dict) -> list[tuple[int, int, int, int]]:
    """Each face's three corner positions' indices and its first corner's normal index."""
    out = []
    for ln in (scene_dir / entry["mesh"]).read_text().splitlines():
        if ln.startswith("f "):
            corners = [c.split("/") for c in ln.split()[1:]]
            out.append((*(int(c[0]) - 1 for c in corners), int(corners[0][2]) - 1))
    return out


def test_a_mirrored_mesh_keeps_each_face_wound_with_its_normal(tmp_path):
    """A transform of negative determinant turns the faces round; the OBJ winds them back."""
    import numpy as np

    body = (
        """
    def Xform "Mirror"
    {
        double3 xformOp:scale = (-1, 1, 1)
        uniform token[] xformOpOrder = ["xformOp:scale"]
"""
        + _QUAD.format(name="Q", api="", extra="")
        + "\n    }"
    )
    scene = _import(tmp_path, _stage(tmp_path / "m.usda", 1.0, body))
    entry = scene["objects"][0]
    lines = (scene["_dir"] / entry["mesh"]).read_text().splitlines()
    v = np.array([[float(x) for x in ln.split()[1:]] for ln in lines if ln.startswith("v ")])
    vn = np.array([[float(x) for x in ln.split()[1:]] for ln in lines if ln.startswith("vn ")])
    for a, b, c, n in _faces(scene["_dir"], entry):
        assert np.cross(v[b] - v[a], v[c] - v[a]) @ vn[n] > 0


def test_faces_are_split_by_the_materialbind_subsets_of_the_stage(tmp_path):
    """Faces in no subset take the mesh's own binding; a subset of another family binds nothing;
    a face two subsets claim takes the first, and the mesh is reported."""
    other = _subset("look", "0, 1", "Sheet").replace('"materialBind"', '"partition"')
    extra = _bind("Sheet") + _subset("a", "0", "Red") + _subset("b", "0", "Chrome") + other
    api = 'prepend apiSchemas = ["MaterialBindingAPI"]'
    scene = _import(
        tmp_path,
        _stage(tmp_path / "m.usda", 1.0, _MATERIALS + _QUAD.format(name="Q", api=api, extra=extra)),
    )
    by_mat = {o["material"]: o["triangles"] for o in scene["objects"]}
    assert by_mat == {"Red": 1, "Sheet": 1}
    assert scene["overlapping_subsets"] == [{"prim": "/W/Q", "subsets": ["b"]}]
    assert "claim faces an earlier subset claims" in scene["_log"]


def test_two_materials_of_one_name_stay_two(tmp_path):
    """An MDL material and a preview one, both named Paint: each part is drawn with its own."""
    looks = """
    def Scope "A"
    {
        def Material "Paint"
        {
            token outputs:surface.connect = </W/A/Paint/S.outputs:surface>
            def Shader "S"
            {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = (0.1, 0.8, 0.1)
                token outputs:surface
            }
        }
    }
    def Scope "B"
    {
        def Material "Paint"
        {
            token outputs:mdl:surface.connect = </W/B/Paint/S.outputs:out>
            def Shader "S"
            {
                uniform token info:implementationSource = "sourceAsset"
                uniform asset info:mdl:sourceAsset = @OmniSurface.mdl@
                color3f inputs:diffuse_reflection_color = (0.3, 0.3, 0.9)
                token outputs:out
            }
        }
    }"""
    api = 'prepend apiSchemas = ["MaterialBindingAPI"]'
    body = (
        looks
        + _QUAD.format(name="P", api=api, extra="rel material:binding = </W/A/Paint>")
        + _QUAD.format(name="M", api=api, extra="rel material:binding = </W/B/Paint>")
    )
    scene = _import(tmp_path, _stage(tmp_path / "m.usda", 1.0, body))
    by_prim = {o["prim"]: o for o in scene["objects"]}
    assert by_prim["/W/P"]["rgba_from"] == "preview" and "mdl" not in by_prim["/W/P"]
    assert by_prim["/W/P"]["rgba"][:3] == pytest.approx([0.1, 0.8, 0.1], abs=1e-3)
    assert (
        by_prim["/W/M"]["mdl"] == "OmniSurface.mdl" and by_prim["/W/M"]["rgba_from"] == "mdl-input"
    )


def test_a_material_rgba_naming_no_material_is_an_error(tmp_path):
    usd = _stage(tmp_path / "m.usda", 1.0, _MATERIALS + _QUAD.format(name="Q", api="", extra=""))
    cmd = [*_ROQSIM, "scenes", "usd-to-scene", str(usd)]
    cmd += [str(tmp_path / "scene"), "t", "--material-rgba", "Chrom=0.5,0.5,0.5"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode != 0
    assert "names no material of the stage: Chrom" in proc.stdout + proc.stderr


def test_a_mesh_inside_an_instance_is_imported(tmp_path):
    body = (
        """
    def Xform "Proto"
    {"""
        + _QUAD.format(name="Q", api="", extra="")
        + """
    }
    def Xform "Copy" (instanceable = true; references = </W/Proto>)
    {
        double3 xformOp:translate = (0, 0, 5)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }"""
    )
    scene = _import(tmp_path, _stage(tmp_path / "m.usda", 1.0, body))
    assert sorted(o["prim"] for o in scene["objects"]) == ["/W/Copy/Q", "/W/Proto/Q"]


def test_double_sided_is_matched_by_prim_path(tmp_path):
    """Two meshes of one name, one double-sided: each object says what its own prim says."""
    body = (
        '\n    def Xform "A"\n    {'
        + _QUAD.format(name="Q", api="", extra="uniform bool doubleSided = 1")
        + '\n    }\n    def Xform "B"\n    {'
        + _QUAD.format(name="Q", api="", extra="")
        + "\n    }"
    )
    scene = _import(tmp_path, _stage(tmp_path / "m.usda", 1.0, body))
    by_prim = {o["prim"]: o for o in scene["objects"]}
    assert by_prim["/W/A/Q"].get("double_sided") is True
    assert "double_sided" not in by_prim["/W/B/Q"]
    assert scene["version"] == 3  # an object's double_sided came with manifest version 3


def _red() -> str:
    """One preview material, Red, for a stage that holds no other."""
    return """
    def Scope "Looks"
    {
        def Material "Red"
        {
            token outputs:surface.connect = </W/Looks/Red/S.outputs:surface>
            def Shader "S"
            {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = (0.8, 0.1, 0.1)
                token outputs:surface
            }
        }
    }"""


def test_a_gprim_is_imported_as_its_own_object(tmp_path):
    """Blender turns a Cube or a Sphere into a mesh, which carries no tag of its prim."""
    body = (
        _red()
        + """
    def Cube "Box" (prepend apiSchemas = ["MaterialBindingAPI"])
    {
        double size = 2
        double3 xformOp:translate = (1, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        rel material:binding = </W/Looks/Red>
    }
    def Xform "Holder"
    {
        def Sphere "Ball"
        {
            double radius = 0.5
        }
    }"""
        + _QUAD.format(name="Q", api="", extra="")
    )
    scene = _import(tmp_path, _stage(tmp_path / "g.usda", 1.0, body))
    by_prim = {o["prim"]: o for o in scene["objects"]}
    assert set(by_prim) == {"/W/Box", "/W/Holder/Ball", "/W/Q"}
    box = by_prim["/W/Box"]
    assert box["rgba"] == [0.8, 0.1, 0.1, 1.0] and box["rgba_from"] == "preview"
    xs = [v[0] for v in _verts(scene["_dir"], box)]
    assert min(xs) == pytest.approx(0.0) and max(xs) == pytest.approx(2.0)
    assert by_prim["/W/Holder/Ball"]["rgba_from"] == "default"
    assert "double_sided" not in box


def test_a_double_sided_gprim_says_so(tmp_path):
    body = '\n    def Cube "Box"\n    {\n        uniform bool doubleSided = 1\n    }'
    scene = _import(tmp_path, _stage(tmp_path / "g2.usda", 1.0, body))
    (box,) = scene["objects"]
    assert box["prim"] == "/W/Box" and box.get("double_sided") is True


def test_an_animated_transform_is_read_at_the_time_the_stage_gives(tmp_path):
    """The tagging layer keeps the stage's time codes per second: at 60, its samples are not read
    as if at 24. The stage is read at its start time code, 30, where x = 5."""
    usd = tmp_path / "d_geo.usda"
    usd.write_text(
        """#usda 1.0
(
    metersPerUnit = 1
    upAxis = "Z"
    timeCodesPerSecond = 60
    framesPerSecond = 60
    startTimeCode = 30
    endTimeCode = 90
)
def Xform "W"
{
    def Mesh "M"
    {
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
        double3 xformOp:translate.timeSamples = {0: (0, 0, 0), 30: (5, 0, 0), 90: (9, 0, 0)}
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }
}
"""
    )
    scene = _import(tmp_path, usd)
    (entry,) = scene["objects"]
    assert min(v[0] for v in _verts(scene["_dir"], entry)) == pytest.approx(5.0, abs=1e-6)


_IFACE = """
    def Scope "Looks"
    {
        def Material "Iface"
        {
            color3f inputs:baseColor = (0.1, 0.7, 0.2)
            float inputs:alpha = 0.5
            token outputs:surface.connect = </W/Looks/Iface/S.outputs:surface>
            def Shader "S"
            {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor.connect = </W/Looks/Iface.inputs:baseColor>
                float inputs:opacity.connect = </W/Looks/Iface.inputs:alpha>
                token outputs:surface
            }
        }
        def Material "Textured"
        {
            token outputs:surface.connect = </W/Looks/Textured/S.outputs:surface>
            def Shader "S"
            {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor.connect = </W/Looks/Textured/T.outputs:rgb>
                token outputs:surface
            }
            def Shader "T"
            {
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @wood.png@
                float3 outputs:rgb
            }
        }
        def Material "Pbr"
        {
            color3f inputs:tint = (0.3, 0.2, 0.1)
            token outputs:surface.connect = </W/Looks/Pbr/S.outputs:out>
            def Shader "S"
            {
                uniform token info:implementationSource = "sourceAsset"
                uniform asset info:mdl:sourceAsset = @OmniPBR.mdl@
                uniform token info:mdl:sourceAsset:subIdentifier = "OmniPBR"
                color3f inputs:diffuse_color_constant.connect = </W/Looks/Pbr.inputs:tint>
                token outputs:out
            }
        }
    }"""


def test_a_colour_is_read_where_its_connections_lead(tmp_path):
    """A preview surface's inputs and an MDL shader's colour on the material's interface are read
    there; one a texture computes has no colour to read and takes the grey, not as `preview`. The
    MDL shader on the universal output is named as MDL."""
    body = (
        _IFACE
        + _QUAD.format(
            name="A", api='prepend apiSchemas = ["MaterialBindingAPI"]', extra=_bind("Iface")
        )
        + _QUAD.format(
            name="B", api='prepend apiSchemas = ["MaterialBindingAPI"]', extra=_bind("Textured")
        )
        + _QUAD.format(
            name="C", api='prepend apiSchemas = ["MaterialBindingAPI"]', extra=_bind("Pbr")
        )
    )
    scene = _import(tmp_path, _stage(tmp_path / "c_iface.usda", 1.0, body))
    by_prim = {o["prim"]: o for o in scene["objects"]}
    a, b, c = (by_prim[f"/W/{n}"] for n in "ABC")
    assert a["rgba"] == [0.1, 0.7, 0.2, 0.5] and a["rgba_from"] == "preview"
    assert b["rgba_from"] == "default" and b["material"] == "Textured"
    assert c["mdl"] == "OmniPBR.mdl" and c["rgba_from"] == "mdl-input"
    assert c["rgba"] == [0.3, 0.2, 0.1, 1.0]


_PBR = """
    def Scope "Looks"
    {
        def Material "Steel"
        {
            float inputs:shine = 0.2
            token outputs:surface.connect = </W/Looks/Steel/S.outputs:surface>
            def Shader "S"
            {
                uniform token info:id = "UsdPreviewSurface"
                float inputs:metallic = 1
                float inputs:roughness.connect = </W/Looks/Steel.inputs:shine>
                token outputs:surface
            }
        }
        def Material "Paint"
        {
            token outputs:surface.connect = </W/Looks/Paint/S.outputs:surface>
            def Shader "S"
            {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = (0.2, 0.3, 0.4)
                token outputs:surface
            }
        }
        def Material "Sheet"
        {
            token outputs:mdl:surface.connect = </W/Looks/Sheet/S.outputs:out>
            def Shader "S"
            {
                uniform token info:implementationSource = "sourceAsset"
                uniform asset info:mdl:sourceAsset = @OmniSurface.mdl@
                uniform token info:mdl:sourceAsset:subIdentifier = "OmniSurface"
                float inputs:metalness = 1
                float inputs:specular_reflection_roughness = 0.4
                token outputs:out
            }
        }
        def Material "Pbr"
        {
            token outputs:surface.connect = </W/Looks/Pbr/S.outputs:out>
            def Shader "S"
            {
                uniform token info:implementationSource = "sourceAsset"
                uniform asset info:mdl:sourceAsset = @OmniPBR.mdl@
                uniform token info:mdl:sourceAsset:subIdentifier = "OmniPBR"
                float inputs:metallic_constant = 0.5
                float inputs:reflection_roughness_constant = 0.3
                token outputs:out
            }
        }
        def Material "Chrome"
        {
            token outputs:mdl:surface.connect = </W/Looks/Chrome/S.outputs:out>
            def Shader "S"
            {
                uniform token info:implementationSource = "sourceAsset"
                uniform asset info:mdl:sourceAsset = @https://example.com/Chrome.mdl@
                uniform token info:mdl:sourceAsset:subIdentifier = "Chrome"
                token outputs:out
            }
        }
    }"""


def test_metallic_and_roughness_are_read_where_the_source_authors_them(tmp_path):
    """A preview surface's and an MDL shader's own inputs, read where their connections lead; a
    surface that leaves them to its fallback carries none; --material-pbr states them for an MDL
    material whose values the file does not hold, and wins."""
    api = 'prepend apiSchemas = ["MaterialBindingAPI"]'
    names = ("Steel", "Paint", "Sheet", "Pbr", "Chrome")
    body = _PBR + "".join(_QUAD.format(name=n, api=api, extra=_bind(n)) for n in names)
    usd = _stage(tmp_path / "pbr.usda", 1.0, body)
    scene = _import(tmp_path / "a", usd, "--material-pbr", "Chrome=1,0.15")
    by = {o["material"]: o for o in scene["objects"]}
    assert scene["version"] == 4
    pbr = {n: {k: by[n].get(k) for k in ("metallic", "roughness", "pbr_from")} for n in names}
    assert pbr == {
        "Steel": {"metallic": 1.0, "roughness": 0.2, "pbr_from": "preview"},
        "Paint": {"metallic": None, "roughness": None, "pbr_from": None},
        "Sheet": {"metallic": 1.0, "roughness": 0.4, "pbr_from": "mdl-input"},
        "Pbr": {"metallic": 0.5, "roughness": 0.3, "pbr_from": "mdl-input"},
        "Chrome": {"metallic": 1.0, "roughness": 0.15, "pbr_from": "--material-pbr"},
    }
    assert "'Chrome' (Chrome.mdl) cannot be carried" in scene["_log"]
    assert "metallic 1.0, roughness 0.15 (--material-pbr)" in scene["_log"]


def test_a_constant_a_map_weighs_in_beside_is_not_carried_and_one_outside_0_to_1_is_named(tmp_path):
    """OmniPBR draws a constant mixed with its map where the map is given and weighed: the constant
    is not what is drawn, so it is not carried; a value outside 0..1 is held and named."""
    looks = """
    def Scope "Looks"
    {
        def Material "Mapped"
        {
            token outputs:surface.connect = </W/Looks/Mapped/S.outputs:out>
            def Shader "S"
            {
                uniform token info:implementationSource = "sourceAsset"
                uniform asset info:mdl:sourceAsset = @OmniPBR.mdl@
                uniform token info:mdl:sourceAsset:subIdentifier = "OmniPBR"
                float inputs:metallic_constant = 1
                asset inputs:metallic_texture = @metal.png@
                float inputs:reflection_roughness_constant = 0.3
                asset inputs:reflectionroughness_texture = @rough.png@
                float inputs:reflection_roughness_texture_influence = 0
                token outputs:out
            }
        }
        def Material "Over"
        {
            token outputs:surface.connect = </W/Looks/Over/S.outputs:surface>
            def Shader "S"
            {
                uniform token info:id = "UsdPreviewSurface"
                float inputs:metallic = 1.5
                token outputs:surface
            }
        }
        def Material "Specular"
        {
            token outputs:surface.connect = </W/Looks/Specular/S.outputs:surface>
            def Shader "S"
            {
                uniform token info:id = "UsdPreviewSurface"
                int inputs:useSpecularWorkflow = 1
                float inputs:metallic = 1
                float inputs:roughness = 0.6
                token outputs:surface
            }
        }
    }"""
    api = 'prepend apiSchemas = ["MaterialBindingAPI"]'
    names = ("Mapped", "Over", "Specular")
    body = looks + "".join(_QUAD.format(name=n, api=api, extra=_bind(n)) for n in names)
    usd = _stage(tmp_path / "maps.usda", 1.0, body)
    scene = _import(tmp_path / "a", usd)
    by = {o["material"]: o for o in scene["objects"]}
    assert "metallic" not in by["Mapped"] and by["Mapped"]["roughness"] == 0.3  # its map weighs 0
    assert by["Over"]["metallic"] == 1.0
    assert "material 'Over' authors metallic 1.5, outside 0..1" in scene["_log"]
    # the specular workflow reads no metallic; its roughness stands
    assert "metallic" not in by["Specular"] and by["Specular"]["roughness"] == 0.6
    # a value stated for the material replaces the held one, which the summary then leaves out
    stated = _import(tmp_path / "b", usd, "--material-pbr", "Over=0.5,0.5")
    assert "material 'Over' authors" not in stated["_log"]


def test_a_material_pbr_that_is_no_number_is_refused_by_the_option(tmp_path):
    usd = _stage(tmp_path / "m.usda", 1.0, _QUAD.format(name="Q", api="", extra=""))
    cmd = [*_ROQSIM, "scenes", "usd-to-scene", str(usd), str(tmp_path / "scene"), "t"]
    proc = subprocess.run(cmd + ["--material-pbr", "Q=a,b"], capture_output=True, text=True)
    said = proc.stdout + proc.stderr
    assert proc.returncode != 0 and "--material-pbr wants NAME=METALLIC,ROUGHNESS" in said
    assert "Traceback" not in said


def test_a_material_pbr_naming_no_material_is_an_error(tmp_path):
    usd = _stage(tmp_path / "m.usda", 1.0, _QUAD.format(name="Q", api="", extra=""))
    cmd = [*_ROQSIM, "scenes", "usd-to-scene", str(usd), str(tmp_path / "scene"), "t"]
    proc = subprocess.run(cmd + ["--material-pbr", "Chrom=1,0.2"], capture_output=True, text=True)
    assert proc.returncode != 0 and "--material-pbr names no material of the stage: Chrom" in (
        proc.stdout + proc.stderr
    )


def test_a_prim_scaled_to_nothing_is_listed_not_written(tmp_path):
    flat = (
        'float3 xformOp:scale = (0, 1, 1)\n        uniform token[] xformOpOrder = ["xformOp:scale"]'
    )
    body = _QUAD.format(name="Flat", api="", extra=flat) + _QUAD.format(name="Q", api="", extra="")
    scene = _import(tmp_path, _stage(tmp_path / "z.usda", 1.0, body))
    assert [o["prim"] for o in scene["objects"]] == ["/W/Q"]
    assert scene["collapsed"] == ["/W/Flat"]


def test_the_tool_compiles_without_warnings():
    """Its docstrings hold backslashes, which a plain string would read as escapes."""
    import warnings

    import roqsim_scenes.cli.usd_to_scene as tool

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        compile(Path(tool.__file__).read_text(), tool.__file__, "exec")


def _run(tmp_path: Path, usd: Path) -> subprocess.CompletedProcess:
    cmd = [
        *_ROQSIM,
        "scenes",
        "usd-to-scene",
        str(usd),
        str(tmp_path / "o"),
        "t",
    ]
    return subprocess.run(cmd, capture_output=True, text=True)


def test_a_point_instancer_is_named_and_its_prototype_not_drawn_alone(tmp_path):
    """Blender would draw the prototype once, at its own place, and none of the instances."""
    body = (
        """
    def PointInstancer "Trees"
    {
        point3f[] positions = [(0, 0, 0), (10, 0, 0), (20, 0, 0)]
        int[] protoIndices = [0, 0, 0]
        rel prototypes = </W/Trees/Protos/Tree>
        def Scope "Protos"
        {"""
        + _QUAD.format(name="Tree", api="", extra="").replace("\n    ", "\n            ")
        + """
        }
    }"""
        + _QUAD.format(name="Q", api="", extra="")
    )
    scene = _import(tmp_path, _stage(tmp_path / "pi.usda", 1.0, body))
    assert [o["prim"] for o in scene["objects"]] == ["/W/Q"]
    assert scene["point_instancers"] == [{"prim": "/W/Trees", "instances": 3}]
    assert "a point instancer of 3 instance(s), not imported" in scene["_log"]


def test_a_hidden_gprim_is_listed(tmp_path):
    body = (
        '\n    def Cube "C"\n    {\n        token visibility = "invisible"\n    }'
        '\n    def Cube "D"\n    {\n        uniform token purpose = "proxy"\n    }'
        + _QUAD.format(name="Q", api="", extra="")
    )
    scene = _import(tmp_path, _stage(tmp_path / "h.usda", 1.0, body))
    assert {h["prim"] for h in scene["hidden"]} == {"/W/C", "/W/D"}


def test_a_gprim_under_a_gprim_is_an_object_of_its_own(tmp_path):
    body = """
    def Cube "C"
    {
        def Sphere "S"
        {
            double radius = 0.25
            double3 xformOp:translate = (0, 0, 3)
            uniform token[] xformOpOrder = ["xformOp:translate"]
        }
    }"""
    scene = _import(tmp_path, _stage(tmp_path / "n.usda", 1.0, body))
    by_prim = {o["prim"]: o for o in scene["objects"]}
    assert set(by_prim) == {"/W/C", "/W/C/S"}
    zs = [v[2] for v in _verts(scene["_dir"], by_prim["/W/C/S"])]
    assert min(zs) == pytest.approx(2.75, abs=1e-4)


def test_a_stage_with_nothing_to_draw_is_refused(tmp_path):
    proc = _run(tmp_path, _stage(tmp_path / "e.usda", 1.0, ""))
    assert proc.returncode != 0 and "holds nothing the tool draws" in proc.stdout + proc.stderr
    assert not (tmp_path / "o" / "scene.json").exists()


def test_a_subset_listing_a_face_twice_does_not_overlap_itself(tmp_path):
    body = _MATERIALS + _QUAD.format(
        name="Q", api="", extra=_subset("a", "0, 0", "Red").replace("\n        ", "\n        ")
    )
    scene = _import(tmp_path, _stage(tmp_path / "d.usda", 1.0, body))
    assert scene["overlapping_subsets"] == []


def test_a_point_instancer_inside_an_instance_is_named_and_not_drawn(tmp_path):
    """The instance is made a plain prim first, so the instancer in it is found and left out."""
    proto = _QUAD.format(name="Tree", api="", extra="").replace("\n    ", "\n                ")
    body = (
        """
    class Xform "Asset"
    {
        def PointInstancer "Trees"
        {
            point3f[] positions = [(0, 0, 0), (10, 0, 0)]
            int[] protoIndices = [0, 0]
            rel prototypes = </W/Asset/Trees/Protos/Tree>
            def Scope "Protos"
            {"""
        + proto
        + """
            }
        }
    }
    def Xform "Inst" (instanceable = true
        prepend references = </W/Asset>)
    {
    }"""
        + _QUAD.format(name="Q", api="", extra="")
    )
    scene = _import(tmp_path, _stage(tmp_path / "ipi.usda", 1.0, body))
    assert [o["prim"] for o in scene["objects"]] == ["/W/Q"]
    assert scene["point_instancers"] == [{"prim": "/W/Inst/Trees", "instances": 2}]


def test_a_shader_naming_no_mdl_module_is_not_taken_for_mdl(tmp_path):
    body = """
    def Scope "Looks"
    {
        def Material "Bare"
        {
            token outputs:mdl:surface.connect = </W/Looks/Bare/S.outputs:out>
            def Shader "S"
            {
                uniform token info:implementationSource = "sourceAsset"
                token outputs:out
            }
        }
    }""" + _QUAD.format(
        name="Q", api='prepend apiSchemas = ["MaterialBindingAPI"]', extra=_bind("Bare")
    )
    scene = _import(tmp_path, _stage(tmp_path / "bare.usda", 1.0, body))
    (q,) = scene["objects"]
    assert "mdl" not in q and q["rgba_from"] == "default" and q["material"] == "Bare"
    assert "MDL material" not in scene["_log"]


def test_a_plane_is_an_object_or_named_as_not_imported(tmp_path):
    """Which gprims Blender makes a mesh of changes between versions (a Plane is an empty on 4.2,
    a mesh on 4.5): either way the import goes through, and the plane is drawn or named."""
    body = """
    def Plane "P"
    {
        double width = 2
        double length = 1
    }
    def Cube "B"
    {
        double3 xformOp:translate = (3, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }"""
    scene = _import(tmp_path, _stage(tmp_path / "plane.usda", 1.0, body))
    drawn = {o["prim"] for o in scene["objects"]}
    named = {d["prim"]: d["type"] for d in scene["not_imported"]}
    assert "/W/B" in drawn and "/W/B" not in named
    assert ("/W/P" in drawn) != ("/W/P" in named)
    if "/W/P" in named:
        assert named["/W/P"] == "Plane" and "makes no mesh of 1 gprim(s)" in scene["_log"]


def test_a_mesh_under_a_moved_gprim_keeps_its_place(tmp_path):
    """The gprim's object of the full import is removed (it is imported again on its own); the
    mesh under it stays where the stage puts it."""
    quad = _QUAD.format(name="Q", api="", extra="").replace("\n    ", "\n        ")
    body = (
        """
    def Cube "C"
    {
        double size = 0.1
        double3 xformOp:translate = (5, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]"""
        + quad
        + """
    }"""
    )
    scene = _import(tmp_path, _stage(tmp_path / "moved.usda", 0.01, body))
    q = next(o for o in scene["objects"] if o["prim"] == "/W/C/Q")
    xs = [v[0] for v in _verts(scene["_dir"], q)]
    assert min(xs) == pytest.approx(0.05) and max(xs) == pytest.approx(1.05)


def test_a_gprim_under_a_gprim_blender_does_not_mesh_is_matched_to_its_own_prim(tmp_path):
    """On Blender 4.2 a Plane is no mesh: the cube under it is the cube, the plane the one named."""
    body = """
    def Plane "P"
    {
        def Cube "C"
        {
            double3 xformOp:translate = (3, 0, 0)
            uniform token[] xformOpOrder = ["xformOp:translate"]
        }
    }"""
    scene = _import(tmp_path, _stage(tmp_path / "pc.usda", 1.0, body))
    drawn = {o["prim"]: o for o in scene["objects"]}
    named = {d["prim"] for d in scene["not_imported"]}
    assert "/W/P/C" in drawn
    xs = [v[0] for v in _verts(scene["_dir"], drawn["/W/P/C"])]
    assert min(xs) == pytest.approx(2.0) and max(xs) == pytest.approx(4.0)
    assert ("/W/P" in drawn) != ("/W/P" in named)  # 4.2 names it, a Blender meshing planes draws it


def test_a_stage_without_a_start_time_code_is_read_at_time_0(tmp_path):
    """As USD reads it; Blender's first frame is 1, where the mesh would be at x = 1."""
    usd = tmp_path / "t0.usda"
    usd.write_text(
        """#usda 1.0
(
    metersPerUnit = 1
    upAxis = "Z"
)
def Xform "W"
{
    def Mesh "M"
    {
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
        double3 xformOp:translate.timeSamples = {0: (0, 0, 0), 10: (10, 0, 0)}
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }
}
"""
    )
    scene = _import(tmp_path, usd)
    (entry,) = scene["objects"]
    assert min(v[0] for v in _verts(scene["_dir"], entry)) == pytest.approx(0.0, abs=1e-6)
