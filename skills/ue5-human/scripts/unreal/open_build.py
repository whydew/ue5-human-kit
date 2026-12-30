"""Makes a person of the open route in any Unreal project, on the mannequin's skeleton: /Game/Humans/<who>/BP_<who>. Nothing of Epic's MetaHumans is in it.
Run in the whole editor, hidden (a commandlet has no level to look at the result in).

HUMAN_WHO, HUMAN_FROM (their folder) and HUMAN_QUALITY (high: strands of hair, light: cards). It reads, and what is not there is left out:
  <who>.fbx             body and head, with the face's morph targets       <who>_outfit.fbx      clothes and shoes
  <who>_{hair,beard,brows}.abc and _cards.fbx, <who>_cards.png, <who>_hair.json (colours), <who>_scalp.png (red: how much grows on the face, green: on the back of the head)
  <who>_<slot>_{colour,normal,masks}.png for the slots of the meshes. masks: roughness, how far light goes in, shade

BP_<who> has the layers Body, Outfit, Hair, Beard, Brows and the accessories: hide or change any of them. Play animations on Body, the rest follows.
Writes <who>_unreal.json: what came out and what it costs.
"""
import ast
import hashlib
import json
import math
import os
import random
import re
import struct
import sys
import time
import zlib

import unreal

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
FROM, WHO, QUALITY = os.environ["HUMAN_FROM"].replace("\\", "/"), os.environ["HUMAN_WHO"], os.environ.get("HUMAN_QUALITY", "high")
HOME, SHARED, BLUEPRINT = f"/Game/Humans/{WHO}", "/Game/Humans/Shared", f"/Game/Humans/{WHO}/BP_{WHO}"
MANNEQUIN = "/Game/Characters/Mannequins"
HAIRY = dict(hair="Hair", beard="Beard", brows="Brows")    # file: component
LEVELS = 4
SHARES = dict(high=(1., .5, .25, .1), light=(.4, .5, .25, .12))[QUALITY]    # of the triangles, at each level; for light people the later ones are shares of the first. Never by leaving a level out: hair is bound to each by its number
SIZES = (1., .45, .2, .08)    # of the screen's height, where each level begins
# Strands: (share of them, how much thicker) at the levels before cards take over
STRANDS = ((1., 1.), (.5, 1.5))
THROUGH = .42    # see tones()

tools, lib, mel = unreal.AssetToolsHelpers.get_asset_tools(), unreal.EditorAssetLibrary, unreal.MaterialEditingLibrary
SCRIPTS = hasattr(unreal.BlueprintEditorLibrary, "create_node_from_reference") and not os.environ.get("HUMAN_WHOLE")    # from 5.9 on Python can write a blueprint's graph
edit = unreal.get_editor_subsystem(unreal.SkeletalMeshEditorSubsystem)


def makers():
    """What import_person.py knows of textures and cloth, without its last lines, which bring in a person of the old kind."""
    path = os.path.join(HERE, "import_person.py")
    with open(path, encoding="utf-8") as f:
        tree = ast.parse(f.read())
    tree.body = [x for x in tree.body if isinstance(x, (ast.Import, ast.ImportFrom, ast.Assign, ast.FunctionDef, ast.ClassDef))]
    out = {"__name__": "import_person", "__file__": path}
    exec(compile(tree, path, "exec"), out)
    return out


def version_of(*paths):
    """A name for what these scripts make for everybody, another as soon as any of their code changes. It was a number to raise by hand: once nobody did, and people wore skin with scales from an older kit."""
    codes = []
    for path in paths:
        with open(path, encoding="utf-8") as f:
            codes.append(ast.dump(ast.parse(f.read())))
    return hashlib.sha256("".join(codes).encode()).hexdigest()[:8]


VERSION = version_of(os.path.join(HERE, "open_build.py"), os.path.join(HERE, "import_person.py"))
K = makers()
K["VERSION"] = VERSION
need, keep, Graph = K["need"], K["keep"], K["Graph"]


def say(*words):
    unreal.log("HUMAN " + " ".join(map(str, words)))


BEGAN = time.time()


def step(what):
    say(f"{time.time() - BEGAN:.0f} s: {what}")


def there(name):
    return os.path.exists(f"{FROM}/{name}")


# --- pictures ----------------------------------------------------------------------------------------------------------------------------

def draw(name, size, rgb):
    """Writes a picture. rgb: size * size * 3 bytes, or one colour."""
    if len(rgb) == 3:
        rgb = bytes(rgb) * size * size
    rows = b"".join(b"\0" + rgb[y * size * 3:(y + 1) * size * 3] for y in range(size))
    chunk = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    with open(f"{FROM}/{name}.png", "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">2I5B", size, size, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def pores(size=256, across=22):
    """Skin close up: cells of uneven size with a groove between them and a pit at some corners. It repeats without a seam. Red and green: the normal; blue: how deep."""
    dice, step = random.Random(5), size / across
    spots = [[(x + dice.random(), y + dice.random()) for x in range(across)] for y in range(across)]
    high = []
    for j in range(size):
        v = j / step
        for i in range(size):
            u = i / step
            a = b = 9.
            for y in range(int(v) - 1, int(v) + 2):
                for x in range(int(u) - 1, int(u) + 2):
                    p = spots[y % across][x % across]
                    d = (p[0] + x - x % across - u) ** 2 + (p[1] + y - y % across - v) ** 2
                    if d < a:
                        a, b = d, a
                    elif d < b:
                        b = d
            high.append(min((math.sqrt(b) - math.sqrt(a)) * 2.2, 1.) ** .6)
    out = bytearray()
    for j in range(size):
        for i in range(size):
            dx = high[j * size + (i + 1) % size] - high[j * size + i - 1 + (size if not i else 0)]
            dy = high[(j + 1) % size * size + i] - high[(j - 1) % size * size + i]
            out += bytes((round(127.5 - 70 * dx), round(127.5 - 70 * dy), round(255 * high[j * size + i])))
    return bytes(out)


def shared(name, make, linear=True, normal=False):
    """A picture that everybody uses, drawn by this script."""
    if not lib.does_asset_exist(f"{SHARED}/{name}"):
        draw(name, *make())
        a = K["brought"](f"{FROM}/{name}.png", SHARED)
        a.set_editor_property("srgb", not linear)
        if linear:
            kinds = unreal.TextureCompressionSettings
            a.set_editor_property("compression_settings", kinds.TC_NORMALMAP if normal else kinds.TC_MASKS)
        keep(a)
        os.remove(f"{FROM}/{name}.png")
    return lib.load_asset(f"{SHARED}/{name}")


def plain(kind):
    return dict(colour=lambda: shared("T_Grey", lambda: (4, (188, 188, 188)), False), normal=lambda: shared("T_Flat", lambda: (4, (128, 128, 255)), normal=True),    # Unreal's own DefaultNormal has tiles in it
                masks=lambda: shared("T_Masks", lambda: (4, (115, 191, 255))), scalp=lambda: shared("T_None", lambda: (4, (0, 0, 0))))[kind]()


def pictures(slot):
    out = {k.capitalize(): K["texture"](f"{WHO}_{slot}_{k}") for k in ("colour", "normal", "masks") if there(f"{WHO}_{slot}_{k}.png")}
    for a in out.values():
        most = 1024 if QUALITY == "light" else 0    # 0: as large as it came. Said both ways: a texture keeps it when it is imported again
        if a.get_editor_property("max_texture_size") != most:
            a.set_editor_property("max_texture_size", most)
            keep(a)
    return out


# --- materials ---------------------------------------------------------------------------------------------------------------------------

def number(g, name, v):
    return g.node("ScalarParameter", parameter_name=name, default_value=v)


def profile():
    """How light spreads in skin: red furthest."""
    path = f"{SHARED}/SP_Skin_v{VERSION}"
    if not lib.does_asset_exist(path):
        a = tools.create_asset(f"SP_Skin_v{VERSION}", SHARED, unreal.SubsurfaceProfile, unreal.SubsurfaceProfileFactory())
        s = a.get_editor_property("settings")
        for k, v in dict(enable_burley=False, scatter_radius=.50, subsurface_color=(.40, .34, .30), falloff_color=(1., .76, .66), roughness0=.75, roughness1=1.3, lobe_mix=.85).items():    # the finer way, Burley's, leaves skin grainy; with less green and blue in the falloff every shadow on a face turns crimson
            s.set_editor_property(k, unreal.LinearColor(*v, 1) if isinstance(v, tuple) else v)
        a.set_editor_property("settings", s)
        keep(a)
    return lib.load_asset(path)


# Pores as large everywhere, however much a sheet is drawn out: how many of the picture's repeats make Size centimetres here, taken to the powers of two on either side, so that they stay fixed to the skin.
PORES = """float3 px=ddx(At), py=ddy(At); float2 ux=ddx(UV), uy=ddy(UV);
float per=sqrt(max(abs(ux.x*uy.y-ux.y*uy.x),1e-14)/max(length(cross(px,py)),1e-9));
float e=log2(1/max(per*Size,1e-4)), n=floor(e), a=exp2(n), b=a*2;
float3 A=T.SampleGrad(TSampler,UV*a,ux*a,uy*a).rgb, B=T.SampleGrad(TSampler,UV*b,ux*b,uy*b).rgb;
return lerp(A,B,smoothstep(.25,.75,e-n));"""


def skin(g):
    c, n, k = (g.picture(x, plain(x.lower()), x.lower()) for x in ("Colour", "Normal", "Masks"))
    v, uv, tint, dye = g.node("VertexColor"), g.node("TextureCoordinate"), g.colour("Tint", (1, 1, 1, 1)), g.colour("ScalpColour", (.05, .03, .02, 1))
    sheet = g.node("TextureObjectParameter", parameter_name="Pores", texture=shared(f"T_Pores_v{VERSION}", lambda: (256, pores())), sampler_type=unreal.MaterialSamplerType.SAMPLERTYPE_MASKS)
    fine = g.code(PORES, 3, UV=(uv, ""), At=(g.node("WorldPosition"), ""), T=(sheet, ""), Size=(number(g, "PoresSize", 1.1), ""))
    scalp, which = g.picture("Scalp", plain("scalp"), "masks"), g.colour("ScalpWhich", (1, 0, 0, 0))
    grows = g.code("return saturate(dot(S,W.rgb))*A;", 1, S=(scalp, "RGB"), W=(which, ""), A=(number(g, "ScalpDark", .75), ""))
    g.out(g.code("return lerp(C*T*lerp(1,.86+.14*P.b,D),H,min(G*(.72+.28*P.b),1));", 3, C=(c, "RGB"), T=(tint, ""), P=(fine, ""), D=(number(g, "PoresDark", .6), ""), H=(dye, ""), G=(grows, "")), "BASE_COLOR")
    g.out(g.code("return normalize(float3(N.xy/max(N.z,.2)+(P.rg-.5)*2*D,1));", 3, N=(n, "RGB"), P=(fine, ""), D=(number(g, "PoresDeep", .5), "")), "NORMAL")
    g.out(g.code("return saturate(K.r*R+(1-P.b)*.10+G*.2);", 1, K=(k, "RGB"), R=(number(g, "Rough", 1.), ""), P=(fine, ""), G=(grows, "")), "ROUGHNESS")
    g.out(g.code("return S*K.b*(.55+.45*P.b)*(1-.6*G);", 1, S=(number(g, "Shine", .42), ""), K=(k, "RGB"), P=(fine, ""), G=(grows, "")), "SPECULAR")
    g.out(g.code("return K.g*D;", 1, K=(k, "RGB"), D=(number(g, "Deep", .55), "")), "OPACITY")    # how far light goes in
    g.out(g.code("return K.b;", 1, K=(k, "RGB")), "AMBIENT_OCCLUSION")
    g.out(g.code("return 1-step(.97,V.r)*H;", 1, V=(v, "RGB"), H=(number(g, "Dressed", 1.), "")), "OPACITY_MASK")    # skin that clothes cover is cut; 0 shows it


def flesh(g):
    """Gums, tongue, teeth, and the eye behind its cornea."""
    c, k, tint = g.picture("Colour", plain("colour"), "colour"), g.picture("Masks", plain("masks"), "masks"), g.colour("Tint", (1, 1, 1, 1))
    g.out(g.code("return C*T*K.b;", 3, C=(c, "RGB"), T=(tint, ""), K=(k, "RGB")), "BASE_COLOR")    # shade in the colour itself: light hardly gets into a mouth, and Unreal's own misses that
    g.out(g.picture("Normal", plain("normal"), "normal"), "NORMAL")
    g.out(g.code("return saturate(K.r*R);", 1, K=(k, "RGB"), R=(number(g, "Rough", 1.), "")), "ROUGHNESS")
    g.out(g.code("return K.b*S;", 1, K=(k, "RGB"), S=(number(g, "Shine", .4), "")), "SPECULAR")
    g.out(g.code("return K.g*D;", 1, K=(k, "RGB"), D=(number(g, "Deep", .5), "")), "OPACITY")


def clear(g):
    """The cornea and the wet line: nothing but the light they throw back."""
    edge = g.node("Fresnel", exponent=5., base_reflect_fraction=.02)
    g.out(g.node("Constant3Vector", constant=unreal.LinearColor(0, 0, 0, 1)), "BASE_COLOR")
    g.out(g.code("return F*.25;", 1, F=(edge, "")), "OPACITY")
    g.out(number(g, "Rough", .04), "ROUGHNESS")
    g.out(number(g, "Shine", .35), "SPECULAR")


def shade(g):
    """The lids' soft shadow on the eye."""
    c = g.picture("Colour", plain("colour"), "colour")
    g.out(g.colour("Tint", (.045, .014, .010, 1)), "EMISSIVE_COLOR")
    g.out(g.code("return saturate(A*D);", 1, A=(c, "A"), D=(number(g, "Dark", 1.35), "")), "OPACITY")


def lash(g):
    c, tint = g.picture("Colour", plain("colour"), "colour"), g.colour("Tint", (.02, .013, .010, 1))
    g.out(tint, "BASE_COLOR")
    g.out(number(g, "Rough", .55), "ROUGHNESS")
    g.out(number(g, "Shine", .15), "SPECULAR")
    g.out(g.code("return saturate(A*1.15-.05);", 1, A=(c, "A")), "OPACITY")


def tresses(g):
    """Hair: every strand a little lighter or darker than the next, some of them white, darker at the root."""
    a, own = g.node("HairAttributes"), g.node("HairColor")
    melanin, redness, white = number(g, "Melanin", .6), number(g, "Redness", .5), number(g, "White", 0.)
    # neighbours have a tone in common, or a head of hair looks like one sheet: soft noise over the place each strand grows from
    lock = g.code("float2 p=U*float2(70,70),i=floor(p),f=frac(p);f=f*f*(3-2*f);\n#define H(q) frac(sin(dot(q,float2(127.1,311.7)))*43758.5453)\nreturn lerp(lerp(H(i),H(i+float2(1,0)),f.x),lerp(H(i+float2(0,1)),H(i+1),f.x),f.y)-.5;", 1, U=(a, "Root UV"))
    g.link(g.code("return saturate(M+(S-.5)*V+K*V*1.1);", 1, M=(melanin, ""), S=(a, "Seed"), V=(number(g, "Uneven", .22), ""), K=(lock, "")), "", own, "Melanin")
    g.link(g.code("return saturate(R*(.8+.4*frac(S*7.3)));", 1, R=(redness, ""), S=(a, "Seed")), "", own, "Redness")
    g.out(g.code("return lerp(C*lerp(.55,1,smoothstep(0,.35,L)),float3(.25,.235,.22),step(frac(S*13.7+.31),W));", 3, C=(own, ""), S=(a, "Seed"), W=(white, ""), L=(a, "U")), "BASE_COLOR")
    g.out(g.code("return R+(S-.5)*.08;", 1, R=(number(g, "Rough", .42), ""), S=(a, "Seed")), "ROUGHNESS")
    g.out(number(g, "Shine", .3), "SPECULAR")
    g.out(number(g, "Scatter", .3), "METALLIC")    # in hair this pin is how much light goes from strand to strand


def locks(g):
    """Cards: locks of hair in a picture, which has their colour already."""
    c = g.picture("Colour", plain("colour"), "colour")
    g.out(g.code("float3 c=C*T*float3(1.1,.89,1.); return c/(1+c*9);", 3, C=(c, "RGB"), T=(number(g, "Light", .33), "")), "BASE_COLOR")    # darker than the picture, as no strand here shades the next, and white hairs held back, or each would glare
    need(mel.connect_material_property(c, "A", unreal.MaterialProperty.MP_OPACITY_MASK), "no link to the cards' picture")
    g.out(g.node("Constant3Vector", constant=unreal.LinearColor(0, 1, 0, 1)), "NORMAL")    # for hair this pin is the way a strand runs: down the picture
    g.out(number(g, "Rough", .55), "ROUGHNESS")
    g.out(number(g, "Shine", .15), "SPECULAR")
    g.out(number(g, "Scatter", .3), "METALLIC")


BLEND, SHADING = unreal.BlendMode, unreal.MaterialShadingModel
EARLY = dict(translucency_pass=unreal.MaterialTranslucencyPass.MTP_BEFORE_DOF)    # or Unreal draws what is see-through after the hair: eyes and lashes showed at the back of the head
PARENTS = dict(
    M_OpenSkin=(skin, dict(K["SKIN"])),
    M_OpenFlesh=(flesh, dict(shading_model=SHADING.MSM_SUBSURFACE_PROFILE, two_sided=True)),    # the pupil of ICT's eye has faces that look inward
    M_OpenClear=(clear, dict(EARLY, blend_mode=BLEND.BLEND_ALPHA_COMPOSITE, translucency_lighting_mode=unreal.TranslucencyLightingMode.TLM_SURFACE_PER_PIXEL_LIGHTING)),
    M_OpenShade=(shade, dict(EARLY, two_sided=True, blend_mode=BLEND.BLEND_TRANSLUCENT, shading_model=SHADING.MSM_UNLIT)),
    M_OpenLash=(lash, dict(EARLY, blend_mode=BLEND.BLEND_TRANSLUCENT, two_sided=True, translucency_lighting_mode=unreal.TranslucencyLightingMode.TLM_VOLUMETRIC_NON_DIRECTIONAL)),
    M_OpenHair=(tresses, dict(shading_model=SHADING.MSM_HAIR, used_with_hair_strands=True)),
    M_OpenCards=(locks, dict(shading_model=SHADING.MSM_HAIR, blend_mode=BLEND.BLEND_MASKED, two_sided=True, used_with_hair_strands=True)))


def parent(name):
    full = f"{name}_v{VERSION}"
    if not lib.does_asset_exist(f"{SHARED}/{full}"):
        build, props = PARENTS[name]
        g = Graph(full, **props)
        if props.get("shading_model") == SHADING.MSM_SUBSURFACE_PROFILE:
            g.m.set_editor_property("subsurface_profile", profile())
        try:
            build(g)
            g.done()
        except Exception:    # half a material would pass for a whole one the next time
            lib.delete_asset(f"{SHARED}/{full}")
            raise
    return lib.load_asset(f"{SHARED}/{full}")


def worn(slot, material, maps, colours=(), numbers=()):
    i = K["worn"](slot, material, maps, dict(colours))
    for k, v in dict(numbers).items():
        mel.set_material_instance_scalar_parameter_value(i, k, v)
    mel.update_material_instance(i)
    return keep(i)


def dye(said):
    """The hair's colour for the skin between it, by Unreal's own rule (GetHairColorFromMelanin), if hair.py has not said it."""
    if "scalp_colour" in said:
        return tuple(said["scalp_colour"])
    t = tones(said)
    m, r = -math.log(max(1 - t["Melanin"], .0001)), t["Redness"]
    own = [math.exp(-6.1 * math.sqrt(m * (e * (1 - r) + p * r))) for e, p in ((.506, .343), (.841, .733), (1.653, 1.924))]
    return tuple(x * (1 - t["White"]) + .3 * t["White"] for x in own)


def wear(said, hair):
    """slot: its material."""
    def for_slot(slot):
        maps = pictures(slot)
        if slot in ("skin", "face", "back", "head"):
            colours, numbers = dict(Tint=(1, 1, 1, 1)), dict(PoresDeep=.85, Shine=.5, Rough=.9, Dressed=float(there(f"{WHO}_outfit.fbx")))    # with nothing on, no point is marked as covered: Unreal then drops the marks and reads all as covered
            if slot != "skin" and there(f"{WHO}_scalp.png"):
                a = K["brought"](f"{FROM}/{WHO}_scalp.png", HOME)
                a.set_editor_property("srgb", False)
                a.set_editor_property("compression_settings", unreal.TextureCompressionSettings.TC_MASKS)
                maps["Scalp"] = keep(a)
                colours["ScalpColour"] = (*dye(hair.get("hair", {})), 1)
                numbers["ScalpDark"] = (1.3 if hair.get("hair", {}).get("style") == "buzz" else 1.12) * (1 - .75 * float((hair.get("hair") or {}).get("white") or 0))    # under white hair the skin stays pale: painted dark it stood out as a smudge along the forehead. Buzzed: nothing but short hair there: no skin shows between it
                colours["ScalpWhich"] = (0, 1, 0, 0) if slot == "back" else (1, 0, 0, 0)
            return worn(slot, parent("M_OpenSkin"), maps, colours, numbers)
        if slot in ("mouth", "teeth", "eye"):
            tint, rough, shine, deep = dict(mouth=((1, 1, 1), 1., .5, .8), teeth=((1, 1, 1), 1., .5, .5), eye=((.44, .43, .42), 1.1, .1, .06))[slot]
            return worn(slot, parent("M_OpenFlesh"), maps, dict(Tint=(*tint, 1)), dict(Rough=rough, Shine=shine, Deep=deep))
        if slot in ("cornea", "wet"):
            return worn(slot, parent("M_OpenClear"), {}, {}, dict(Rough=.08 if slot == "cornea" else .15, Shine=.5 if slot == "cornea" else .06))
        if slot == "shade":
            return worn(slot, parent("M_OpenShade"), maps, {}, {} if maps else dict(Dark=0.))    # without its picture it would be a black patch
        if slot == "lash":
            return worn(slot, parent("M_OpenLash"), maps)
        if slot == "clothes":
            return cloth(said)
        maps.pop("Masks", None)
        bumped = "Normal" in maps
        base = K["parent"]("M_ShoesBumped", K["shoe_bumped"], plain("colour"), plain("normal")) if bumped else K["parent"]("M_Shoes", K["shoe"], plain("colour"))
        return worn(slot, base, maps)
    return for_slot


def cloth(said):
    """As import_person.py has it."""
    with open(f"{FROM}/{WHO}_body.json") as f:
        sheets = json.load(f)
    maps, colours = pictures("clothes"), {}
    for part, s in sheets.items():
        kind, (across, up) = s["weave"], s["metres"]
        maps[part.capitalize() + "Threads"] = K["texture"](f"weave_{kind}_normal", SHARED)
        colours[part.capitalize()] = (*said[part + "_colour"], 1)
        colours[part.capitalize() + "Weave"] = (across / K["WIDE"][kind], up / K["WIDE"][kind], K["DEEP"][kind], 0)
    return worn("clothes", K["dressed_in"](said, colours, plain("colour"), plain("normal"), plain("masks"), plain("normal")), maps, colours)    # nobody's own picture: this parent is everybody's


# --- meshes ------------------------------------------------------------------------------------------------------------------------------

def levels(morphs):
    """How meshes get coarser with distance. Faces go on moving at every level, and points that body.py marked by colour stay, or knees come through."""
    name = ("LOD_Body" if morphs else "LOD_Worn") + "_" + QUALITY
    path = f"{SHARED}/{name}_v{VERSION}"
    if not lib.does_asset_exist(path):
        how = unreal.DataAssetFactory()
        how.set_editor_property("data_asset_class", unreal.SkeletalMeshLODSettings)
        a = need(tools.create_asset(f"{name}_v{VERSION}", SHARED, unreal.SkeletalMeshLODSettings, how), "Unreal made no settings for levels")
        rows = []
        for share, size in zip(SHARES, SIZES):
            r = unreal.SkeletalMeshLODGroupSettings()
            r.set_editor_property("screen_size", unreal.PerPlatformFloat(size))
            cut = r.get_editor_property("reduction_settings")
            for k, v in dict(num_of_triangles_percentage=share, max_bones_per_vertex=8, lock_color_bounaries=True, remap_morph_targets=morphs).items():
                cut.set_editor_property(k, v)
            r.set_editor_property("reduction_settings", cut)
            rows.append(r)
        a.set_editor_property("lod_groups", rows)
        keep(a)
    return lib.load_asset(path)


def mesh(name, wears, morphs):
    skeleton = need(lib.load_asset(MANNEQUIN + "/Meshes/SK_Mannequin"), "the project has no " + MANNEQUIN + "/Meshes/SK_Mannequin")
    body = lib.load_asset(MANNEQUIN + "/Rigs/PA_Mannequin") if lib.does_asset_exist(MANNEQUIN + "/Rigs/PA_Mannequin") else None
    u = unreal.FbxImportUI()
    u.import_as_skeletal, u.mesh_type_to_import, u.skeleton, u.physics_asset = True, unreal.FBXImportType.FBXIT_SKELETAL_MESH, skeleton, body
    u.import_materials = u.import_textures = u.import_animations = u.create_physics_asset = False
    how = u.skeletal_mesh_import_data
    for k, v in dict(vertex_color_import_option=unreal.VertexColorImportOption.REPLACE, normal_import_method=unreal.FBXNormalImportMethod.FBXNIM_IMPORT_NORMALS, update_skeleton_reference_pose=False, use_t0_as_ref_pose=False, import_morph_targets=morphs).items():
        how.set_editor_property(k, v)
    m = K["brought"](f"{FROM}/{name}.fbx", HOME, u)
    slots = list(m.materials)
    for x in slots:
        x.set_editor_property("material_interface", wears(re.sub(r"[._]\d+$", "", str(x.material_slot_name))))
    quietly = unreal.PropertyAccessChangeNotifyMode.NEVER    # told of each change, Unreal builds the whole mesh again every time
    for k, v in dict(materials=slots, lod_settings=levels(morphs), **({"physics_asset": body} if body else {})).items():
        m.set_editor_property(k, v, quietly)
    if QUALITY == "light" and hasattr(edit, "set_lod_properties"):    # those settings leave the first level alone
        edit.set_lod_properties(m, 0, {"ReductionSettings": f"(NumOfTrianglesPercentage={SHARES[0]},MaxBonesPerVertex=8,bLockColorBounaries=True,bRemapMorphTargets={morphs})"})
    need(edit.regenerate_lod(m, LEVELS, True, QUALITY == "light"), f"Unreal made no lower levels of {name}")
    return keep(m)


# --- hair --------------------------------------------------------------------------------------------------------------------------------

def tones(said):
    """The person file's melanin as Blender shows it. Unreal lets less light through many hairs, and with the same number brown comes out nearly black; black stays black."""
    out = {k.capitalize(): float(said.get(k, v)) for k, v in dict(melanin=.6, redness=.5, white=0).items()}
    m = out["Melanin"]
    return dict(out, Redness=out["Redness"] ** min(1, .7 + .6 * max(m - .55, 0)), Melanin=1 - max(1 - m, .0001) ** (THROUGH + (1 - THROUGH) * m ** 4))    # and red a little olive


def strand_material(part, said):
    return worn(part, parent("M_OpenHair"), {}, {}, dict(tones(said), **(dict(Shine=.12, Rough=.55, Scatter=.2) if part == "brows" else {})))    # no other hair shades a brow, and it shone grey


def grown(part, said):
    """One groom, with strands up close and cards from afar; for light people cards all the way."""
    t, o = unreal.AssetImportTask(), unreal.GroomImportOptions()
    turn = o.get_editor_property("conversion_settings")    # the files are in Unreal's own axes and centimetres
    turn.set_editor_property("rotation", unreal.Vector(0, 0, 0))
    turn.set_editor_property("scale", unreal.Vector(1, 1, 1))
    o.set_editor_property("conversion_settings", turn)
    name = f"{WHO}_{part}"
    for k, v in dict(filename=f"{FROM}/{name}.abc", destination_path=HOME, destination_name=name, automated=True, replace_existing=True, save=False, options=o).items():
        t.set_editor_property(k, v)
    tools.import_asset_tasks([t])
    groom = need(lib.load_asset(f"{HOME}/{name}"), f"Unreal did not import {name}.abc: is the plugin Alembic Groom Importer on?")
    strands = strand_material(part, said)
    sheet = there(f"{name}_cards.fbx")
    kinds, override = unreal.GroomGeometryType, unreal.GroomOverrideType
    if sheet:
        flat = cards(name)
    slots = [(part, strands)] + ([(part + "_cards", flat[1])] if sheet else [])
    listed = []
    for slot, m in slots:
        x = unreal.HairGroupsMaterial()
        x.set_editor_property("slot_name", slot)
        x.set_editor_property("material", m)
        listed.append(x)
    groom.set_editor_property("hair_groups_materials", listed)
    looks = []
    for g in groom.get_editor_property("hair_groups_rendering"):
        g.import_text(f'(MaterialSlotName="{part}")')    # Python knows no such property, but this does
        s = g.get_editor_property("geometry_settings")
        for k, v in dict(hair_width_override=False, hair_root_scale=1., hair_tip_scale=1.).items():
            s.set_editor_property(k, v)
        g.set_editor_property("geometry_settings", s)
        s = g.get_editor_property("advanced_settings")
        s.set_editor_property("use_stable_rasterization", True)    # or thin hair breaks up into dots
        g.set_editor_property("advanced_settings", s)
        looks.append(g)
    groom.set_editor_property("hair_groups_rendering", looks)
    levels = []
    for n in range(len(looks)):
        lods = []
        for i in range(LEVELS):
            strand = i < len(STRANDS) and QUALITY == "high" or not sheet
            share, thick = STRANDS[min(i, len(STRANDS) - 1)] if i < len(STRANDS) else (.25 / (i - 1), 2.2 * (i - 1))
            l = unreal.HairLODSettings()
            for k, v in dict(curve_decimation=share if strand else 1., vertex_decimation=1. if i == 0 else .6, thickness_scale=thick if strand else 1., screen_size=SIZES[i], visible=True, geometry_type=kinds.STRANDS if strand else kinds.CARDS,
                             simulation=override.DISABLE, global_interpolation=override.DISABLE).items():    # it goes with the skin it grows from, and not by itself: physics throws it up at every step
                l.set_editor_property(k, v)
            lods.append(l)
        h = unreal.HairGroupsLOD()
        h.set_editor_property("lo_ds", lods)
        levels.append(h)
    groom.set_editor_property("hair_groups_lod", levels)
    if sheet:
        rows = []
        for i in range(LEVELS):
            if levels[0].get_editor_property("lo_ds")[i].get_editor_property("geometry_type") == kinds.CARDS:
                c = unreal.HairGroupsCardsSourceDescription()
                c.import_text(f'(MaterialSlotName="{part}_cards")')
                for k, v in dict(imported_mesh=flat[0], group_index=0, lod_index=i).items():
                    c.set_editor_property(k, v)
                rows.append(c)
        groom.set_editor_property("hair_groups_cards", rows)
    groom.set_editor_property("enable_global_interpolation", False)
    still = []
    for g in groom.get_editor_property("hair_groups_physics"):
        s = g.get_editor_property("solver_settings")
        s.set_editor_property("enable_simulation", False)
        g.set_editor_property("solver_settings", s)
        still.append(g)
    groom.set_editor_property("hair_groups_physics", still)
    return keep(groom)


def cards(name):
    u = unreal.FbxImportUI()
    u.import_as_skeletal, u.mesh_type_to_import, u.import_materials, u.import_textures = False, unreal.FBXImportType.FBXIT_STATIC_MESH, False, False
    how = u.static_mesh_import_data
    for k, v in dict(normal_import_method=unreal.FBXNormalImportMethod.FBXNIM_IMPORT_NORMALS, combine_meshes=True, auto_generate_collision=False).items():
        how.set_editor_property(k, v)
    m = keep(K["brought"](f"{FROM}/{name}_cards.fbx", HOME, u))
    maps = dict(Colour=keep(K["brought"](f"{FROM}/{WHO}_cards.png", HOME))) if there(f"{WHO}_cards.png") else {}
    return m, worn(name.rsplit("_", 1)[-1] + "_cards", parent("M_OpenCards"), maps)


def bound(groom, body):
    """Ties the hair to the skin it grows from, in the pose both were made in."""
    path = f"{HOME}/{groom.get_name()}_Binding"
    if lib.does_asset_exist(path):
        lib.delete_asset(path)
    return keep(need(unreal.GroomLibrary.create_new_groom_binding_asset_with_path(path, groom, body, 100, None, 0), f"Unreal did not bind {groom.get_name()} to the head"))


# --- the person --------------------------------------------------------------------------------------------------------------------------

def assembled(layers):
    """layers: {component: (class, properties)}, the first of them the body, which leads the others."""
    if lib.does_asset_exist(BLUEPRINT):
        lib.delete_asset(BLUEPRINT)
    how = unreal.BlueprintFactory()
    how.set_editor_property("parent_class", unreal.Actor)
    bp = need(tools.create_asset(f"BP_{WHO}", HOME, unreal.Blueprint, how), "Unreal made no blueprint")
    system, tell = unreal.get_engine_subsystem(unreal.SubobjectDataSubsystem), unreal.SubobjectDataBlueprintFunctionLibrary
    root = system.k2_gather_subobject_data_for_blueprint(bp)[0]
    layers = dict(layers, Levels=(unreal.LODSyncComponent, together(layers)))
    under, first = root, None
    for name, (kind, props) in layers.items():
        handle, why = system.add_new_subobject(unreal.AddNewSubobjectParams(parent_handle=under, new_class=kind, blueprint_context=bp))
        need(tell.is_handle_valid(handle), f"no part {name} in the blueprint: {why}")
        system.rename_subobject(handle, name)
        part = tell.get_object(tell.get_data(handle))
        for k, v in props.items():
            part.set_editor_property(k, v)
        if first is None:
            under, first = handle, name
    follow(bp, first, [n for n, (kind, _) in layers.items() if kind is unreal.SkeletalMeshComponent and n != first])
    unreal.BlueprintEditorLibrary.compile_blueprint(bp)
    return keep(bp)


def together(layers):
    """Every layer is drawn at the body's level, or cloth cut for one body lies on another."""
    out = []
    for n in layers:
        c = unreal.ComponentSync()
        c.set_editor_property("name", n)
        c.set_editor_property("sync_option", unreal.SyncOption.DRIVE if not out else unreal.SyncOption.PASSIVE)
        out.append(c)
    return dict(components_to_sync=out, num_lo_ds=LEVELS)


def follow(bp, leader, others):
    """The construction script: every other mesh takes its pose from the body."""
    write = unreal.BlueprintEditorLibrary
    if not others:
        return
    write.compile_blueprint(bp)    # its parts are known to the graph from here on
    graph = need(write.find_graph(bp, "UserConstructionScript"), "the blueprint has no construction script")
    entry = next(n for n in unreal.ObjectIterator(unreal.K2Node_FunctionEntry) if n.get_outer() == graph)
    link = lambda a, b: need(unreal.BlueprintGraphPinLibrary.try_create_connection(a, b), "the construction script does not take a link")
    at, last = 300, entry
    lead = need(write.create_node_from_reference(graph, f"self.{leader}", unreal.Vector2D(0, 200)), "no node for the body")
    for n in others:
        part = need(write.create_node_from_reference(graph, f"self.{n}", unreal.Vector2D(at - 100, 120)), f"no node for {n}")
        call = need(write.create_node_from_reference(graph, "SkinnedMeshComponent.SetLeaderPoseComponent", unreal.Vector2D(at, 0)), "no node that sets the leader")
        link(write.find_then_pin(last), write.find_execute_pin(call))
        link(write.list_output_pins(part)[0], write.find_self_pin(call))
        link(write.list_output_pins(lead)[0], write.find_input_pin(call, "NewLeaderBoneComponent"))
        at, last = at + 350, call


def costs(meshes, grooms):
    """What this person takes: triangles at each level, strands, and megabytes of pictures."""
    many = {k: [x.num_triangles for x in edit.list_lo_ds(m)] if hasattr(edit, "list_lo_ds") else [edit.get_num_verts(m, i) for i in range(edit.get_lod_count(m))] for k, m in meshes.items()}
    pics = [a for a in map(lib.load_asset, lib.list_assets(HOME)) if isinstance(a, unreal.Texture2D)]
    mb = sum(a.blueprint_get_size_x() * a.blueprint_get_size_y() * (4 / 3) / 2**20 for a in pics) if pics else 0    # a byte a pixel, with its smaller copies
    return dict(quality=QUALITY, triangles=many, strands={k: s.get("strands") for k, s in grooms.items()}, textures=len(pics), texture_megabytes=round(mb, 1))


def files():
    """Every package of the project the blueprint needs, but for the mannequin's own: what has to be copied to bring them into another project."""
    registry = unreal.AssetRegistryHelpers.get_asset_registry()
    registry.scan_paths_synchronous(["/Game/Humans"], True)
    how = unreal.AssetRegistryDependencyOptions(include_soft_package_references=True, include_hard_package_references=True, include_searchable_names=False, include_soft_management_references=False, include_hard_management_references=False)
    seen, left = {BLUEPRINT}, [BLUEPRINT]
    while left:
        for d in map(str, registry.get_dependencies(left.pop(), how) or []):
            if d not in seen and d.startswith("/Game/") and not d.startswith(MANNEQUIN + "/"):
                seen.add(d)
                left.append(d)
    return sorted(seen)


def cleared():
    """Takes the last build of this person away: a mesh that is imported over another is built five times as slowly, and hair stays bound to the old one."""
    for name in (f"BP_{WHO}", *(f"{WHO}_{p}{x}" for p in HAIRY for x in ("_Binding", "", "_cards")), WHO, f"{WHO}_outfit", f"{WHO}_whole"):
        if lib.does_asset_exist(f"{HOME}/{name}"):
            lib.delete_asset(f"{HOME}/{name}")


def main():
    cleared()
    with open(f"{FROM}/{WHO}_said.json", encoding="utf-8") as f:
        said = json.load(f)
    hair = {}
    if there(f"{WHO}_hair.json"):
        with open(f"{FROM}/{WHO}_hair.json", encoding="utf-8") as f:
            hair = json.load(f)
    wears = wear(said["body_is"], hair)
    dressed = there(f"{WHO}_outfit.fbx")
    whole = dressed and not SCRIPTS    # nothing could make the clothes follow the body there: they come in one mesh with it, as slots that can be hidden
    if whole:
        need(there(f"{WHO}_whole.fbx"), f"this Unreal is older than 5.9 and needs {WHO}_whole.fbx, body and clothes in one")
        say("this Unreal is older than 5.9: the clothes are slots of Body. Hide them with Show Material Section")
    meshes = dict(Body=mesh(f"{WHO}_whole" if whole else WHO, wears, True))
    if dressed and not whole:
        meshes["Outfit"] = mesh(f"{WHO}_outfit", wears, False)
    accessories = said.get("person", said).get("accessories")
    if accessories and not SCRIPTS:
        say("this Unreal is older than 5.9: no accessories")
    elif accessories:
        import meta_accessories
        for n, m in meta_accessories.bring(WHO, dict(accessories=accessories), FROM, need(lib.load_asset(MANNEQUIN + "/Meshes/SK_Mannequin"), "no mannequin")).items():
            meshes[n.capitalize()] = m
    step("meshes")
    layers = {k: (unreal.SkeletalMeshComponent, dict(skeletal_mesh_asset=m)) for k, m in meshes.items()}
    parts = [p for p in HAIRY if there(f"{WHO}_{p}.abc") and (QUALITY == "high" or p == "brows" or there(f"{WHO}_{p}_cards.fbx"))]    # brows are a few strands at any quality; a shaved head is its scalp
    for p in parts:
        groom = grown(p, hair.get(p, hair.get("hair", {})))
        layers[HAIRY[p]] = (unreal.GroomComponent, dict(groom_asset=groom, binding_asset=bound(groom, meshes["Body"]), cast_shadow=p != "brows"))    # so few hairs throw no shadow, only grain
    step("hair")
    assembled(layers)
    step("blueprint")
    came = costs(meshes, {p: hair.get(p, {}) for p in parts})
    came["layers"], came["files"] = list(layers), files()
    came["morphs"] = len(meshes["Body"].get_all_morph_target_names()) if hasattr(meshes["Body"], "get_all_morph_target_names") else None
    with open(f"{FROM}/{WHO}_unreal.json", "w", encoding="utf-8") as f:
        json.dump(came, f, indent=1)
    say(WHO, json.dumps(came))


main()
say(WHO, "done")
