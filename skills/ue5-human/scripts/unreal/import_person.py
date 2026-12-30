"""Brings one person into any Unreal project, on the mannequin's skeleton. Run by `human.py import`.

Everything lands in /Game/Humans: <who>/ holds the mesh, its maps and its material instances, Shared/ the two parent materials and the weaves.
MI_<who>_clothes has the colours Shirt and Trousers to dye; MI_<who>_skin and _head have Tint.
"""
import json
import os

import unreal

FROM, WHO = os.environ["HUMAN_FROM"], os.environ["HUMAN_WHO"]
HOME, SHARED = "/Game/Humans/" + WHO, "/Game/Humans/Shared"
MANNEQUIN = "/Game/Characters/Mannequins"
VERSION = "1"    # of the parent materials: raise it when their graphs change, and the next import builds them again
WIDE = dict(denim=.064, twill=.05, flannel=.045, pique=.055, fleece=.06, knit=.085)    # as in engine/paint.py
DEEP = dict(denim=.8, twill=.7, flannel=.7, pique=.8, fleece=.7, knit=.25)
tools, lib, mel = unreal.AssetToolsHelpers.get_asset_tools(), unreal.EditorAssetLibrary, unreal.MaterialEditingLibrary


def need(what, why):
    if not what:
        raise RuntimeError(why)
    return what


def keep(asset):
    need(lib.save_loaded_asset(asset, False), f"could not save {asset.get_path_name()}: is the project open in the editor? Close it, or have the source control check the file out")
    return asset


def brought(file, folder, options=None):
    name = os.path.splitext(os.path.basename(file))[0]
    t = unreal.AssetImportTask()
    t.filename, t.destination_path, t.destination_name, t.automated, t.replace_existing, t.save = file, folder, name, True, True, False
    if options:
        t.options = options
    tools.import_asset_tasks([t])
    return need(lib.load_asset(f"{folder}/{name}"), f"Unreal did not import {file}")


def texture(name, folder=HOME):
    a = brought(f"{FROM}/{name}.png", folder)
    kind = name.rsplit("_", 1)[-1]
    if kind == "normal":
        a.set_editor_property("compression_settings", unreal.TextureCompressionSettings.TC_NORMALMAP)
        a.set_editor_property("srgb", False)
        a.set_editor_property("flip_green_channel", True)    # Blender's green points the other way
    elif kind == "masks":
        a.set_editor_property("compression_settings", unreal.TextureCompressionSettings.TC_MASKS)
        a.set_editor_property("srgb", False)
    return keep(a)


class Graph:
    """A material of a few nodes round some HLSL."""
    def __init__(s, name, **props):
        s.m, s.y = tools.create_asset(name, SHARED, unreal.Material, unreal.MaterialFactoryNew()), 0
        for k, v in props.items():
            s.m.set_editor_property(k, v)
        s.m.set_editor_property("used_with_skeletal_mesh", True)

    def node(s, kind, **props):
        s.y += 160
        x = mel.create_material_expression(s.m, getattr(unreal, "MaterialExpression" + kind), -900, s.y)
        for k, v in props.items():
            x.set_editor_property(k, v)
        return x

    def link(s, a, out, b, to):
        need(mel.connect_material_expressions(a, out, b, to), f"no link to {to}")

    def colour(s, name, c):
        return s.node("VectorParameter", parameter_name=name, default_value=unreal.LinearColor(*c))

    def picture(s, name, a, kind, uv=None):
        types = unreal.MaterialSamplerType
        x = s.node("TextureSampleParameter2D", parameter_name=name, texture=a, sampler_type={"colour": types.SAMPLERTYPE_COLOR, "normal": types.SAMPLERTYPE_NORMAL, "masks": types.SAMPLERTYPE_MASKS}[kind])
        if uv:
            s.link(uv, "", x, "UVs")
        return x

    def code(s, text, size=3, **ins):
        sizes = unreal.CustomMaterialOutputType
        x = s.node("Custom", output_type={1: sizes.CMOT_FLOAT1, 2: sizes.CMOT_FLOAT2, 3: sizes.CMOT_FLOAT3}[size], code=text)
        names = []
        for n in ins:
            i = unreal.CustomInput()
            i.set_editor_property("input_name", n)
            names.append(i)
        x.set_editor_property("inputs", names)
        for n, (a, out) in ins.items():
            s.link(a, out, x, n)
        return x

    def out(s, x, to):
        need(mel.connect_material_property(x, "", getattr(unreal.MaterialProperty, "MP_" + to)), f"no link to {to}")

    def done(s):
        mel.layout_material_expressions(s.m)
        mel.recompile_material(s.m)
        lib.set_metadata_tag(s.m, "HumanVersion", VERSION)
        return keep(s.m)


def parent(name, build, *pictures):
    """A shared material, made once. An old one is replaced by deleting it: the people who wear it are given the new one the next time they are imported."""
    path = f"{SHARED}/{name}_v{VERSION}"
    return lib.load_asset(path) if lib.does_asset_exist(path) else build(Graph(f"{name}_v{VERSION}", **SKIN if name == "M_Skin" else {"two_sided": True, **({"blend_mode": unreal.BlendMode.BLEND_MASKED} if name == "M_ClothLace" else {})}), *pictures)


SKIN = dict(blend_mode=unreal.BlendMode.BLEND_MASKED, shading_model=unreal.MaterialShadingModel.MSM_SUBSURFACE_PROFILE)


def skin(g, colour, normal, masks):
    c, n, k = g.picture("Colour", colour, "colour"), g.picture("Normal", normal, "normal"), g.picture("Masks", masks, "masks")
    v, tint = g.node("VertexColor"), g.colour("Tint", (1, 1, 1, 1))
    g.out(g.code("return C*T;", 3, C=(c, "RGB"), T=(tint, "")), "BASE_COLOR")
    g.out(g.code("return N;", 3, N=(n, "RGB")), "NORMAL")
    g.out(g.code("return K.r;", 1, K=(k, "RGB")), "ROUGHNESS")
    g.out(g.code("return .36*K.b;", 1, K=(k, "RGB")), "SPECULAR")
    g.out(g.code("return .16*K.g;", 1, K=(k, "RGB")), "OPACITY")    # how far light goes in
    g.out(g.code("return K.b;", 1, K=(k, "RGB")), "AMBIENT_OCCLUSION")
    g.out(g.code("return 1-step(.97,V.r);", 1, V=(v, "RGB")), "OPACITY_MASK")    # skin that clothes cover is cut
    return g.done()


def cloth(g, colour, normal, masks, weave, laced=False):
    c, n, k, v, uv = g.picture("Colour", colour, "colour"), g.picture("Normal", normal, "normal"), g.picture("Masks", masks, "masks"), g.node("VertexColor"), g.node("TextureCoordinate")
    shirt, trousers = g.colour("Shirt", (.45, .45, .44, 1)), g.colour("Trousers", (.05, .07, .12, 1))
    sw, tw = g.colour("ShirtWeave", (20, 20, .7, 0)), g.colour("TrousersWeave", (20, 20, .7, 0))    # repeats across the sheet, up it, and how strong
    a = g.picture("ShirtThreads", weave, "normal", g.code("return UV*W.xy;", 2, UV=(uv, ""), W=(sw, "")))
    b = g.picture("TrousersThreads", weave, "normal", g.code("return UV*W.xy;", 2, UV=(uv, ""), W=(tw, "")))
    fuzz = g.node("Fresnel", exponent=3., base_reflect_fraction=0.)    # loose fibres catch the light at the edges
    if laced:    # what is red in its vertex colour is lace or satin (trims.py), in a third colour; lace has holes
        trim = g.colour("Trim", (.75, .73, .70, 1))
        g.out(g.code("float3 D=lerp(lerp(S,T,step(.5,V.g)),R,step(.5,V.r)); return D*C*3.7*K.g*(1+F*.6);", 3, S=(shirt, ""), T=(trousers, ""), R=(trim, ""), V=(v, "RGB"), C=(c, "RGB"), K=(k, "RGB"), F=(fuzz, "")), "BASE_COLOR")
        g.out(g.code("return lerp(1,A,step(.5,V.r));", 1, V=(v, "RGB"), A=(c, "A")), "OPACITY_MASK")
        g.out(g.code("float2 w=(V.g>.5?B.xy*Q.z:A.xy*P.z)*(1-step(.5,V.r)); return normalize(float3(N.xy/max(N.z,.2)+w,1));", 3, V=(v, "RGB"), N=(n, "RGB"), A=(a, "RGB"), B=(b, "RGB"), P=(sw, ""), Q=(tw, "")), "NORMAL")
    else:
        g.out(g.code("return lerp(S,T,step(.5,V.g))*C*3.7*K.g*(1+F*.6);", 3, S=(shirt, ""), T=(trousers, ""), V=(v, "RGB"), C=(c, "RGB"), K=(k, "RGB"), F=(fuzz, "")), "BASE_COLOR")
        g.out(g.code("float2 w=V.g>.5?B.xy*Q.z:A.xy*P.z; return normalize(float3(N.xy/max(N.z,.2)+w,1));", 3, V=(v, "RGB"), N=(n, "RGB"), A=(a, "RGB"), B=(b, "RGB"), P=(sw, ""), Q=(tw, "")), "NORMAL")
    g.out(g.code("return K.r;", 1, K=(k, "RGB")), "ROUGHNESS")
    g.out(g.code("return .22;", 1, K=(k, "RGB")), "SPECULAR")
    g.out(g.code("return K.g;", 1, K=(k, "RGB")), "AMBIENT_OCCLUSION")
    return g.done()


def dressed_in(said, colours, *pictures):
    """The parent for somebody's clothes: with lace, satin and their colour for whoever wears any."""
    if not (said.get("lace") or said.get("bows") or said.get("headdress")):
        return parent("M_Cloth", cloth, *pictures)
    colours["Trim"] = (*said.get("trim_colour", (.75, .73, .70)), 1)
    return parent("M_ClothLace", lambda *a: cloth(*a, laced=True), *pictures)


def shoe(g, colour):
    c, tint = g.picture("Colour", colour, "colour"), g.colour("Tint", (1, 1, 1, 1))
    g.out(g.code("return C*T;", 3, C=(c, "RGB"), T=(tint, "")), "BASE_COLOR")
    g.out(g.node("Constant", r=.6), "ROUGHNESS")
    return g.done()


def shoe_bumped(g, colour, normal):
    g.out(g.picture("Normal", normal, "normal"), "NORMAL")
    return shoe(g, colour)


def worn(slot, material, pictures, colours):
    name = f"MI_{WHO}_{slot}"
    i = lib.load_asset(f"{HOME}/{name}") if lib.does_asset_exist(f"{HOME}/{name}") else tools.create_asset(name, HOME, unreal.MaterialInstanceConstant, unreal.MaterialInstanceConstantFactoryNew())
    mel.set_material_instance_parent(i, material)
    for k, a in pictures.items():
        mel.set_material_instance_texture_parameter_value(i, k, a)
    for k, c in colours.items():
        mel.set_material_instance_vector_parameter_value(i, k, unreal.LinearColor(*c))
    mel.update_material_instance(i)
    return keep(i)


def materials(said):
    with open(f"{FROM}/{WHO}_body.json") as f:
        sheets = json.load(f)
    maps = lambda slot: [texture(f"{WHO}_{slot}_{k}") for k in ("colour", "normal", "masks")]
    three = lambda m: dict(zip(("Colour", "Normal", "Masks"), m))
    weaves = {s["weave"]: texture(f"weave_{s['weave']}_normal", SHARED) for s in sheets.values()}
    body, head, clothes = maps("skin"), maps("head"), maps("clothes")
    flesh = parent("M_Skin", skin, *body)
    dark = said["dark"]
    out = dict(skin=worn("skin", flesh, three(body), dict(Tint=(dark, dark * .97, dark * .94, 1))), head=worn("head", flesh, three(head), dict(Tint=(1, 1, 1, 1))))
    pictures, colours = three(clothes), dict(Shirt=(*said["shirt_colour"], 1), Trousers=(*said["trousers_colour"], 1))
    for part, s in sheets.items():
        kind, (across, up) = s["weave"], s["metres"]
        pictures[part.capitalize() + "Threads"] = weaves[kind]
        colours[part.capitalize() + "Weave"] = (across / WIDE[kind], up / WIDE[kind], DEEP[kind], 0)
    out["clothes"] = worn("clothes", parent("M_Cloth", cloth, *clothes, next(iter(weaves.values()))), pictures, colours)
    pair = dict(Colour=texture(f"{WHO}_shoes_colour"))
    if os.path.exists(f"{FROM}/{WHO}_shoes_normal.png"):
        pair["Normal"] = texture(f"{WHO}_shoes_normal")
    out["shoes"] = worn("shoes", parent("M_ShoesBumped", shoe_bumped, *pair.values()) if "Normal" in pair else parent("M_Shoes", shoe, *pair.values()), pair, {})
    return out


def mesh(wear):
    skeleton = need(lib.load_asset(MANNEQUIN + "/Meshes/SK_Mannequin"), "the project has no " + MANNEQUIN + "/Meshes/SK_Mannequin")
    body = lib.load_asset(MANNEQUIN + "/Rigs/PA_Mannequin") if lib.does_asset_exist(MANNEQUIN + "/Rigs/PA_Mannequin") else None
    u = unreal.FbxImportUI()
    u.import_as_skeletal, u.mesh_type_to_import, u.skeleton, u.physics_asset = True, unreal.FBXImportType.FBXIT_SKELETAL_MESH, skeleton, body
    u.import_materials = u.import_textures = u.import_animations = u.create_physics_asset = False
    how = u.skeletal_mesh_import_data
    how.set_editor_property("vertex_color_import_option", unreal.VertexColorImportOption.REPLACE)
    how.set_editor_property("normal_import_method", unreal.FBXNormalImportMethod.FBXNIM_IMPORT_NORMALS)
    how.set_editor_property("update_skeleton_reference_pose", False)    # the mannequin's own rest pose stays, or its animations bend
    how.set_editor_property("use_t0_as_ref_pose", False)
    m = brought(f"{FROM}/{WHO}.fbx", HOME, u)
    slots = list(m.materials)
    names = [str(x.material_slot_name) for x in slots]
    need(names == ["skin", "clothes", "shoes", "head"], f"the mesh came in with the slots {names}")
    for x in slots:
        x.set_editor_property("material_interface", wear[str(x.material_slot_name)])
    m.set_editor_property("materials", slots)
    if body:
        m.set_editor_property("physics_asset", body)
    edit = unreal.get_editor_subsystem(unreal.SkeletalMeshEditorSubsystem)
    need(edit.regenerate_lod(m, 4, True, False), "Unreal made no lower levels")    # not Nanite: it drops the vertex colours that hide covered skin
    keep(m)
    size = m.get_bounds().box_extent
    unreal.log(f"HUMAN {WHO}: {size.z * 2:.0f} cm tall, points at each level {[edit.get_num_verts(m, i) for i in range(edit.get_lod_count(m))]}, slots {names}")


with open(f"{FROM}/{WHO}_said.json") as f:
    mesh(materials(json.load(f)["body_is"]))
unreal.log(f"HUMAN {WHO} done")
