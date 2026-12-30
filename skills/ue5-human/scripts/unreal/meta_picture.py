"""Takes a person's stills and moving pictures in play, a MetaHuman's or one of the open route. Run by `human.py import` in a windowless editor, which it closes.

In play, because outside it the editor lets a MetaHuman's head part from the neck. Every frame is one thirtieth of a second
of the person's time, however long the computer needs for it, and a clip is a whole turn of its animation: it loops.

HUMAN_WHO, HUMAN_FROM (their folder) and HUMAN_BLUEPRINT (/Game/.../BP_who). HUMAN_ONLY may name some of: stills, walk, run, turn, face (up close, for people whose face has morph targets).
Writes <HUMAN_FROM>/unreal_<view>.png, <HUMAN_FROM>/frames/<clip>_<view>_0000.png and on, and film.json, which video.py reads.
Nothing is saved to the project: the level and the floor's material are new ones that are never kept.
"""
import glob
import json
import math
import os
import time
import traceback

import unreal

FROM, WHO, BLUEPRINT = (os.environ["HUMAN_" + k].replace("\\", "/") for k in ("FROM", "WHO", "BLUEPRINT"))
ONLY = os.environ.get("HUMAN_ONLY", "stills walk run turn face").replace(",", " ").split()
ANIMS = "/Game/Characters/Mannequins/Anims/Unarmed/"
IDLE = "MM_Idle"
FPS, WIDE, HIGH = 30, 960, 1200
STEPS = 4    # the engine goes on by this many for every picture: at 30 a second a runner's head goes so far in one that the hair flies apart
LEAD = 8    # pictures from before the first one: hair never swings twice the same, so video.py fades the end of a clip into these, and they run on into its beginning
SETTLE, START = 60, 30    # frames before the first picture, for hair to come to rest and light to gather; over how many of them they come up to speed
# view: (camera from, camera to, field of view), in centimetres; the person faces +Y
BY_HEAD = ("face", "near", "close", "aside")    # their heights count from the head bone, or the tall lose their hair and the short are seen from above
STILLS = {"face": ((18, 95, 7), (0, 5, 4), 28), "near": ((60, 150, 10), (0, 0, -15), 34), "front": ((50, 520, 115), (0, 0, 85), 20), "back": ((-70, -520, 125), (0, 0, 85), 20)}
LIKE = f"{FROM}/{WHO}_likeness.json"    # somebody made from pictures: they are also seen as the camera of the front one saw them
if os.path.exists(LIKE):
    STILLS["like"] = None
LAYERS = {"all": "body hair clothes", "hair": "body hair", "body": "body", "clothes": "clothes"}    # picture: what is seen in it. Hair once hidden stays hidden: it comes back tangled
CLIPS = {"walk": ("Walk/MF_Unarmed_Walk_Fwd", {"quarter": ((-300, 430, 125), (0, 0, 85), 20), "side": ((-520, 0, 105), (0, 0, 85), 20)}),
         "run": ("Jog/MF_Unarmed_Jog_Fwd", {"quarter": ((-300, 430, 125), (0, 0, 84), 23), "side": ((-520, 0, 105), (0, 0, 84), 23)}),
         "turn": (IDLE, {"front": ((0, 520, 115), (0, 0, 85), 20)}),
         "face": (IDLE, {"close": ((8, 80, 6), (0, 5, 4), 26), "aside": ((-62, 55, 6), (0, 5, 4), 26)})}
# What the face does in the clip `face`: morph target (both sides, where it has two): (second, how much), ... between which it eases. It ends as it began: the clip loops.
BLINK = lambda t: ((t, 0), (t + .09, 1), (t + .13, 1), (t + .30, 0))
FACE = {"eyeBlink": (*BLINK(.35), *BLINK(2.05), *BLINK(4.95)),
        "eyeLookOut_L": ((.8, 0), (.92, .55), (1.75, .55), (1.9, 0)), "eyeLookIn_R": ((.8, 0), (.92, .55), (1.75, .55), (1.9, 0)), "browOuterUp": ((.85, 0), (1.1, .3), (1.7, .3), (2., 0)),
        "mouthSmile": ((2.1, 0), (2.6, .65), (3., .6), (3.3, .22), (4.5, .22), (4.9, .5), (5.6, 0)), "cheekSquint": ((2.2, 0), (2.6, .5), (3.2, .15), (4.6, .15), (4.9, .4), (5.5, 0)),
        # "hello there"
        "jawOpen": ((3.1, 0), (3.22, .28), (3.34, .14), (3.5, .26), (3.62, .09), (3.72, .09), (3.86, .27), (4.02, .12), (4.2, 0)),
        "mouthFunnel": ((3.36, 0), (3.52, .45), (3.68, .1), (3.9, .1), (4.02, .25), (4.2, 0)), "mouthPucker": ((3.42, 0), (3.56, .3), (3.68, 0)), "mouthStretch": ((3.1, 0), (3.22, .12), (3.36, 0), (3.72, 0), (3.86, .12), (4., 0)),
        "mouthUpperUp": ((2.2, 0), (2.6, .22), (3.0, .22), (3.22, .42), (3.4, .22), (3.66, .30), (3.86, .45), (4.1, .1), (4.9, .15), (5.5, 0)), "browInnerUp": ((3.05, 0), (3.3, .35), (3.9, .1), (4.3, 0))}    # the lip that rises shows the upper teeth, as in anybody who speaks
FACE_LASTS = 6    # seconds
GROUND = """float2 at = abs(frac(P.xy * SIZE / Every + .5) - .5) * Every;
float2 soft = max(fwidth(P.xy * SIZE), .01);
float2 line2 = 1 - smoothstep(.35, .35 + soft, at);
return lerp(float3(.20, .195, .185), float3(.13, .127, .12), max(line2.x, line2.y)) * (1 - Far);"""
BACKDROP = (.21, .215, .22)
FLOOR = 400    # metres


def spawn(kind, at=(0, 0, 0), turn=(0, 0, 0), tag=None):
    actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    make = actors.spawn_actor_from_class if isinstance(kind, type) else actors.spawn_actor_from_object
    a = make(kind, unreal.Vector(*at), unreal.Rotator(roll=turn[0], pitch=turn[1], yaw=turn[2]))
    if tag:
        a.set_editor_property("tags", [tag])    # play makes a copy of everything: this finds it again
    return a


def material(name, build, **props):
    m = unreal.AssetToolsHelpers.get_asset_tools().create_asset(name, "/Game/Humans/Film", unreal.Material, unreal.MaterialFactoryNew())
    for k, v in props.items():
        m.set_editor_property(k, v)
    mel = unreal.MaterialEditingLibrary

    def node(kind, **props):
        x = mel.create_material_expression(m, getattr(unreal, "MaterialExpression" + kind), -600, 0)
        for k, v in props.items():
            x.set_editor_property(k, v)
        return x
    for x, to in build(node, mel.connect_material_expressions):
        mel.connect_material_property(x, "", getattr(unreal.MaterialProperty, to))
    mel.recompile_material(m)
    return m


def ground(node, link):
    """Plain paving, which melts into the backdrop with distance: no horizon."""
    def custom(code, **inputs):
        names = [unreal.CustomInput() for _ in inputs]
        for i, k in zip(names, inputs):
            i.set_editor_property("input_name", k)
        x = node("Custom", code=code, output_type=unreal.CustomMaterialOutputType.CMOT_FLOAT3, inputs=names)
        for k, v in inputs.items():
            link(v, "", x, k)
        return x
    far = custom("return smoothstep(500., 2200., D);", D=node("PixelDepth"))
    yield custom(GROUND.replace("SIZE", f"{FLOOR}."), P=node("LocalPosition"), Every=node("ScalarParameter", parameter_name="Every", default_value=150), Far=far), "MP_BASE_COLOR"
    yield custom("return Far * C;", Far=far, C=node("Constant3Vector", constant=unreal.LinearColor(*BACKDROP))), "MP_EMISSIVE_COLOR"
    yield node("Constant", r=.9), "MP_ROUGHNESS"
    yield node("Constant", r=.1), "MP_SPECULAR"


def backdrop(node, link):
    yield node("Constant3Vector", constant=unreal.LinearColor(*BACKDROP)), "MP_EMISSIVE_COLOR"


def scene():
    """Soft daylight, the same for everybody."""
    unreal.EditorLoadingAndSavingUtils.new_blank_map(False)
    world = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
    for command in ("r.TextureStreaming 0", "t.MaxFPS 0"):    # whole textures at once: half-loaded ones look like cracked skin
        unreal.SystemLibrary.execute_console_command(world, command)
    clock = world.get_world_settings()
    clock.set_editor_property("min_undilated_frame_time", 1 / FPS / STEPS)    # not less and not more: every frame is as long as the last
    clock.set_editor_property("max_undilated_frame_time", 1 / FPS / STEPS)
    sun = spawn(unreal.DirectionalLight, turn=(0, -42, -65)).light_component
    sun.set_editor_property("mobility", unreal.ComponentMobility.MOVABLE)
    sun.set_intensity(1.15)
    sun.set_light_color(unreal.LinearColor(1, .95, .88))
    sun.set_editor_property("light_source_angle", 6.)    # a thin haze before it: soft edges to the shadows
    sky = spawn(unreal.SkyLight).light_component
    sky.set_editor_property("source_type", unreal.SkyLightSourceType.SLS_SPECIFIED_CUBEMAP)    # a sky captured in this short a life is black
    sky.set_editor_property("cubemap", unreal.load_asset("/Engine/MapTemplates/Sky/DaylightAmbientCubemap"))
    sky.set_editor_property("mobility", unreal.ComponentMobility.MOVABLE)
    sky.set_intensity(.6)
    for shape, size, look, tag in (("Plane", FLOOR, material("M_ground", ground), "ground"), ("Sphere", 700, material("M_backdrop", backdrop, shading_model=unreal.MaterialShadingModel.MSM_UNLIT, two_sided=True), None)):
        mesh = spawn(unreal.StaticMeshActor, tag=tag).static_mesh_component
        mesh.set_editor_property("mobility", unreal.ComponentMobility.MOVABLE)
        mesh.set_static_mesh(unreal.load_asset("/Engine/BasicShapes/" + shape))
        mesh.set_material(0, look)
        mesh.set_world_scale3d(unreal.Vector(size, size, size))
        mesh.set_cast_shadow(False)
        mesh.set_editor_property("affect_dynamic_indirect_lighting", tag == "ground")
    fixed = unreal.PostProcessSettings()    # the same exposure for every person, or a white shirt darkens a face
    for k, v in dict(auto_exposure_min_brightness=1., auto_exposure_max_brightness=1., vignette_intensity=0.).items():
        fixed.set_editor_property("override_" + k, True)
        fixed.set_editor_property(k, v)
    for n in range(max(len(STILLS), *(len(v) for _, v in CLIPS.values()))):
        eye = spawn(unreal.SceneCapture2D, tag=f"eye{n}").capture_component2d
        film = unreal.RenderingLibrary.create_render_target2d(world, WIDE, HIGH, unreal.TextureRenderTargetFormat.RTF_RGBA8_SRGB)
        for k, v in dict(texture_target=film, capture_source=unreal.SceneCaptureSource.SCS_FINAL_COLOR_LDR, post_process_settings=fixed, capture_every_frame=False, capture_on_movement=False,
                         always_persist_rendering_state=True,    # light and edges settle over frames
                         # as in a game, but off in a capture unless one asks: without it the shadow hair throws is grain, one stray ray for every pixel, new in each frame
                         show_flag_settings=[unreal.EngineShowFlagsSetting(show_flag_name="TemporalAA", enabled=True)]).items():
            eye.set_editor_property(k, v)
    blueprint = unreal.load_asset(BLUEPRINT)
    if not blueprint:
        raise RuntimeError(f"{BLUEPRINT} is not in this project")
    person = spawn(blueprint, tag="person")
    # Now and not in play: every property set on a blueprint's part builds all its parts anew, and those in hand are rubbish from then on
    for kind, k, v in ((unreal.SkeletalMeshComponent, "visibility_based_anim_tick_option", unreal.VisibilityBasedAnimTickOption.ALWAYS_TICK_POSE_AND_REFRESH_BONES),    # a hidden body still has to lead the clothes
                       (unreal.LODSyncComponent, "forced_lod", 0)):
        for i in range(len(person.get_components_by_class(kind))):
            person.get_components_by_class(kind)[i].set_editor_property(k, v)


def eased(keys, t):
    """Where a morph target stands at a second."""
    if t <= keys[0][0]:
        return keys[0][1]
    for (a, x), (b, y) in zip(keys, keys[1:]):
        if t <= b:
            f = (t - a) / max(b - a, 1e-6)
            return x + (y - x) * f * f * (3 - 2 * f)
    return keys[-1][1]


class Film:
    def __init__(s):
        s.began, s.files, s.clips = time.time(), [], {}
        s.reel = s.roll()    # every `yield` in it lets the engine go on by one frame
        s.hook = unreal.register_slate_post_tick_callback(s.tick)

    def tick(s, _):
        try:
            next(s.reel)
        except StopIteration:
            unreal.log(f"HUMAN pictures of {WHO} done")
            s.end()
        except Exception:
            unreal.log_error(traceback.format_exc())
            s.end()

    def say(s, what):
        unreal.log(f"HUMAN {time.time() - s.began:.0f} s: {what}")

    def one(s, tag):
        return unreal.GameplayStatics.get_all_actors_with_tag(s.world, tag)[0]

    def roll(s):
        scene()    # in here, so that the editor closes if it fails
        for name, anim, act in [("stills", IDLE, s.stills), *((n, CLIPS[n][0], s.clip) for n in CLIPS)]:
            if name in ONLY:    # a play of its own for each, with the person in its first pose from the start and every frame drawn: hair that is moved in a jump or unseen flies apart
                s.spin, s.speaks = name == "turn", name == "face"
                if s.speaks and not s.morphs():    # a MetaHuman's face moves by its rig
                    continue
                s.animate(anim)
                yield from s.play()
                yield from s.ready(name)
                yield from act(name)
                yield from s.stop()
        with open(FROM + "/film.json", "w", encoding="utf-8") as f:
            json.dump(dict(who=WHO, fps=FPS, clips=s.clips), f, indent=1)

    def play(s):
        level = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
        for _ in range(5):
            yield
        level.editor_play_simulate()    # its first frames nobody draws, but nobody moves in them either
        until = time.time() + 300
        while not level.is_in_play_in_editor():
            if time.time() > until:
                raise RuntimeError("play did not start")
            yield
        yield
        s.world = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_game_world()
        s.person, s.floor = s.one("person"), s.one("ground")
        s.eyes = []
        while unreal.GameplayStatics.get_all_actors_with_tag(s.world, f"eye{len(s.eyes)}"):
            s.eyes.append(s.one(f"eye{len(s.eyes)}"))
        far = s.way[-1] - s.way[0]    # how far one turn of the animation walks: the paving must come out even
        s.floor.static_mesh_component.create_dynamic_material_instance(0).set_scalar_parameter_value("Every", far / max(round(far / 150), 1) if far > 1 else 150)
        s.parts()

    def parts(s):
        meshes = {c.get_name(): c for c in s.person.get_components_by_class(unreal.SkeletalMeshComponent)}
        s.body, s.epics = meshes["Body"], "Face" in meshes
        grooms = s.person.get_components_by_class(unreal.GroomComponent)
        s.hair = [g for g in grooms if g.get_name() == "Hair"]
        s.layers = dict(body=[*(meshes[n] for n in ("Body", "Face") if n in meshes), *(g for g in grooms if g not in s.hair)], hair=s.hair, clothes=[m for n, m in meshes.items() if n not in ("Body", "Face")])

    def aim(s, views):
        s.now = dict(zip(views, s.eyes))
        for view, eye in s.now.items():
            if view == "like":
                s.as_pictured(eye)
                continue
            at, to, wide = views[view]
            at, to = unreal.Vector(*at), unreal.Vector(*to)
            if view in BY_HEAD:
                head = s.body.get_socket_location("head").z
                at.z, to.z = at.z + head, to.z + head
            eye.set_actor_location_and_rotation(at, unreal.MathLibrary.find_look_at_rotation(at, to), False, True)
            eye.capture_component2d.set_editor_property("fov_angle", wide)

    def as_pictured(s, eye):
        """The camera face.py worked out, carried along with the head from how it was built to how it is held now. It looks straight ahead: pictures.py cuts out the part the picture shows."""
        with open(LIKE, encoding="utf-8") as f:
            c = json.load(f)
        row = lambda k, sign=1: unreal.Vector(*(sign * a * b for a, b in zip(c["R"][k], (1, -1, 1))))    # its right, away and up, in Unreal's axes
        middle = unreal.Vector(*(100 * a * b for a, b in zip(c["middle"], (1, -1, 1))))
        away = row(1)
        built = unreal.AnimPoseExtensions.get_ref_bone_pose(unreal.AnimPoseExtensions.get_reference_pose(s.body.get_skeletal_mesh_asset().skeleton), "head", unreal.AnimPoseSpaces.WORLD)
        moved = lambda t: unreal.MathLibrary.compose_transforms(unreal.MathLibrary.make_relative_transform(t, built), s.body.get_socket_transform("head"))
        at = moved(unreal.Transform(middle - away * (100 * c["far"]), unreal.MathLibrary.make_rot_from_xz(away, row(2)), unreal.Vector(1, 1, 1)))
        eye.set_actor_location_and_rotation(at.translation, at.rotation.rotator(), False, True)
        (w, h), (x, y), focal = c["size"], c["at"], c["scale"] * c["far"]
        half = max(max(x, w - x), max(y, h - y) * WIDE / HIGH) / focal    # as wide as it takes to have the whole picture in it
        eye.capture_component2d.set_editor_property("fov_angle", 2 * math.degrees(math.atan(half)))
        with open(LIKE, "w", encoding="utf-8") as f:
            json.dump(dict(c, half=half), f)

    def look(s):
        for eye in s.now.values():
            eye.capture_component2d.capture_scene()

    def keep(s, path):
        """path has a {} for the view."""
        for view, eye in s.now.items():
            to = f"{FROM}/{path.format(view)}.png"
            os.makedirs(os.path.dirname(to), exist_ok=True)
            if os.path.exists(to):
                os.remove(to)
            unreal.ImageWriteBlueprintLibrary.export_to_disk(eye.capture_component2d.get_editor_property("texture_target"), to, unreal.ImageWriteOptions(format=unreal.DesiredImageFormat.PNG, compression_quality=0, overwrite_file=True, async_=True))
            s.files.append(to)

    def morphs(s):
        person = next(x for x in unreal.get_editor_subsystem(unreal.EditorActorSubsystem).get_all_level_actors() if x.actor_has_tag("person"))
        body = next(c.get_skeletal_mesh_asset() for c in person.get_components_by_class(unreal.SkeletalMeshComponent) if c.get_name() == "Body")
        names = set(map(str, body.get_all_morph_target_names())) if hasattr(body, "get_all_morph_target_names") else set()
        s.moves = {n: keys for m, keys in FACE.items() for n in (m, m + "_L", m + "_R") if n in names}
        return s.moves

    def animate(s, anim):
        """Before play: the first pose is there from the start."""
        a = unreal.load_asset(ANIMS + anim)
        if not a:
            raise RuntimeError(f"no {ANIMS + anim} in this project")
        person = next(x for x in unreal.get_editor_subsystem(unreal.EditorActorSubsystem).get_all_level_actors() if x.actor_has_tag("person"))
        body = next(c for c in person.get_components_by_class(unreal.SkeletalMeshComponent) if c.get_name() == "Body")
        s.length = a.get_play_length()
        s.turns = 1
        if s.speaks:    # whole turns of the animation, for as long as the face has something to do
            s.turns = max(math.ceil(FACE_LASTS / s.length - .01), 1)
        s.count = max(round(s.length * FPS), 1)
        body.override_animation_data(a, True, True, s.length * (-SETTLE % s.count) / s.count, 0)    # it stands still but for what pose() says
        person.set_actor_rotation(unreal.Rotator(yaw=-360 * SETTLE / s.count if s.spin else 0), True)
        s.way = [unreal.AnimPoseExtensions.get_bone_pose(unreal.AnimPoseExtensions.get_anim_pose_at_time(a, s.length * k / s.count, unreal.AnimPoseEvaluationOptions()), "root", unreal.AnimPoseSpaces.WORLD).translation.y for k in range(s.count + 1)]

    def pose(s, k):
        """The k-th frame, or between two, below zero for those before the first: the person on the spot, the ground passing under them just as fast as the animation walks."""
        turns, at = divmod(k, s.count)
        s.body.set_position(s.length * at / s.count, False)
        n = min(int(at), s.count - 1)
        s.floor.set_actor_location(unreal.Vector(0, -(turns * (s.way[-1] - s.way[0]) + s.way[n] + (at - n) * (s.way[n + 1] - s.way[n]) - s.way[0]), 0), False, True)
        if s.speaks:
            for n, keys in s.moves.items():
                s.body.set_morph_target(n, eased(keys, max(k, 0) / FPS), False)
        if s.spin:
            for a in (s.person, s.floor):    # as on a turntable
                a.set_actor_rotation(unreal.Rotator(yaw=360 * k / s.count), True)

    def frames(s, last):
        """From standing still to the last frame, every step drawn. Yields the number of each whole frame from -LEAD on, and None between them."""
        for n in range((SETTLE + START + last) * STEPS):
            t = n / STEPS
            s.pose(t * t / 4 / START - SETTLE if t < 2 * START else t - SETTLE - START)    # an even push up to full speed
            yield None    # the engine takes up the pose
            s.look()
            if n % STEPS == 0 and t >= SETTLE + START - LEAD:
                yield round(t) - SETTLE - START

    def ready(s, name):
        """Until the engine has nothing left to compile or load. What a first look asks for only shows in the next."""
        s.aim(CLIPS[name][1] if name in CLIPS else STILLS)
        quiet, until = 0, time.time() + 900
        while quiet < 5:
            began = time.time()
            unreal.AutomationLibrary.finish_loading_before_screenshot()
            quiet = quiet + 1 if time.time() - began < .1 else 0
            if time.time() > until:
                raise RuntimeError("the engine is still loading after 15 minutes")
            s.pose(-SETTLE)
            s.look()
            yield
        s.say(f"{name}: everything is loaded")

    def rest(s, frames):
        for _ in range(frames * STEPS):
            yield
            s.look()

    def stills(s, _):
        yield from s.rest(SETTLE // 2)
        s.aim(STILLS)    # the head is held as it will be only now
        yield from s.rest(SETTLE // 2)
        s.keep("unreal_{}")
        s.aim({"": STILLS["front"]})
        for name, seen in LAYERS.items():
            for layer, parts in s.layers.items():
                for p in parts:
                    p.set_visibility(layer in seen.split(), False)
            if not s.epics:
                s.undress(seen.split())
            yield from s.rest(10)
            s.keep(f"unreal_layer_{name}{{}}")
        s.say("stills taken")

    def undress(s, seen):
        """The open route: its skin leaves out what clothes cover, for as long as they are on. Before Unreal 5.9 the clothes are slots of the body itself."""
        slots = [str(x.material_slot_name).split(".")[0].split("_0")[0] for x in s.body.get_skeletal_mesh_asset().materials]
        for i, slot in enumerate(slots):
            s.body.create_dynamic_material_instance(i).set_scalar_parameter_value("Dressed", float("clothes" in seen and bool(s.layers["clothes"] or "clothes" in slots)))
            if "clothes" in slots:
                s.body.show_material_section(i, i, ("clothes" if slot in ("clothes", "shoes") else "body") in seen, 0)
        if "clothes" in slots:
            s.body.set_visibility("body" in seen or "clothes" in seen, False)

    def clip(s, name):
        for old in glob.glob(f"{glob.escape(FROM)}/frames/{name}_*.png"):
            os.remove(old)
        feet = []
        many = s.count * s.turns
        for k in s.frames(many):
            if k is None:
                yield
            elif k < 0:
                s.keep(f"frames/{name}_{{}}_lead_{k + LEAD:04d}")
            else:
                s.keep(f"frames/{name}_{{}}_{k:04d}")
                feet.append(s.body.get_socket_location("foot_l").y)
        if len(feet) != many or not s.spin and not s.speaks and max(feet) - min(feet) < 20:
            raise RuntimeError(f"{name}: {len(feet)} frames of {many}, or the feet do not move")
        s.clips[name] = dict(frames=many, views=[f"frames/{name}_{v}_%04d.png" for v in s.now], leads=[f"frames/{name}_{v}_lead_%04d.png" for v in s.now])
        s.say(f"{name}: {many} frames, {s.way[-1] - s.way[0]:.0f} cm")

    def stop(s):
        level = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
        while not all(os.path.exists(f) for f in s.files):    # they are written on the side
            yield
        s.world = s.person = s.floor = s.body = s.hair = s.layers = s.eyes = s.now = None    # what is still held of a play keeps it from closing
        level.editor_request_end_play()
        while level.is_in_play_in_editor():
            yield

    def end(s):
        unreal.unregister_slate_post_tick_callback(s.hook)
        unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).editor_request_end_play()
        unreal.EditorPythonScripting.set_keep_python_script_alive(False)    # and with that it closes


unreal.EditorPythonScripting.set_keep_python_script_alive(True)    # or the editor closes before it has drawn a frame
Film()
