"""What a person file may say, the wardrobe it picks from, and what is assumed when it says nothing.

One with `preset` is a MetaHuman. One with `source` (a head from Sketchfab) or `skin` (one of MakeHuman's) has an open head on a MakeHuman body: see people/open.
A person file is Python, so its rules can be written as they are thought: plain assignments, with `np` and `EYES` at hand.
It runs as code. Read one from somebody else before you build it.
"""
import importlib.util
import json
import os
import re

import numpy as np

EYES = np.array((0, -.1100, 1.6655))    # between the fronts of the eyes, on everybody, in metres

# name: (where it lies in packs/, or where a woman's and where a man's does, its weave, how much too big it is cut, how deep its hem is, whatever else it needs)
# picture, bumps and folds: how much of the garment's own photograph, of its relief and of the fine folds of its hanging is painted, 0 to 1. longer: metres added to its length. lined: its openings are turned in. level: its hem is
# cut in arches. wide_neck: a woman's undershirt has no straps under it.
SHIRTS = dict(
    tee=(("shirts01/clothes/joepal_crude_t-shirt_female", "shirts01/clothes/toigo_basic_tucked_t-shirt"), "pique", .03, .012, dict(seams=dict(shirt=0), longer=.075, lined=True, wide_neck=True)),
    polo=("shirts01/clothes/namuhekam_male_polo_shirt", "pique", .035, .015, dict(seams=dict(shirt=.45), bumps=dict(shirt=0))),
    flannel=("shirts02/clothes/elvs_male_shirt_untucked_bd1", "flannel", .075, .010, dict(buttons=True, plaid=.080, plaid_line=True, button=(.30, .26, .20))),
    button_up=("shirts02/clothes/elvs_male_shirt_untucked_bd1", "twill", .075, .010, dict(buttons=True, button=(.30, .28, .24))),
    knit=("shirts02/clothes/mindfront_knitted_sweater_01", "knit", .06, 0, dict(longer=.045, rib=dict(shirt=.05), seams=dict(shirt=0))),
    sweater=("shirts02/clothes/janexx_old_female_sweater", "knit", .06, 0, dict(rib=dict(shirt=.05), seams=dict(shirt=0), picture=dict(shirt=0), bumps=dict(shirt=0), level=True)),    # its own picture has patches and a fox
    fisherman=("shirts01/clothes/toigo_fisherman_sweater", "knit", .06, 0, dict(rib=dict(shirt=.05), seams=dict(shirt=0))),
    blouse=("shirts03/clothes/elvs_ruffle_sleeve_peasant_blouse_1", "pique", .05, .012, dict(seams=dict(shirt=0))),
)
TROUSERS = dict(
    straight_jeans=("pants02/clothes/elvs_jeans_straight_leg", "denim", .05, .016),
    bootcut_jeans=("pants02/clothes/elvs_jeans_bootcut", "denim", .05, .016),
    slim_jeans=("pants02/clothes/punkduck_female_tight_jeans", "denim", .02, .014),
    cargo=("pants01/clothes/cortu_cargo_pants", "twill", .04, .02),
    twill=("pants02/clothes/mindfront_male_trousers_1", "twill", .03, .02, dict(picture=dict(trousers=.12), bumps=dict(trousers=.2), folds=dict(trousers=.6))),    # it shows old jeans, creased dark at the shins
    worn_jeans=("pants02/clothes/mindfront_female_trousers_1", "twill", .03, .02),
    # skirts, which skirts.py makes round the person: nobody's model
    pencil_skirt=("made/skirts/pencil", "twill", 0, .02), straight_skirt=("made/skirts/straight", "denim", 0, .02), skater_skirt=("made/skirts/skater", "twill", 0, .012), midi_skirt=("made/skirts/midi", "pique", 0, .015),
    ruffled_skirt=("made/skirts/ruffled", "pique", 0, .008), tiered_skirt=("made/skirts/tiered", "pique", 0, .008),
)
SHOES = dict(
    ankle_boots="shoes01/clothes/toigo_ankle_boots_male", ankle_boots_slim="shoes01/clothes/toigo_ankle_boots_female", flats="shoes01/clothes/toigo_flats", ballet_flats="shoes01/clothes/toigo_ballet_flats",
    sneakers="shoes02/clothes/culturalibre_sneakers", running="shoes02/clothes/punkduck_running_shoes_01", tennis="shoes02/clothes/punkduck_tennis_shoes",
    oxford="shoes02/clothes/mindfront_shoes_oxford_male", biker_boots="shoes03/clothes/mindfront_shoes_biker_boots_male", winter_boots="shoes03/clothes/punkduck_winter_boots",
)
# Assumed by gender. dark: how much the materials darken the painted skin. shade and tone: how light and what colour it is painted.
WOMAN = dict(dark=.48, shade=.76, tone=(.95, .86, .82), shoulders=(.166, .230), shirt="tee", trousers="slim_jeans", shoes="sneakers")
MAN = dict(dark=.54, shade=.82, tone=(.94, .83, .77), shoulders=(.180, .252), shirt="button_up", trousers="straight_jeans", shoes="ankle_boots")
BOTH = dict(wrinkles=.4, spots=.3, shape={}, shirt_colour=(.45, .45, .44), trousers_colour=(.05, .07, .12), trousers_tint=(1., 1., 1.))
BODY = dict(gender=None, age=.5, muscle=.5, weight=.5, height=.5, proportions=.5, race=(0, 0, 1))
# One of every value a file may give, of its kind. SKILL.md says what they do.
RULE = lambda c, sat, X, Y, Z: c < .3
IS_BODY = dict(gender=0., age=.5, muscle=.5, weight=.5, height=.5, proportions=.5, race=(0., 0., 1.))
IS = dict(shirt="tee", trousers="slim_jeans", shoes="sneakers", shirt_colour=(.45, .45, .44), trousers_colour=(.05, .07, .12), trousers_tint=(1., 1., 1.), button=(.30, .26, .20), plaid=.080, plaid_line=True, stripes=.0042, mud=.5,
          slack=dict(shirt=.05), socks=.20, socks_colour=(.6, .6, .58), lace=True, bows=(), headdress=True, trim_colour=(.75, .73, .70), shoulders=(.166, .230), wrinkles=.4, spots=.3, shape={}, cup=(.45, .45), dark=.48, shade=.76, tone=(.95, .86, .82))

# The same for a MetaHuman. What shapes or paints MakeHuman's skin has no place there.
SKIN_ONLY = ("shoulders", "wrinkles", "spots", "shape", "cup", "dark", "shade", "tone", "socks", "socks_colour", "bows", "headdress")
IS_WORN = {k: v for k, v in IS.items() if k not in SKIN_ONLY}
IS_META_BODY = dict(IS_BODY, height=168.)    # in centimetres
TALL = (140, 210)
IS_HAIR = dict(style="Hair_M_BobStraight", melanin=.5, redness=.5)
# what the file calls it: (MetaHuman's slot for it, the folder of Epic's grooms that fit there)
GROOMS = dict(hair=("Hair", "Hair"), beard=("Beard", "Beards"), moustache=("Mustache", "Mustaches"), brows=("Eyebrows", "Eyebrows"), lashes=("Eyelashes", "Eyelashes"))

# The same for an open head: face.py makes it, hair.py its hair.
# face: seed picks who they are; own is how much of the source's shape stays, like_body how much they take after `body` (sex, age, descent), uneven how unlike their two sides are, all 0 to 1.
# apart: half the distance between the pupils, in metres.
SKINS = [f"{age}_{race}_{sex}" for age in ("young", "middleage", "old") for race in ("african", "asian", "caucasian") for sex in ("female", "male")]
FEATURES = ("nose_width", "nose_length", "nose_bridge", "mouth_width", "lips", "jaw_width", "chin", "cheekbones", "cheeks", "brow", "eye_size", "ears")    # millimetres: more is wider, longer, further out or fuller
MOST_MM = 8
IS_FACE = dict(seed=3, own=.35, uneven=.3, like_body=.6, apart=.0317, **dict.fromkeys(FEATURES, 1.5))
FACE = dict(seed=None, own=.35, uneven=.3, like_body=.6)
IS_MARKS = dict(turn=(0., 0., 0.), eyes=((432., 377.), (597., 377.)), hairy=RULE, waste=RULE)
MARKS = dict(turn=(0, 0, 0), eyes=None)
IS_EYES = EYES_ARE = dict(colour=(.055, .026, .012), white=.66)
SKIN_TONE = dict(light=1., red=0., pores=1., freckles=0., lines=1., even=.7, life=1., makeup=1.)    # what may be done to the skin that was copied, 0 to 2: 1 as it is. red: -1 to 1. even: how much painted-in light is taken out. life: blood, blotches, veins, moles and gloss, as much as the skin lacks of them. makeup: how much of the lips' and the cheeks' colour in their pictures they get
PICTURES = ("front", "three", "side", "body", "body_side")    # what they are to look like: the face from the front, half turned and from the side; all of them from the front and from the side


class Wrong(SystemExit):
    """A person file that cannot be built, said in one sentence."""


def pick(table, name, what):
    if name not in table:
        raise Wrong(f"{what} = {name!r} is not in the wardrobe. Choose from: {', '.join(table)}")
    return table[name]


def kind(v):
    if callable(v):
        return "a rule"
    if isinstance(v, (tuple, list)):
        return f"{len(v)} values"
    return {bool: "True or False", int: "a whole number", float: "a number", str: "text", dict: "a dict"}.get(type(v), type(v).__name__)


def fits(v, example):
    """Whether v is of the example's kind: True for a length in metres would be a metre."""
    if isinstance(example, tuple) and len(example) and isinstance(v, (tuple, list)):
        return len(v) == len(example) and all(fits(a, b) for a, b in zip(v, example))
    if isinstance(example, float):
        return isinstance(v, (int, float)) and not isinstance(v, bool)
    if isinstance(example, dict):
        return isinstance(v, dict) and all(isinstance(k, str) and fits(x, 1.) for k, x in v.items())    # names and amounts
    return isinstance(v, (tuple, list)) if example == () else kind(v) == kind(example)


def filled(given, examples, assumed, where):
    """What was given, with what is assumed for the rest. examples: one of every value there may be."""
    if not isinstance(given, dict):
        raise Wrong(f"{where} is {kind(given)}, but it has to be a dict")
    for k, v in given.items():
        if k not in examples:
            raise Wrong(f"{where} does not know {k}. It knows: {', '.join(sorted(examples))}")
        if not fits(v, examples[k]):
            what = "has the wrong kind of values inside" if kind(v) == kind(examples[k]) else f"is {kind(v)}, but it has to be {kind(examples[k])}"
            raise Wrong(f"{where}: {k} {what}" + ("" if callable(examples[k]) else f", such as {examples[k]}"))
    out = {**assumed, **given}
    lacking = [k for k in examples if k in assumed and out[k] is None]
    if lacking:
        raise Wrong(f"{where} still needs {', '.join(lacking)}")
    return out


def load(path):
    """The person's name, from the file's, and everything about them."""
    name = os.path.splitext(os.path.basename(path))[0]
    if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
        raise Wrong(f"{name!r}: a person's name is small letters, digits and _, and starts with a letter")
    said = {"np": np, "EYES": EYES}
    with open(path, encoding="utf-8") as f:
        exec(compile(f.read(), path, "exec"), said)
    said = {k: v for k, v in said.items() if k not in ("np", "EYES", "__builtins__") and not k.startswith("_")}
    starts = [k for k in ("preset", "source", "skin") if k in said and not (k == "skin" and "preset" in said)]    # a MetaHuman has a skin too, of another kind
    if len(starts) > 1:
        raise Wrong(f"{path} has both {' and '.join(starts)}: keep preset for a MetaHuman, source for a head from Sketchfab, or skin for one of MakeHuman's")
    if "preset" in said:
        return name, metahuman(path, said)
    if "head" in said:
        raise Wrong(f"{path} was written for the first version of this kit, whose heads had painted eyes and solid hair. Put face = dict(seed=1), hair = dict(style='side') and marks = dict(turn=..., eyes=..., hairy=..., waste=...) with the values from head in the place of head: people/open/mila.py shows how")
    return name, opened(path, said)


def need(path, said, *names):
    lacking = [k for k in names if k not in said]
    if lacking:
        raise Wrong(f"{path} still needs {', '.join(lacking)}" + (" (or skin, for one of MakeHuman's; or preset, for a MetaHuman)" if "source" in lacking else ""))


def model(source):
    if not re.fullmatch(r"[0-9a-f]{32}", str(source)):
        raise Wrong(f"source = {source!r} is not a Sketchfab model id (32 letters and digits, the end of its address)")
    return source


def between(where, given, low=0, high=1, but=()):
    for k, v in given.items():
        if k not in but and isinstance(v, (int, float)) and not isinstance(v, bool) and not low <= v <= high:
            raise Wrong(f"{where}: {k} = {v} has to lie between {low} and {high}")


def clothed(said, examples, man):
    """The rest of the file, about clothes and skin. A garment that is None is left off."""
    off = [k for k in ("shirt", "trousers", "shoes") if k in said and said[k] is None]
    out = filled({k: v for k, v in said.items() if k not in off}, examples, {**BOTH, **(MAN if man else WOMAN)}, "the person file")
    return {**out, **dict.fromkeys(off)}


def opened(path, said):
    """A head of ICT-FaceKit's with a skin copied from somewhere: `face` is who they are."""
    pictures = shown(path, said.pop("pictures", None))
    if "front" in pictures:
        said.setdefault("face", {})
    need(path, said, *(() if "skin" in said else ("source",)), "face", "body")
    body = filled(said.pop("body"), IS_BODY, BODY, "body")
    man = body["gender"] >= .5
    face = said.pop("face")
    if "front" in pictures and isinstance(face, dict) and {"seed", "own", "like_body", "uneven"} & set(face):
        raise Wrong("face: seed, own, like_body and uneven make up a face, but this one comes from pictures. Leave them out; the lengths in millimetres still work")
    face = filled(face, IS_FACE, dict(FACE, apart=.0322 if man else .0312, **(dict(seed=1) if "front" in pictures else {})), "face")
    between("face", {k: face[k] for k in ("own", "uneven", "like_body")})
    between("face", {k: v for k, v in face.items() if k in FEATURES}, -MOST_MM, MOST_MM)
    between("face", dict(apart=face["apart"]), .027, .037)
    if face["seed"] < 0:
        raise Wrong(f"face: seed = {face['seed']} has to be 0 or more")
    eyes = filled(said.pop("eyes", {}), IS_EYES, EYES_ARE, "eyes")
    between("eyes", dict(white=eyes["white"], **{f"colour[{i}]": c for i, c in enumerate(eyes["colour"])}))
    tone = filled(said.pop("complexion", {}), SKIN_TONE, SKIN_TONE, "complexion")
    between("complexion", tone, 0, 2, ("red",))
    between("complexion", dict(red=tone["red"]), -1, 1)
    hair = open_hair(said.pop("hair", {}), man)
    marks = said.pop("marks", None)
    if marks is not None:
        marks = filled(marks, IS_MARKS, MARKS, "marks")
    if "skin" in said:
        if marks is not None:
            raise Wrong("marks are for a source from Sketchfab: MakeHuman's skins need none")
        skin, source = said.pop("skin"), None
        if skin not in SKINS:
            raise Wrong(f"skin = {skin!r} is not one of MakeHuman's. Choose from: {', '.join(SKINS)}")
    else:
        skin, source = None, model(said.pop("source"))
    out = trimmed(dressed(clothed(said, IS, man), body), hair)
    if skin:
        out["skin"] = "system/skins/" + skin
    return {**out, **(dict(source=source) if source else {}), "face": face, "marks": marks, "eyes": eyes, "complexion": tone, "hair": hair, "pictures": pictures}


BOWS = ("back", "front", "hair")


def trimmed(out, hair):
    """Socks, lace, bows and a headdress, which trims.py makes: whether they can be worn together."""
    skirt = str(out["trousers"]).startswith("made/skirts/")
    if "socks" in out and not .08 <= out["socks"] <= .60:
        raise Wrong(f"socks = {out['socks']} has to be how high they reach, in metres, from .08 to .60")
    for b in out.get("bows", ()):
        if b not in BOWS:
            raise Wrong(f"bows: {b!r} is no place for one. Choose from: {', '.join(BOWS)}")
        if b != "hair" and not skirt:
            raise Wrong(f"bows: the {b} one is tied at a skirt's waist, and they wear none")
    ruffled = skirt and out["trousers"].endswith(("ruffled", "tiered"))
    if out.get("lace") and not ruffled and "socks" not in out:
        raise Wrong("lace goes on a ruffled_skirt or tiered_skirt, or on socks: they wear neither")
    if "hair" in out.get("bows", ()) and not (hair.get("hair") if isinstance(hair, dict) else None):
        raise Wrong("bows: one in the hair needs hair")
    return out


def shown(path, given):
    """Their pictures by what they show, each with its whole path. The file names them from its own folder."""
    if given is None:
        return {}
    if not isinstance(given, dict) or not all(isinstance(v, str) for v in given.values()):
        raise Wrong('pictures has to be a dict of files, such as dict(front="pictures/ada_front.png")')
    for k in given:
        if k not in PICTURES:
            raise Wrong(f"pictures does not know {k}. It knows: {', '.join(PICTURES)}")
    if {"three", "side"} & set(given) and "front" not in given:
        raise Wrong("pictures: three and side only help beside a front")
    if "body_side" in given and "body" not in given:
        raise Wrong("pictures: body_side only helps beside body")
    out = {k: os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(path)), v)).replace("\\", "/") for k, v in given.items()}
    for k, v in out.items():
        if not os.path.isfile(v):
            raise Wrong(f"pictures: there is no {v}")
    return out


def open_hair(asked, man):
    """Hair, beard and brows as hair.py wants them: it has the styles. In a kit without that file any dict will do."""
    for k in ("beard", "brows") if isinstance(asked, dict) else ():
        if not isinstance(asked.get(k), (str, dict, type(None))):
            raise Wrong(f"hair: {k} is {kind(asked[k])}, but it has to be a style's name, a dict or None")
    try:
        import hair
    except ModuleNotFoundError as e:
        if e.name != "hair":
            raise
        if not isinstance(asked, dict):
            raise Wrong(f"hair is {kind(asked)}, but it has to be a dict") from None
        return asked
    try:
        return hair.wanted(asked, man)
    except (ValueError, TypeError) as e:
        raise Wrong(f"hair: {e}") from None


def metahuman(path, said):
    """`person` is what the file says, with the gaps filled: that goes to Unreal. The rest is for body.py, which cuts the clothes on a MakeHuman body first."""
    need(path, said, "body")
    preset = said.pop("preset")
    if not isinstance(preset, str) or not re.fullmatch(r"[A-Za-z][A-Za-z-]*", preset):
        raise Wrong(f"preset = {preset!r} is not the name of a MetaHuman preset, such as 'Jelena'")
    body = filled(said.pop("body"), IS_META_BODY, dict(BODY, height=170), "body")
    if not TALL[0] <= body["height"] <= TALL[1]:
        raise Wrong(f"body: height = {body['height']} has to be in centimetres, {TALL[0]} to {TALL[1]}")
    inside, known = {}, looks()
    for k in ("face", "skin", "eyes"):
        inside[k] = said.pop(k, {})
        if not isinstance(inside[k], dict):
            raise Wrong(f"{k} is {kind(inside[k])}, but it has to be a dict")
        if k in known:
            filled(inside[k], known[k], {}, k)
    hair = said.pop("hair", {})
    chosen = grooms(hair)
    accessories = worn_too(said.pop("accessories", []), chosen["Hair"])
    out = clothed(said, IS_WORN, body["gender"] >= .5)
    trimmed(dressed(out, dict(body, height=.5)), {})
    person = dict(preset=preset, **inside, hair=hair, body=body, **{k: v for k, v in out.items() if k in IS_WORN}, accessories=accessories)
    try:
        json.dumps(person)
    except (TypeError, ValueError):
        raise Wrong(f"{path}: face, skin, eyes and hair may only hold numbers, text, True or False, lists and dicts") from None
    return {**dressed(out, dict(body, height=.5)), "preset": preset, "grooms": chosen, "accessories": accessories, "person": person}


def looks():
    """One of every value that face, skin, eyes and hair may give: EXAMPLES in unreal/meta_looks.py, which uses them. Without that file any dict will do for the first three."""
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "unreal", "meta_looks.py")
    if not os.path.exists(path):
        return {}
    spec = importlib.util.spec_from_file_location("meta_looks", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.EXAMPLES


def grooms(hair):
    """Epic's groom for each of MetaHuman's slots: None empties it. Brows and lashes that are not named stay the preset's."""
    own_dye = looks().get("hair", IS_HAIR)
    if not isinstance(hair, dict):
        raise Wrong(f"hair is {kind(hair)}, but it has to be a dict")
    own = {k: hair[k] for k in GROOMS if k in hair}
    top = {k: v for k, v in hair.items() if k not in own}
    if "hair" in own:
        raise Wrong("hair does not know hair: the hair on the head is its style")
    for where, h in (("hair", top), *((f"hair: {k}", dict(style=v) if isinstance(v, str) else v) for k, v in own.items() if v is not None)):
        for k, v in filled(h, own_dye, {}, where).items():
            if k != "style" and not 0 <= v <= 1:
                raise Wrong(f"{where}: {k} = {v} has to lie between 0 and 1")
    out = dict(Hair=top.get("style"), Beard=None, Mustache=None)
    for where, h in (("hair", top), *((f"hair: {k}", v) for k, v in own.items())):
        if isinstance(h, dict) and h and not h.get("style"):    # or the preset's would be taken away and nothing put in its place
            raise Wrong(f"{where} has a colour but no style: name one of Epic's grooms")
    for k, v in own.items():
        out[GROOMS[k][0]] = v if v is None or isinstance(v, str) else v.get("style")
    return out


def wardrobe():
    """Glasses, hats and bags: the table of accessories.py, or none in a kit without that file."""
    try:
        import accessories
    except ModuleNotFoundError as e:
        if e.name != "accessories":
            raise
        return {}
    return accessories.WARDROBE


def worn_too(names, hair):
    if not isinstance(names, (list, tuple)) or not all(isinstance(n, str) for n in names):
        raise Wrong('accessories has to be a list of names, such as ["glasses"]')
    known = wardrobe()
    for n in names:
        if n not in known:
            raise Wrong(f"accessories: {n!r} is not in the wardrobe. " + (f"Choose from: {', '.join(known)}" if known else "This kit has no accessories yet"))
    if len(set(names)) < len(names):
        raise Wrong("accessories names the same thing twice")
    for where, what in (("nose", "pair of glasses"), ("skull", "hat")):
        if sum(known[n].get("where") == where for n in names) > 1:
            raise Wrong(f"accessories: one {what} at a time")
    for n in names:
        if hair and known[n].get("hair") and hair not in known[n]["hair"]:
            raise Wrong(f"accessories: {hair} comes through the {n}. Under it goes {', '.join(known[n]['hair'])}, or no hair")
    return list(names)


def cut_for(path, body):
    """Some garments are cut for women and for men."""
    return path if isinstance(path, str) else path[body["gender"] >= .5]


def dressed(out, body):
    """The names of the clothes looked up in the wardrobe. A garment that is None is left off, here and in cloth, slack and hem."""
    out = dict(out, skin=skin_of(body), body=body)
    cloth, slack, hem, more = {}, {}, {}, {}
    if out["shirt"] is not None:
        out["shirt"], cloth["shirt"], slack["shirt"], hem["shirt"], more = pick(SHIRTS, out["shirt"], "shirt")
        out["shirt"] = cut_for(out["shirt"], body)
    if out["trousers"] is not None:
        out["trousers"], cloth["trousers"], slack["trousers"], hem["trousers"], *too = pick(TROUSERS, out["trousers"], "trousers")
        for k, v in (too[0] if too else {}).items():
            more = {**more, k: {**more.get(k, {}), **v}}
    if out["shoes"] is not None:
        out["shoes"] = pick(SHOES, out["shoes"], "shoes")
    return {**more, **out, "cloth": cloth, "slack": {**slack, **out.get("slack", {})}, "hem": hem}


def skin_of(body):
    """The MakeHuman skin nearest to their age, sex and descent."""
    age = "old" if body["age"] > .75 else "middleage" if body["age"] > .55 else "young"
    race = ("african", "asian", "caucasian")[int(np.argmax(body["race"]))]
    return f"system/skins/{age}_{race}_{'male' if body['gender'] >= .5 else 'female'}"


def packs(spec):
    """The garments and skin of theirs, as (pack, piece): what to download and whom to credit."""
    known = wardrobe() if spec.get("accessories") else {}
    return [(p.split("/")[0], p.split("/")[-1]) for p in (spec["shirt"], spec["trousers"], spec["shoes"], spec["skin"]) if p and not p.startswith("made/")] + [(known[n]["pack"], known[n]["piece"]) for n in spec.get("accessories", ())]
