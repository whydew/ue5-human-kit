#!/usr/bin/env python3
"""Photoreal people for Unreal Engine 5. Run it from the folder you work in; everything it makes goes into ./humans.

  human.py init [--project X.uproject] [--route metahuman|open] [--quality high|light] [--project-settings]
                [--blender PATH] [--unreal PATH] [--assets DIR] [--token-file FILE]
      once per project: finds the programs, sets up Blender's MPFB add-on and Unreal's skeleton, writes humans/settings.json
      --route: metahuman (Epic's MetaHumans in this kit's clothes) or open (nothing of Epic's in them, no account)
      --quality: how fine a MetaHuman is made: high, or light for crowds
      --project-settings: gives your project the plugins and settings a MetaHuman needs, and keeps a copy of both files as they were
  human.py new WHO [--preset NAME]
      a MetaHuman: writes humans/WHO.py, to start from one of Epic's presets. Without a preset it lists them
  human.py new WHO --skin NAME | MODEL [--zip FILE]
      an open person, with the skin of one of MakeHuman's own or of a head on Sketchfab: MODEL is its address or id. Fetches it, writes humans/WHO.py and, where the eyes are only
      painted on, draws the pictures to mark them in. Run it again after an edit to see the marks anew.
  human.py check WHO
      builds what has changed in a project of its own, measures it, writes the credits
  human.py import WHO [--anyway] [--replace]
      brings them into your Unreal project, photographs and films them there

Needs only Python 3.9 or newer; the rest runs inside Blender and Unreal.
"""
import argparse
import ast
import contextlib
import glob
import hashlib
import http.client
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile

sys.dont_write_bytecode = True    # an installed skill stays as it was installed
HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE, UNREAL = os.path.join(HERE, "engine"), os.path.join(HERE, "unreal")
HUMANS = os.path.abspath("humans")
SETTINGS = os.path.join(HUMANS, "settings.json")
PACKS = [f"https://{h}.makehumancommunity.org/asset_packs/{{0}}/{{0}}_{{1}}.zip" for h in ("files", "files1", "files2")]
KINDS = {"makehuman_system_assets": "cc0", "shirts01": "cc0", "shirts02": "ccby", "shirts03": "ccby", "pants01": "cc0", "pants02": "ccby", "shoes01": "cc0", "shoes02": "ccby", "shoes03": "ccby",
         "glasses01": "cc0", "glasses02": "ccby", "hats01": "cc0", "hats03": "cc-by", "equipment03": "cc-by"}
FREE = {"CC Attribution": "CC BY 4.0", "CC0 Public Domain": "CC0"}
SKELETON = "Characters/Mannequins/Meshes/SK_Mannequin.uasset"
WALK = "Characters/Mannequins/Anims/Unarmed/Walk/MF_Unarmed_Walk_Fwd.uasset"    # older engines have none
FACEKIT = "https://codeload.github.com/USC-ICT/ICT-FaceKit/zip/da5f95a607f5e6b37755b38d3385d7f2853732e5"    # one state of it: its points are counted on
HEAD = "head_2.npz"    # as ict.py calls what it packs
AGENT = {"User-Agent": "ue5-human-kit"}
FINDER = "mediapipe==1.5.0"    # reads faces off pictures, in a Python of its own; it brings numpy and opencv
FACE_MODEL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
ALIKE = 1.6    # hundredths of the face's height that their points may lie from the picture's: two pictures of one person lie about that far apart
WORKSHOP = os.path.join(HUMANS, "workshop")
CREATOR = "Engine/Plugins/MetaHuman/MetaHumanCharacter"
GROOMS = dict(Hair="Hair", Beard="Beards", Mustache="Mustaches", Eyebrows="Eyebrows", Eyelashes="Eyelashes")
MOST = dict(high=150000, light=40000)    # triangles of a dressed MetaHuman at its finest level, without the hair
# What a project needs for a finished MetaHuman to look right: the plugins it leans on, and what Epic's own check of a MetaHuman asks for.
PLUGINS = ("HairStrands", "RigLogic", "MetaHumanSDK", "LiveLink", "ControlRig", "Niagara")
RENDERER = "/Script/Engine.RendererSettings"
RENDERING = {"r.GPUSkin.Support16BitBoneIndex": "True", "r.GPUSkin.UnlimitedBoneInfluences": "True", "r.SkinCache.BlendUsingVertexColorForRecomputeTangents": "2", "r.SkinCache.CompileShaders": "True", "SkeletalMesh.UseExperimentalChunking": "1"}
# The same for a person of the open route: their hair is a groom, which follows the skin only where Unreal keeps it in its skin cache.
OPEN_PLUGINS, OPEN_RENDERING = ("HairStrands",), {"r.SkinCache.CompileShaders": "True"}
OPEN_IMPORT = ("HairStrands", "AlembicHairImporter")    # switched on while unreal/open_build.py runs; the finished person does without the second


def stop(why):
    raise SystemExit("STOP: " + why)


def slashes(p):
    return os.path.abspath(os.path.expanduser(p)).replace("\\", "/")


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save(path, what):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(what, f, indent=1, ensure_ascii=False)


def settings():
    if not os.path.exists(SETTINGS):
        stop(f"no {SETTINGS}. Run `human.py init` here first, or go to the folder that has it")
    return load(SETTINGS)


def route(have):
    """metahuman, unless they chose otherwise, or began before there was a choice and have only people of the old kind."""
    if "route" in have:
        return have["route"]
    return "open" if kinds() == {"open"} else "metahuman"


def kinds():
    """The routes of the people there are."""
    out = set()
    for f in glob.glob(os.path.join(HUMANS, "*.py")):
        with open(f, encoding="utf-8") as g:
            said = set(re.findall(r"^(source|preset|skin(?=\s*=\s*[\"']))\s*=", g.read(), re.M))
        out |= {"metahuman"} if "preset" in said else {"open"} if said else set()
    return out


class Chance(SystemExit):
    """A failure that the same command, run again, may not meet."""


def crash(words, code=0):
    """Why a program fell over, in one sentence, where its log tells; or None."""
    if re.search(r"Ran out of memory allocating|paging file is too small|^MemoryError|Calloc returns null|Malloc returns null", words, re.M):
        return "the computer ran out of memory. Close other programs, above all other Unreals, and run the same command again: what is finished is kept"
    m = re.search(r"appError called: (.+)", words)
    if m:
        return "Unreal crashed: " + re.sub(r"\s*\[File:.*", "", m[1]).strip()
    if "bulkdata" in words and "with an invalid payload" in words:
        return "Unreal lost the data of a texture while it saved it, which can be chance. Run the same command again: what is finished is kept"
    if code in (0xC0000005, 0xC0000409, 0xC0000374, -11, -6, 3) and "Traceback (most recent call last)" not in words:    # the system ended it: nothing in its log says why
        return "the program crashed without saying why, which can be chance. Run the same command again: what is finished is kept"


def run(command, log, env=None, says=None):
    """Runs a program with its words in a log. Fails if it did, or if a script in it did: Blender and Unreal both leave with 0 after a Python error."""
    os.makedirs(os.path.dirname(log), exist_ok=True)
    began = time.time()
    around = {k: v for k, v in os.environ.items() if k != "SKETCHFAB_TOKEN"}    # no business of theirs
    with open(log, "w", encoding="utf-8", errors="replace") as f:
        code = subprocess.run(command, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env={**around, "PYTHONUTF8": "1", **(env or {})}).returncode
    with open(log, encoding="utf-8", errors="replace") as f:
        words = f.read()
    if code or "Traceback (most recent call last)" in words or re.search(r"^STOP: ", words, re.M) or says and says not in words:
        if crash(words, code):
            raise (Chance if "can be chance" in crash(words, code) else SystemExit)(f"STOP: {crash(words, code)}. Everything it said: {log}")
        at = max(words.rfind("Traceback (most recent call last)"), words.rfind("STOP: "))
        print(words[at:][:1500] if at >= 0 else words[-1500:])
        stop(f"that failed (code {code}). Everything it said: {log}")
    print(f"  {time.time() - began:.0f} s")
    return words


def blender(have, script, log, *args, env=None):
    resources = os.path.join(have["assets"], "blender")
    return run([have["blender"], "-b", "--python-exit-code", "1", "-P", os.path.join(ENGINE, script), "--", *args], log, {"BLENDER_USER_RESOURCES": resources, **(env or {})})


def download(to, *urls):
    """Whole or not at all, from the first address that has it."""
    os.makedirs(os.path.dirname(to), exist_ok=True)
    part = f"{to}.{os.getpid()}.part"    # two runs at once keep out of each other's way
    for url in urls:
        print("  fetching", url.split("?")[0])
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=60) as r, open(part, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
                if r.headers.get("Content-Length") and f.tell() != int(r.headers["Content-Length"]):
                    raise OSError("it broke off")
            return os.replace(part, to)
        except (urllib.error.URLError, http.client.HTTPException, OSError) as e:
            print("  no:", e or "it broke off")
    if os.path.exists(part):
        os.remove(part)
    stop("could not fetch " + os.path.basename(to))


def unpack(archive, to):
    """Unzips into a folder of its own, and only there."""
    to = os.path.realpath(to)
    part = f"{to}.{os.getpid()}.part"
    shutil.rmtree(part, ignore_errors=True)
    try:
        with zipfile.ZipFile(archive) as z:
            for n in z.namelist():
                if not os.path.realpath(os.path.join(part, n)).startswith(os.path.realpath(part) + os.sep):
                    stop(f"{archive}: {n} would land outside its folder")
            z.extractall(part)
    except zipfile.BadZipFile:
        stop(f"{archive} is not a zip file")
    if os.path.exists(to):    # another run was quicker
        shutil.rmtree(part)
    else:
        os.replace(part, to)


# --- init ------------------------------------------------------------------------------------------------------------------------------

def find_blender(said):
    if said:
        return said
    places = [shutil.which("blender"), *sorted(glob.glob("C:/Program Files/Blender Foundation/Blender */blender.exe"), reverse=True), "/Applications/Blender.app/Contents/MacOS/Blender"]
    return next((p for p in places if p and os.path.exists(p)), None)


def find_unreal(said):
    if said:
        return said
    places = []
    if os.name == "nt":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\EpicGames\Unreal Engine") as k:
                for i in range(winreg.QueryInfoKey(k)[0]):
                    with winreg.OpenKey(k, winreg.EnumKey(k, i)) as v:
                        places.append(winreg.QueryValueEx(v, "InstalledDirectory")[0])
        except OSError:
            pass
    for root in ("C:/Program Files/Epic Games", "~/Epic Games", "D:/Epic Games", "/Users/Shared/Epic Games", "~/UnrealEngine"):
        places += glob.glob(os.path.expanduser(root) + "/UE_5*") + [os.path.expanduser(root)]
    places = [p for p in places if editor(p)]
    number = lambda p: [int(x) for x in re.findall(r"\d+", os.path.basename(p.rstrip("/\\")))]
    return max(places, key=number, default=None)


def editor(unreal):
    for p in ("Win64/UnrealEditor-Cmd.exe", "Mac/UnrealEditor-Cmd", "Mac/UnrealEditor", "Linux/UnrealEditor-Cmd", "Linux/UnrealEditor"):
        p = os.path.join(unreal, "Engine/Binaries", p)
        if os.path.exists(p):
            return p


def mannequin(have, content):
    """Puts Unreal's own mannequin into a project that lacks it. Never over a file that is there."""
    engines = os.path.join(have["unreal"], "Templates/TemplateResources/High/Characters/Content/Mannequins")
    whole = lambda mannequins: all(os.path.exists(os.path.join(mannequins, os.path.relpath(f, "Characters/Mannequins"))) for f in (SKELETON, WALK))
    if os.path.exists(os.path.join(content, SKELETON)) and (os.path.exists(os.path.join(content, WALK)) or not whole(engines)):
        return
    places = [os.path.join(os.path.dirname(have.get("project", "")), "Content/Characters/Mannequins"), engines]
    theirs = next((p for p in places if whole(p)), None) or next((p for p in places if os.path.exists(os.path.join(p, "Meshes/SK_Mannequin.uasset"))), None)
    if not theirs:
        stop("neither your project nor this Unreal has the mannequin. Open your project, choose Add > Add Feature or Content Pack > Third Person, and run this again")
    print("adding Unreal's mannequin to", content)
    for folder, _, files in os.walk(theirs):
        to = os.path.join(content, "Characters/Mannequins", os.path.relpath(folder, theirs))
        os.makedirs(to, exist_ok=True)
        for f in files:
            if not os.path.exists(os.path.join(to, f)):
                shutil.copy2(os.path.join(folder, f), to)


def twice(make, log):
    """A stage once more, if it fell over by chance: Unreal's MetaHuman tools do so now and then, and Blender too. Its first log is kept beside the second."""
    try:
        make()
    except Chance as e:
        kept = log.replace(".log", "_crashed.log")
        if os.path.exists(log):
            os.replace(log, kept)
        print(f"  {str(e)[6:].split(', which')[0]}: trying once more. What it said is in {kept}")
        make()


def unreal(have, project, script, log, says, env, draws=False, plugins=()):
    """One script in one Unreal without a window. draws: in the whole editor, which has a world that moves on from frame to frame. plugins: more to switch on, for this run only."""
    if not have.get("unreal"):
        stop("settings.json names no Unreal. Run init again with --unreal")
    command = [editor(have["unreal"]), os.path.abspath(project), "-EnablePlugins=" + ",".join(("PythonScriptPlugin", "EditorScriptingUtilities", *plugins)),
               *(["-ExecutePythonScript=" + slashes(os.path.join(UNREAL, script)), "-RenderOffscreen", "-nosound"] if draws else ["-AllowCommandletRendering", "-run=pythonscript", "-script=" + slashes(os.path.join(UNREAL, script))]), "-unattended", "-nosplash", "-stdout", "-FullStdOutLogOutput"]
    return run(command, log, env, says)


def init(o):
    had = load(SETTINGS) if os.path.exists(SETTINGS) else {}
    have = dict(had, assets=slashes(o.assets or had.get("assets") or "~/ue5-human-assets"))
    b, u = find_blender(o.blender or had.get("blender")), find_unreal(o.unreal or had.get("unreal"))
    if not b or not os.path.exists(b):
        stop("no Blender found. Install 5.3 or newer from blender.org, or say where it is with --blender")
    if not u or not editor(u):
        stop("no Unreal Engine 5 found. Say where it is with --unreal (the folder that holds Engine)")
    have.update(blender=slashes(b), unreal=slashes(u))
    if o.token_file:
        if not os.path.isfile(slashes(o.token_file)):
            stop(f"no file {o.token_file}")
        have["token_file"] = slashes(o.token_file)
    project = o.project or had.get("project") or next(iter(glob.glob("*.uproject")), None)
    if project:
        if not project.endswith(".uproject") or not os.path.exists(project):
            stop(f"{project} is not a .uproject file")
        have["project"] = slashes(project)
    have.update(route=o.route or route(had), quality=o.quality or had.get("quality", "high"))
    save(SETTINGS, have)    # so that a second try after a failure needs no arguments
    ignored = os.path.join(HUMANS, ".gitignore")    # the person files are worth keeping, the rest is made from them or is about this computer
    said = open(ignored, encoding="utf-8").read() if os.path.exists(ignored) else ""
    lacking = [l for l in ("settings.json", "imported.json", "*/") if l not in said.splitlines()]
    if lacking:
        with open(ignored, "a", encoding="utf-8", newline="\n") as f:
            f.write("\n" * (bool(said) and not said.endswith("\n")) + "\n".join(lacking) + "\n")
    if have["route"] == "metahuman":
        presets(have)
    resources = os.path.join(have["assets"], "blender")
    if not glob.glob(os.path.join(resources, "extensions", "*", "mpfb")):
        print("adding MPFB (MakeHuman) to a Blender profile of this kit's own; yours stays as it is")
        run([have["blender"], "--online-mode", "-b", "--command", "extension", "install", "--sync", "--enable", "mpfb"], os.path.join(HUMANS, "logs/mpfb.log"), {"BLENDER_USER_RESOURCES": resources})
        if not glob.glob(os.path.join(resources, "extensions", "*", "mpfb")):
            stop("Blender did not install MPFB: see humans/logs/mpfb.log")
    skeleton = os.path.join(have["assets"], "skeleton.fbx")
    if not os.path.exists(skeleton):
        print("exporting the mannequin's skeleton from Unreal (the first start is slow)")
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) if sys.version_info >= (3, 10) else tempfile.TemporaryDirectory() as scratch:
            mannequin(have, os.path.join(scratch, "Content"))
            save(os.path.join(scratch, "Scratch.uproject"), {"FileVersion": 3, "Plugins": [{"Name": "PythonScriptPlugin", "Enabled": True}]})
            unreal(have, os.path.join(scratch, "Scratch.uproject"), "export_skeleton.py", os.path.join(HUMANS, "logs/skeleton.log"), "HUMAN skeleton exported", {"HUMAN_TO": skeleton})
        if not os.path.exists(skeleton):
            stop("Unreal wrote no skeleton: see humans/logs/skeleton.log")
    if "project" in have:
        plugins, lines = [], {}
        for kind in sorted({have["route"], *kinds()}):    # whoever is here already needs theirs too
            more = lacks(have, kind)
            plugins, lines = [*plugins, *(p for p in more[0] if p not in plugins)], {**lines, **more[1]}
        if (plugins or lines) and o.project_settings:
            mend(have["project"], plugins, lines)
        elif plugins or lines:
            print("Your project lacks something that these people need to look right. init --project-settings adds it, and keeps a copy of both files; it was not changed now:", *told(have, plugins, lines), sep="\n  ")
    print("READY", json.dumps(have, indent=1))
    if "project" not in have:
        print("No .uproject yet: everything but `import` works. Add it with init --project")


# --- MetaHuman: what this computer and the project have --------------------------------------------------------------------------------

def version(have):
    v = load(os.path.join(have["unreal"], "Engine/Build/Build.version"))
    return f"{v['MajorVersion']}.{v['MinorVersion']}"


def presets(have):
    """Epic's people to start a face from. Stops where MetaHuman Creator is not installed, and says where to click."""
    if not have.get("unreal"):
        stop("settings.json names no Unreal. Run init again with --unreal")
    if not os.path.exists(os.path.join(have["unreal"], CREATOR, "MetaHumanCharacter.uplugin")):
        stop(f"Unreal {version(have)} at {have['unreal']} has no MetaHuman Creator: install 5.6 or newer, name it with --unreal, or use --route open")
    names = sorted(os.path.basename(f)[:-7] for f in glob.glob(os.path.join(have["unreal"], CREATOR, "Content/Optional/Presets/*.uasset")))
    if not names:
        stop(f"MetaHuman's Core Data is not installed. In the Epic Games Launcher: Unreal Engine > Library > the arrow beside {version(have)} > Options > tick MetaHuman Creator Core Data > Apply. Then run this again")
    return names


def loose(path):
    """A file of Unreal's, which forgives a comma before a closing bracket."""
    return json.loads(re.sub(r",(\s*[}\]])", r"\1", written(path)[0].lstrip("\ufeff")))


def written(path):
    """A text file of Unreal's and its encoding: UTF-16 where it says so, UTF-8, or an old one of Windows', which latin-1 gives back byte for byte."""
    with open(path, "rb") as f:
        raw = f.read()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16"), "utf-16"
    try:
        return raw.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        return raw.decode("latin-1"), "latin-1"


def switched_on(have):
    """The plugins of their project, with those that others bring along."""
    known = {}
    for root in (os.path.join(have["unreal"], "Engine/Plugins"), os.path.join(os.path.dirname(have["project"]), "Plugins")):
        for folder, inside, files in os.walk(root):
            own = [f for f in files if f.endswith(".uplugin")]
            for f in own:
                known[f[:-8]] = os.path.join(folder, f)
            if own:    # nothing further down is a plugin
                inside.clear()

    known = {n: loose(p) for n, p in known.items()}
    said = {p["Name"]: p.get("Enabled", False) for p in loose(have["project"]).get("Plugins", [])}
    left, on = [n for n in {*known, *said} if said.get(n, known.get(n, {}).get("EnabledByDefault"))], set()
    while left:
        n = left.pop()
        if n not in on and said.get(n, True):
            on.add(n)
            left += [p["Name"] for p in known.get(n, {}).get("Plugins", []) if p.get("Enabled")]
    return on


def with_lines(text, wanted, section=RENDERER):
    """An .ini file's text with these values in that section, and otherwise as it was; and which of them it lacked."""
    end = "\r\n" if "\r\n" in text else "\n"
    lines, inside, last, have = text.splitlines(), False, None, {}
    for i, l in enumerate(lines):
        if l.strip().startswith("["):
            inside = l.strip().lower() == f"[{section}]".lower()
        if inside and l.strip():
            last = i
            k, is_value, v = l.partition("=")
            k = next((w for w in wanted if w.lower() == k.strip().lower()), None)
            if is_value and k:
                have[k] = v.strip()
                lines[i] = f"{k}={wanted[k]}"
    same = lambda a, b: a.lower() in (b.lower(), {"true": "1", "1": "true"}.get(b.lower()))
    lacking = {k: v for k, v in wanted.items() if k not in have or not same(have[k], v)}
    if not lacking:
        return text, lacking
    new = [f"{k}={v}" for k, v in wanted.items() if k not in have]
    if last is None:
        lines += [*([""] if lines and lines[-1].strip() else []), f"[{section}]", *new]
    else:
        lines[last + 1:last + 1] = new
    return end.join(lines) + end, lacking


def ini(project):
    path = os.path.join(os.path.dirname(project), "Config/DefaultEngine.ini")
    return (path, *(written(path) if os.path.exists(path) else ("", "utf-8")))


def lacks(have, kind=None):
    """The plugins and the renderer's settings their project would need."""
    on, (plugins, lines) = switched_on(have), needs(kind or route(have))
    return [p for p in plugins if p not in on], with_lines(ini(have["project"])[1], lines)[1]


def needs(kind):
    return (OPEN_PLUGINS, OPEN_RENDERING) if kind == "open" else (PLUGINS, RENDERING)


def told(have, plugins, lines):
    return [f"{have['project']}: the plugin {p}" for p in plugins] + [f"{slashes(ini(have['project'])[0])}, under [{RENDERER}]: {k}={v}" for k, v in lines.items()]


def mend(project, plugins, lines):
    """Changes their project, with a copy of each file beside it."""
    def copy(path):
        n = 1
        while os.path.exists(f"{path}.before-human-{n}"):
            n += 1
        shutil.copy2(path, f"{path}.before-human-{n}")
        print(f"changed {slashes(path)}; as it was: {os.path.basename(path)}.before-human-{n}")
    if plugins:
        what = loose(project)
        copy(project)
        what["Plugins"] = [p for p in what.get("Plugins", []) if p["Name"] not in plugins] + [dict(Name=p, Enabled=True) for p in plugins]
        with open(project, "w", encoding="utf-8", newline="\n") as f:
            json.dump(what, f, indent="\t", ensure_ascii=False)
    if lines:
        path, text, encoding = ini(project)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if os.path.exists(path):
            copy(path)
        with open(path, "w", encoding=encoding, newline="") as f:
            f.write(with_lines(text, lines)[0])


# --- new -------------------------------------------------------------------------------------------------------------------------------

def model_id(said):
    m = re.search(r"([0-9a-f]{32})(?:[/?#].*)?$", said)
    if not m:
        stop(f"{said!r} is not a Sketchfab address or id: it ends in 32 letters and digits")
    return m[1]


def ask(path, token=None):
    head = dict(AGENT, **({"Authorization": "Token " + token} if token else {}))
    try:
        with urllib.request.urlopen(urllib.request.Request("https://api.sketchfab.com/v3/" + path, headers=head), timeout=60) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        stop(f"Sketchfab answers {e.code} to {path}" + (": the token is wrong or has run out" if e.code in (401, 403) else ""))
    except urllib.error.URLError as e:
        stop(f"Sketchfab cannot be reached: {e.reason}")


def fetch(have, uid, archive=None):
    """A source model with a note of who made it. Only licences that allow a changed copy in a game."""
    to = os.path.join(have["assets"], "sources", uid)
    if os.path.exists(os.path.join(to, "source.json")):
        return
    about = ask("models/" + uid)
    licence = (about.get("license") or {}).get("label", "none")
    if licence not in FREE:
        stop(f"{about['name']}: its licence is {licence}. Only CC BY and CC0 may be changed and shipped; pick another model")
    if not archive:
        token = os.environ.get("SKETCHFAB_TOKEN")
        if not token and os.path.isfile(have.get("token_file", "")):
            with open(have["token_file"], encoding="utf-8") as f:
                token = f.read().strip()
        if not token:
            stop(f"no Sketchfab token. Either open {about['viewerUrl']}, Download 3D Model > glTF, and run this again with --zip <that file>;\n"
                 "or put your API token (Sketchfab > Settings > Password & API) in a file outside any repo and run init --token-file <file>")
        archive = os.path.join(have["assets"], "sources", uid + ".zip")
        download(archive, ask(f"models/{uid}/download", token)["gltf"]["url"])
    unpack(archive, to)
    if not os.path.exists(os.path.join(to, "scene.gltf")):
        shutil.rmtree(to)
        stop(f"{archive} holds no scene.gltf: choose the glTF format, not USDZ, GLB or the original")
    if not glob.glob(os.path.join(to, "textures", "*baseColor*")):
        shutil.rmtree(to)
        stop(f"{about['name']} has no colour picture: pick a textured model")
    save(os.path.join(to, "source.json"), dict(name=about["name"], author=about["user"]["displayName"], licence=licence, url=about["viewerUrl"]))


OPEN = '''"""{who}: say here who they are: age, build, clothes, and three things that set them apart from the people you have.

An open person: nothing in them is Epic's. Colours are linear light, 0 to 1.
"""

{skin}

# Who they are. seed picks a face: try a few. own is how much of the source's shape stays, like_body how much they take after `body`, uneven how unlike their two sides are, all 0 to 1.
# The rest is in millimetres, more is wider, longer, further out or fuller, 1 to 3 shows:
# nose_width nose_length nose_bridge mouth_width lips jaw_width chin cheekbones cheeks brow eye_size ears
face = dict(seed=1, own=.35, uneven=.3)
eyes = dict(colour=(.055, .026, .012))       # brown; blue is (.050, .085, .110), green (.060, .070, .030)
# complexion = dict(light=1, red=0, life=1, pores=1, freckles=0, lines=1)    # the skin. life: blood, blotches, veins, moles and gloss, added only as far as the picture lacks them: 0 none, 2 twice. lines come with the body's age

# Grown strand by strand. The styles, beards and brows are at the top of the skill's scripts/engine/hair.py
# melanin 0 is white-blond, 1 black; redness 0 to 1; white is the share of grey hairs. beard="short", brows="straight". hair = {{}} is a bald head.
hair = dict(style="side", melanin=.6, redness=.4)

# MakeHuman's own sliders, 0 to 1. gender 0 woman, 1 man. age .5 is 25 years, .75 about 57. race: African, Asian, Caucasian shares.
body = dict(gender=0, age=.5, muscle=.5, weight=.5, height=.5, proportions=.5, race=(0, 0, 1))

# None leaves a garment off. The names are at the top of the skill's scripts/engine/person.py
shirt, shirt_colour = "tee", (.45, .45, .44)
trousers, trousers_colour = "straight_jeans", (.05, .07, .12)
shoes = "sneakers"
'''


META = '''"""{who}: say here who they are: age, build, clothes, and three things that set them apart from the people you have.

A MetaHuman in this kit's clothes. Colours are linear light, 0 to 1. Of face, skin and eyes, leave out what the preset may decide.
"""

# One of Epic's presets, to start the face from. Reshape it below, or everybody who starts from it looks the same.
preset = "{preset}"

# What these may say is at the top of the skill's scripts/unreal/meta_looks.py
face = dict()        # how the face is reshaped, in millimetres
skin = dict()        # tone, wrinkles, freckles
eyes = dict()        # their colour

# Epic's grooms by name, without the WI_ of the file, from the Unreal folder: {grooms}
# melanin 0 is white-blond, 1 black; redness 0 to 1. The same for beard=, moustache=, brows= and lashes=, each a name or a dict of its own.
# hair = {{}}, or none, is a bald head. Brows and lashes that are left out stay the preset's.
hair = dict(style="Hair_M_BobStraight", melanin=.5, redness=.3)

# gender 0 woman, 1 man. age .5 is 25 years, .75 about 57. muscle and weight 0 to 1. height in centimetres.
body = dict(gender=0, age=.5, muscle=.5, weight=.5, height=168)

# None leaves a layer off, as in shoes = None. The names are at the top of the skill's scripts/engine/person.py
shirt, shirt_colour = "tee", (.45, .45, .44)
trousers, trousers_colour = "straight_jeans", (.05, .07, .12)
shoes = "sneakers"
accessories = []     # such as ["glasses"]
'''


def person_file(who):
    if not re.fullmatch(r"[a-z][a-z0-9_]*", who):
        stop(f"{who!r}: use small letters, digits and _, starting with a letter")
    if who in ("settings", "logs", "workshop", "shared"):
        stop(f"{who!r} is taken by the kit")
    return os.path.join(HUMANS, who + ".py")


def read_person(who):
    """What their file says, as far as the outside needs it: read by Blender's Python, which has numpy."""
    path = person_file(who)
    if not os.path.exists(path):
        stop(f"no {path}. Start one with `human.py new {who}`")
    return path


def is_meta(path):
    """Which kind of person a file makes: the file says so itself, whatever the settings say of new ones."""
    with open(path, encoding="utf-8") as f:
        return bool(re.search(r"^preset\s*=", f.read(), re.M))


def read_said(have, who, path):
    """What the file says, checked by person.py, which wants the numpy of Blender's Python."""
    out = os.path.join(HUMANS, who, who + "_said.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    run([have["blender"], "-b", "--factory-startup", "--python-exit-code", "1", "-P", os.path.join(ENGINE, "said.py"), "--", path, out], os.path.join(HUMANS, "logs", who + "_said.log"))
    return load(out)


def new_meta(o, have, path):
    names = presets(have)
    if os.path.exists(path):
        if o.preset:
            stop(f"{path} is there already. Change its `preset` line, or pick another name")
        need_epics(have, read_said(have, o.who, path))
        return print(f"{path} is understood. Build it with `human.py check {o.who}`")
    if not o.preset:
        print("Epic's presets:", ", ".join(names))
        stop(f"{o.who} is new: choose the preset their face starts from, as in `human.py new {o.who} --preset {names[0]}`")
    preset = next((n for n in names if n.lower() == o.preset.lower()), None)
    if not preset:
        stop(f"there is no preset {o.preset!r}. Choose from: {', '.join(names)}")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(META.format(who=o.who, preset=preset, grooms=CREATOR + "/Content/Optional/Grooms/Bindings"))    # no path of this computer: the file may be shared
    print("wrote", path)


def need_epics(have, spec):
    """The preset and the grooms a file names have to be among Epic's."""
    names = presets(have)
    if spec["preset"] not in names:
        stop(f"preset = {spec['preset']!r} is not one of Epic's. Choose from: {', '.join(names)}")
    for slot, style in spec["grooms"].items():
        there = sorted(os.path.basename(f)[3:-7] for f in glob.glob(os.path.join(have["unreal"], CREATOR, "Content/Optional/Grooms/Bindings", GROOMS[slot], "WI_*.uasset")))
        if style and style not in there:
            stop(f"hair: Epic has no {style!r} for {GROOMS[slot].lower()}. Choose from: {', '.join(there)}")


def new(o):
    have, path = settings(), person_file(o.who)
    if o.preset and o.model:
        stop("a person starts from a MetaHuman preset or from a Sketchfab model, not from both")
    if is_meta(path) if os.path.exists(path) else not o.model and not o.skin and (o.preset or route(have) == "metahuman"):
        if o.model or o.skin:
            stop(f"{path} is a MetaHuman, whose skin is Epic's: it takes no model and no --skin")
        return new_meta(o, have, path)
    if o.preset:
        stop(f"{path} is an open person, which takes no preset. Pick another name")
    skins = [f"{age}_{race}_{sex}" for age in ("young", "middleage", "old") for race in ("african", "asian", "caucasian") for sex in ("female", "male")]
    if o.skin and o.model:
        stop("the skin comes from one of MakeHuman's or from a Sketchfab model, not from both")
    if not os.path.exists(path):
        if o.skin and o.skin not in skins:
            stop(f"there is no skin {o.skin!r}. Choose from: {', '.join(skins)}")
        if not o.skin and not o.model:
            print("MakeHuman's skins:", ", ".join(skins))
            stop(f"{o.who} is new: choose the skin of their face, as in `human.py new {o.who} --skin {skins[0]}`, or name a head on Sketchfab to take it from")
        if o.skin:
            skin = f'skin = "{o.skin}"    # one of MakeHuman\'s own skins, CC0'
        else:
            uid = model_id(o.model)
            fetch(have, uid, o.zip)
            about = load(os.path.join(have["assets"], "sources", uid, "source.json"))
            skin = f'# The skin: "{about["name"]}" by {about["author"]}, {FREE[about["licence"]]}.\nsource = "{uid}"'.replace('"""', "'")
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(OPEN.format(who=o.who, skin=skin))
        print("wrote", path)
    with open(path, encoding="utf-8") as f:
        said = re.search(r'^source\s*=\s*["\']([0-9a-f]{32})', f.read(), re.M)
    if not said:
        return print(f"{read_said(have, o.who, path) and path} is understood. Build it with `human.py check {o.who}`")
    if o.model and model_id(o.model) != said[1]:
        stop(f"{path} is already made from another model. Change its `source` line, or pick another name")
    fetch(have, said[1], o.zip)
    out = os.path.join(HUMANS, o.who)
    os.makedirs(out, exist_ok=True)
    words = blender(have, "marks.py", os.path.join(HUMANS, "logs", o.who + "_marks.log"), have["assets"], out, path)
    print(*re.findall(r"^MARKS .*", words, re.M), sep="\n")
    print(*sorted(glob.glob(os.path.join(out, "marks_*.jpg"))), sep="\n")


# --- check -----------------------------------------------------------------------------------------------------------------------------

def stamp(*parts):
    h = hashlib.sha256()
    for p in parts:
        h.update(p if isinstance(p, bytes) else open(p, "rb").read())
        h.update(b"\0")
    return h.hexdigest()


def need_packs(have, wants):
    for pack in sorted({p for p, _ in wants}):
        name = "makehuman_system_assets" if pack == "system" else pack
        to = os.path.join(have["assets"], "packs", pack)
        if not os.path.exists(to):
            archive = f"{to}.{os.getpid()}.zip"
            download(archive, *(p.format(name, KINDS[name]) for p in PACKS))
            unpack(archive, to)
            os.remove(archive)


def need_face(have):
    """ICT-FaceKit, packed small by ict.py. Of the download only its licence and the names of its makers are kept beside it."""
    home = os.path.join(have["assets"], "ict")
    if all(os.path.exists(os.path.join(home, f)) for f in (HEAD, "LICENSE", "CREDITS.md")):
        return
    print("fetching the head that faces are made from: ICT-FaceKit")
    raw = os.path.join(have["assets"], f"ict-{os.getpid()}")
    try:
        download(raw + ".zip", FACEKIT)
        unpack(raw + ".zip", raw)
        kit = next(iter(glob.glob(os.path.join(raw, "*", "FaceXModel"))), None)
        if not kit:
            stop("the download holds no FaceXModel")
        os.makedirs(home, exist_ok=True)
        part = os.path.join(home, f"{os.getpid()}.npz")
        blender(have, "ict.py", os.path.join(HUMANS, "logs", "ict.log"), os.path.dirname(kit), part)
        for f in ("LICENSE", "CREDITS.md"):
            shutil.copy2(os.path.join(os.path.dirname(kit), f), home)
        os.replace(part, os.path.join(home, HEAD))
    finally:
        shutil.rmtree(raw, ignore_errors=True)
        if os.path.exists(raw + ".zip"):
            os.remove(raw + ".zip")


def need_finder(have):
    """What reads the pictures somebody is to look like, fetched on first use: (its Python, its model)."""
    home = os.path.join(have["assets"], "pictures")
    python = os.path.join(home, "env", *(("Scripts", "python.exe") if os.name == "nt" else ("bin", "python")))
    model, ready = os.path.join(home, "face_landmarker.task"), os.path.join(home, "env", "ready.txt")
    if not os.path.exists(ready) or open(ready, encoding="utf-8").read() != FINDER:
        print("fetching what finds faces in pictures: MediaPipe (about 300 MB, once per computer)")
        shutil.rmtree(os.path.join(home, "env"), ignore_errors=True)
        log = os.path.join(HUMANS, "logs", "finder.log")
        run([sys.executable, "-m", "venv", os.path.join(home, "env")], log)
        try:
            run([python, "-m", "pip", "install", "--disable-pip-version-check", FINDER], log)
        except SystemExit:
            stop(f"MediaPipe does not go into this Python ({sys.version.split()[0]}). Install Python 3.12 and run human.py with it. What it said: {log}")
        with open(ready, "w", encoding="utf-8") as f:
            f.write(FINDER)
    if not os.path.exists(model):
        download(model, FACE_MODEL)
    return python, model


def looked_at(have, who, do, *args):
    """One run of pictures.py, and what it says."""
    python, model = need_finder(have)
    words = run([python, "-X", "utf8", os.path.join(HERE, "pictures.py"), do, model, *args], os.path.join(HUMANS, "logs", f"{who}_pictures.log"))
    print(*("  " + l for l in re.findall(r"^PICTURE (.*)", words, re.M)), sep="\n")


def alike(have, who, picture, render, sheet, *likeness):
    """How like the picture they came out, as a finding: the same finder looks at both."""
    out = os.path.join(HUMANS, who, who + "_alike.json")
    looked_at(have, who, "compare", out, picture, render, sheet, *likeness)
    got = load(out)
    if not got["found"]:
        return dict(what="likeness", ok=False, says="no face could be found to compare with the picture")
    return dict(what="likeness", ok=got["middle"] <= ALIKE, says=f"the face's points lie {got['middle']:.1f} hundredths of its height from the picture's, at most {ALIKE} wanted; look at {os.path.basename(sheet)}")


def open_credits(have, spec):
    """The makers of an open person: head, skin, body and clothes. Names what it cannot tell."""
    lines, lacking = pieces(have, spec["packs"])
    with open(os.path.join(have["assets"], "ict", "CREDITS.md"), encoding="utf-8") as f:
        makers = re.findall(r"^\* (.+?)\s*$", f.read(), re.M)
    with open(os.path.join(have["assets"], "ict", "LICENSE"), encoding="utf-8") as f:
        licence = f.read().strip()
    head = [f"- Head, eyes, teeth and expressions: [ICT-FaceKit](https://github.com/USC-ICT/ICT-FaceKit), USC Institute for Creative Technologies, MIT, reshaped. By {', '.join(makers)}"]
    if spec.get("source"):
        s = load(os.path.join(have["assets"], "sources", spec["source"], "source.json"))
        head.append(f"- Skin of the head: from [{s['name']}]({s['url']}) by {s['author']}, {FREE.get(s['licence'], s['licence'])}, cleaned and repainted")
    return [*head, "- Body and base mesh: [MakeHuman](http://www.makehumancommunity.org), CC0", *lines, "", "ICT-FaceKit's licence:", "", *("> " + l if l.strip() else ">" for l in licence.splitlines())], lacking


def pieces(have, wants):
    """The makers of single garments, and the garments nobody can be named for."""
    lines, lacking = [], []
    for pack, piece in wants:
        notes = [load(f) for f in glob.glob(os.path.join(have["assets"], "packs", pack, "packs", "*.json"))]
        a = next((n[piece] for n in notes if piece in n), None)
        free = re.fullmatch(r"CC[ _-]*(0|BY)[ \d.]*", (a or {}).get("license") or "", re.I)    # not NC, ND or SA
        author = (a or {}).get("author")
        if not free or free[1] != "0" and author in (None, "", "unknown"):    # CC0 asks for no name
            lacking.append(f"{pack}/{piece}")
            continue
        lines.append(f"- {piece.split('_', 1)[-1].replace('_', ' ')}: by [{author or 'an unnamed maker'}]({a.get('source') or 'http://www.makehumancommunity.org'}), {re.sub('[_-]', ' ', a['license'])}, altered to fit")
    return lines, lacking


def write_credits(out, who, lines):
    with open(os.path.join(out, "CREDITS.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(f"# Credits for {who}\n\nKeep these with anything you ship.\n\n" + "\n".join(lines) + "\n")


def credited(lacking):
    return dict(what="credits", ok=not lacking, says="every maker is named in CREDITS.md" if not lacking else "no free licence or no maker known for " + ", ".join(lacking))


def verdict(found):
    for f in found:
        print("PASS" if f["ok"] else "FAIL", f["what"] + ":", f["says"])


def check(o):
    have, path = settings(), read_person(o.who)
    if is_meta(path):
        return check_meta(o, have, path)
    check_open(o, have, path, read_said(have, o.who, path))


# --- check, for a MetaHuman ------------------------------------------------------------------------------------------------------------

@contextlib.contextmanager
def workshop(have, kind="metahuman"):
    """The project people are made in, one at a time. Theirs only ever gets finished people: a build that breaks off, a sign-in that fails or Epic's own
    big source files never touch it, and it need not have the plugins for making people, only those for showing them."""
    os.makedirs(WORKSHOP, exist_ok=True)
    with open(os.path.join(WORKSHOP, "lock"), "a+b") as f:
        waited = False
        while True:
            try:    # the system lets go of it when this program ends, however it ends
                if os.name == "nt":
                    import msvcrt
                    f.seek(0)
                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if not waited:
                    print("another check is using the workshop: waiting for it")
                waited = True
                time.sleep(1)
        project, mark = os.path.join(WORKSHOP, "Workshop.uproject"), os.path.join(WORKSHOP, "engine.txt")
        was = open(mark, encoding="utf-8").read() if os.path.exists(mark) else version(have)
        if was != version(have):    # Epic's shared parts belong to one version
            shutil.rmtree(os.path.join(WORKSHOP, "Content"), ignore_errors=True)
        os.makedirs(os.path.join(WORKSHOP, "Config"), exist_ok=True)
        save(project, dict(FileVersion=3, EngineAssociation=version(have), Plugins=[dict(Name=n, Enabled=True) for n in (*(OPEN_IMPORT if kind == "open" else ("MetaHumanCharacter", "HairStrands")), "PythonScriptPlugin", "EditorScriptingUtilities")]))
        text = "[/Script/WindowsTargetPlatform.WindowsTargetSettings]\nDefaultGraphicsRHI=DefaultGraphicsRHI_DX12\n+D3D12TargetedShaderFormats=PCD3D_SM6\n"
        with open(os.path.join(WORKSHOP, "Config/DefaultEngine.ini"), "w", encoding="utf-8", newline="\n") as g:
            g.write(with_lines(text, needs(kind)[1])[0])
        with open(mark, "w", encoding="utf-8") as g:
            g.write(version(have))
        yield project


def made_here(worn):
    """The scripts behind the clothes that are nobody's model. Whoever wears none is not made anew when these change."""
    laced = any(worn.get(k) for k in ("lace", "bows", "headdress"))
    return ["skirts.py"] * (laced or str(worn.get("trousers")).startswith("made/")) + ["trims.py"] * laced


def stamps_meta(have, who, spec):
    """What each stage depends on. Rigging and textures take Epic's cloud a minute or two, so the body's stamp knows nothing of hair and clothes."""
    there = lambda folder, *names: [p for p in (os.path.join(folder, n) for n in names) if os.path.exists(p)]
    said = lambda what: json.dumps(what, sort_keys=True).encode()
    with open(os.path.join(UNREAL, "meta_build.py"), "rb") as f:
        first = f.read().split(b"# --- dress ---")[0]    # its part for this stage
    person, looks = spec["person"], there(UNREAL, "meta_looks.py")
    body = stamp(said([version(have), *(person[k] for k in ("preset", "face", "skin", "eyes", "body"))]), first, *looks)
    outfit = stamp(body.encode(), said(spec["body_is"]), *there(ENGINE, *made_here(spec["body_is"]), "body.py", "wear.py", "metahuman.py", "poses.py", "cloth.py", "paint.py", "mesh.py", "raster.py", "bake.py", "bake.dll"))
    accessories = stamp(outfit.encode(), said(person["accessories"]), *there(ENGINE, "accessories.py", "metahuman.py", "wear.py", "mesh.py"))
    dress = stamp(outfit.encode(), accessories.encode(), said([person["hair"], have.get("quality", "high")]), *there(UNREAL, "meta_build.py", "import_person.py", "meta_accessories.py"), *looks)
    return dict(body=body, outfit=outfit, accessories=accessories, dress=dress, checked=stamp(dress.encode(), person_file(who)))    # the file too: an edit after the check is not imported unseen


def judged(who, spec, quality, came, fit=None):
    """PASS or FAIL for what can be told from the finished blueprint. came: <who>_unreal.json. fit: <who>_fit.json, points that come through the clothes in each pose, if body.py wrote it."""
    meshes = {m["asset"] for m in came["meshes"].values()}
    lacking = [n for n in ("Body", "Face") if n not in came["meshes"]] + [n for n in came["layers"] if n not in meshes]
    wanted = [n for slot, n in spec["grooms"].items() if n and not (slot == "Eyelashes" and quality == "light")]    # there Epic leaves the lashes to the face's own
    lost = [n for n in wanted if not any(n in g for g in came["grooms"].values())]
    lacking += [n + (" (only high quality draws hair this fine; light paints it on the skin, paler than asked: choose a longer style, or init --quality high)" if quality == "light" else "") for n in lost]
    many = sum(m["triangles"] for m in came["meshes"].values())
    strangers = [f for f in came["files"] if not f.startswith("/Game/Humans/")]
    return [dict(what="assembly", ok=True, says=f"Epic's assembly succeeded, quality {quality}"),
            dict(what="layers", ok=not lacking, says="the blueprint has " + ", ".join(["body", "face", *came["layers"], *wanted]) if not lacking else "the blueprint lacks " + ", ".join(lacking)),
            dict(what="triangles", ok=0 < many <= MOST[quality], says=f"{many} at the finest level, without the hair; at most {MOST[quality]}"),
            dict(what="files", ok=not strangers, says=f"{len(came['files'])}, all in /Game/Humans" if not strangers else "it leans on files elsewhere: " + ", ".join(strangers[:5])), *(well_worn(fit, quality, True) if fit else [])]


MOVES = ("walk", "run")
HOLE = dict(skin=3, torn=2, inside=3, folded=6)    # square centimetres in one place, from the side where most of it is seen
MOVING = dict(skin=8, torn=2)    # the same in a step, where one looks up a short sleeve or under a hem for a moment
# In a step a MetaHuman's helper bones, which the game moves by rules of its own, only go along with the others here. That shows more than there is: with the bones as Unreal had moved them
# Frank's worst was 13 cm2 and not 21, then 5 and not 10, and Irma's 1 and not 9.
EPIC, EPIC_POINTS = dict(skin=12, torn=12), 1.6


def fits(fit, quality, epic=False):
    skin = "seen" if quality == "light" else "skin"    # there the skin that nobody can see is cut away
    under = fit["covered"] + fit.get("covered_clothes", 0)    # skin, and clothes under others
    through = {pose: x[skin] + x["clothes"] for pose, x in fit["poses"].items()}
    most = {pose: round(under * .0025 * (EPIC_POINTS if epic and pose.startswith(MOVES) else 1)) for pose in through}
    worst = max(through, key=lambda p: through[p] / max(most[p], 1))
    where = ", ".join(fit["poses"][worst]["where"])
    ok = through[worst] <= most[worst]
    return dict(what="clothes cover the skin", ok=ok, says=f"points that come through, of {under} under something: at most {through[worst]}, in {worst} ({most[worst]} allowed)" + ("" if ok else f", at {where}; " + "; ".join(f"{p} {n}" for p, n in through.items() if n > most[p])))


def whole(fit, moving=(), most=MOVING):
    """Whether the clothes look whole on somebody who stands: points of skin alone do not tell a hole, nor a flap that is folded over itself. moving: more poses, in which skin counts."""
    names, bad = dict(skin="bare skin", torn="skin through the cloth", inside="the inside of the cloth", folded="a fold over itself in the trousers"), []
    for pose, limits in {**{p: most for p in moving}, "idle": HOLE}.items():
        seen = fit["eye"][pose]
        bad += [f"{names[k]} in {pose}, {seen[k]['cm2']:g} cm2 at {seen[k]['at']}" for k in limits if k in seen and seen[k]["cm2"] > limits[k]]
    return dict(what="the clothes are whole", ok=not bad, says=("standing and moving" if moving else "standing") + ", seen from all round: " + ("; ".join(bad) + " (cm from between the feet: to their left, back, up)" if bad else "no hole and no flap"))


def well_worn(fit, quality="high", epic=False):
    """Both, over whole steps of walk and run: holes come and go within two frames."""
    return [fits(fit, quality, epic), whole(fit, [p for p in fit["eye"] if (p.startswith(MOVES) if epic else p != "rest")], EPIC if epic else MOVING)]


def staged(stages, was, now, done, log):
    """Makes what is not as it was. stages: (name, what makes it, the files it makes). was: the stamps of the last time, kept in the file `done`."""
    for part, make, makes in stages:
        if was.get(part) == now[part] and all(map(os.path.exists, makes)):
            print(f"{part}: as it was" if makes else f"{part}: none")
            continue
        if makes:
            print(f"making the {part}")
        order = list(now)    # what comes after is made from this, and what neither route's order names is of the other route: all of it goes
        for k in [k for k in was if k not in order or order.index(k) >= order.index(part)]:
            del was[k]
        save(done, was)
        twice(make, log(part))
        missing = [f for f in makes if not os.path.exists(f)]
        if missing:
            stop(f"that made no {os.path.basename(missing[0])}: see humans/logs/{os.path.basename(log(part))}")
        was[part] = now[part]
        save(done, was)


def check_meta(o, have, path):
    out, log = os.path.join(HUMANS, o.who), lambda n: os.path.join(HUMANS, "logs", f"{o.who}_{n}.log")
    spec, quality = read_said(have, o.who, path), have.get("quality", "high")
    need_epics(have, spec)
    need_packs(have, spec["packs"])
    done, worn = os.path.join(out, "built.json"), [k for k in ("shirt", "trousers", "shoes") if spec["body_is"][k]]
    was, now = load(done) if os.path.exists(done) else {}, stamps_meta(have, o.who, spec)
    was.pop("checked", None)
    save(done, was)
    env = {"HUMAN_FROM": slashes(out), "HUMAN_WHO": o.who, "HUMAN_QUALITY": quality}
    bare = os.path.join(out, "bare.fbx")
    with workshop(have) as project:
        home = os.path.join(WORKSHOP, "Content/Humans", o.who)

        def clear(*patterns):
            for p in patterns:
                for f in glob.glob(os.path.join(out, p)):
                    os.remove(f)

        def body():
            if not have.get("signed_in"):
                print("Epic's cloud rigs and paints the MetaHuman. The first time on a computer it opens your browser: sign in to Epic there, and this goes on by itself")
            clear("bare.fbx")
            unreal(have, project, "meta_build.py", log("body"), f"HUMAN {o.who} body done", {**env, "HUMAN_STAGE": "body"}, draws=True)
            save(SETTINGS, dict(settings(), signed_in=True))

        def outfit():
            clear(f"{o.who}_outfit.fbx", f"{o.who}_fit.json", f"{o.who}_hidden.png")
            if worn:
                blender(have, "body.py", log("outfit"), have["assets"], out, path, bare)

        def accessories():
            clear(*(f"{o.who}_{a}.fbx" for a in spec["person"]["accessories"]))
            if spec["person"]["accessories"]:
                blender(have, "accessories.py", log("accessories"), have["assets"], out, path, bare)

        def dress():
            clear(f"{o.who}_unreal.json")
            for folder, _, files in os.walk(home):    # nothing of the last outfit or haircut stays
                for f in files:
                    if f != f"MH_{o.who}.uasset":
                        os.remove(os.path.join(folder, f))
            words = unreal(have, project, "meta_build.py", log("dress"), f"HUMAN {o.who} dress done", {**env, "HUMAN_STAGE": "dress"}, draws=True)
            if "MetaHuman Character assembly succeeded" not in words:
                stop(f"Epic's assembly did not succeed: see {log('dress')}")

        stages = (("body", body, [bare, os.path.join(home, f"MH_{o.who}.uasset")]), ("outfit", outfit, [os.path.join(out, o.who + "_outfit.fbx")] if worn else []),
                  ("accessories", accessories, [os.path.join(out, f"{o.who}_{a}.fbx") for a in spec["person"]["accessories"]]),
                  ("dress", dress, [os.path.join(out, o.who + "_unreal.json"), os.path.join(home, f"BP_{o.who}.uasset")]))
        staged(stages, was, now, done, log)
    lines, lacking = pieces(have, [p for p in spec["packs"] if p[0] != "system"])
    write_credits(out, o.who, [f"- Face, body and hair: a MetaHuman made with Epic Games' MetaHuman Creator from the preset {spec['preset']}, under the [Unreal Engine licence](https://www.unrealengine.com/eula)", *lines])
    fit = os.path.join(out, o.who + "_fit.json")
    found = [*judged(o.who, spec, quality, load(os.path.join(out, o.who + "_unreal.json")), load(fit) if os.path.exists(fit) else None), credited(lacking)]
    save(os.path.join(out, "measured.json"), found)
    save(done, dict(was, checked=now["checked"]))
    verdict(found)
    if not all(f["ok"] for f in found):
        raise SystemExit(1)


# --- check, for an open person -----------------------------------------------------------------------------------------------------------

def rules(path):
    """The part of a file that said.py cannot write down: its marks, which hold rules, and whatever those lean on."""
    with open(path, encoding="utf-8") as f:
        lines = ast.parse(f.read()).body
    told = {"source", "skin", "face", "eyes", "complexion", "hair", "body"}    # stamped by what they say
    names = lambda x: {n.id for t in getattr(x, "targets", []) for n in ast.walk(t) if isinstance(n, ast.Name)}
    plain = lambda x: isinstance(x, ast.Expr) or names(x) and all(n in told or re.match("shirt|trousers|shoes", n) for n in names(x))
    return "\n".join(ast.dump(x) for x in lines if not plain(x)).encode() if any("marks" in names(x) for x in lines) else b""


def stamps_open(have, who, spec):
    """What each stage depends on."""
    code = lambda folder, *names: [p for p in (os.path.join(folder, n) for n in names) if os.path.exists(p)]
    said = lambda *what: json.dumps(what, sort_keys=True).encode()
    shown = lambda *names: [spec["pictures"][k] for k in names if k in spec.get("pictures", {})]
    figure, faces = shown("body", "body_side"), shown("front", "three", "side")
    read = stamp(said(sorted(spec.get("pictures", {}))), *figure, *faces, os.path.join(HERE, "pictures.py")) if figure or faces else "none"
    head_wear = spec["open"]["hair"] if spec["body_is"].get("bows") or spec["body_is"].get("headdress") else None    # that lies on the hair
    body = stamp(said(spec["body_is"], *[head_wear] * bool(head_wear)), *figure, *code(HERE, *["pictures.py"] * bool(figure)), *code(ENGINE, *["figure.py"] * bool(figure), *made_here(spec["body_is"]), "body.py", "wear.py", "poses.py", "cloth.py", "paint.py", "mesh.py", "raster.py", "bake.py", "bake.dll"))
    marks = rules(person_file(who))
    head = stamp(body.encode(), said(spec.get("source"), *(spec["open"][k] for k in ("face", "eyes", "complexion")), in_one(have)), marks, *faces, *code(HERE, *["pictures.py"] * bool(faces)), *code(ENGINE, "face.py", "ict.py", "sources.py", *["likeness.py", "places.npz"] * bool(faces)))
    hair = stamp(head.encode(), said(spec["open"]["hair"]), *code(ENGINE, "hair.py", "hair_grow.py", "hair_cards.py"))
    dress = stamp(hair.encode(), said(version(have), have.get("quality", "high")), *code(UNREAL, "open_build.py", "import_person.py"))
    return dict(pictures=read, body=body, head=head, hair=hair, dress=dress, checked=stamp(dress.encode(), person_file(who), *code(ENGINE, "measure.py")))


def judged_open(who, spec, quality, came, fit=None, one=False):
    """PASS or FAIL for what came out in Unreal. came: <who>_unreal.json. fit: <who>_fit.json, if they wear anything. one: body and clothes are one mesh there."""
    worn = any(spec["body_is"][k] for k in ("shirt", "trousers", "shoes"))
    wanted = ["Body", *["Outfit"] * (worn and not one), *(k.capitalize() for k, v in spec["open"]["hair"].items() if v and (quality == "high" or k == "hair" and v["style"] != "buzz"))]
    lacking = [n for n in wanted if n not in came["layers"]]
    many = sum(x[0] for x in came["triangles"].values())
    strangers = [f for f in came["files"] if not f.startswith("/Game/Humans/")]
    return [dict(what="layers", ok=not lacking, says="the blueprint has " + ", ".join(came["layers"]) if not lacking else "the blueprint lacks " + ", ".join(lacking)),
            dict(what="expressions", ok=came["morphs"] is None or came["morphs"] >= 53, says=f"{came['morphs']} morph targets, at least 53 wanted" if came["morphs"] is not None else "this Unreal cannot count them"),
            dict(what="triangles", ok=0 < many <= MOST[quality], says=f"{many} at the finest level, without the hair; at most {MOST[quality]}"),
            dict(what="files", ok=not strangers, says=f"{len(came['files'])}, all in /Game/Humans" if not strangers else "it leans on files elsewhere: " + ", ".join(strangers[:5])), *(well_worn(fit) if fit else [])]


def in_one(have):
    """Before 5.9 Python cannot write the blueprint's graph that makes clothes follow a body: there both have to come in one mesh."""
    return bool(have.get("unreal")) and tuple(map(int, version(have).split("."))) < (5, 9)


def check_open(o, have, path, spec):
    out, log = os.path.join(HUMANS, o.who), lambda n: os.path.join(HUMANS, "logs", f"{o.who}_{n}.log")
    quality, name = have.get("quality", "high"), lambda x: os.path.join(out, o.who + x)
    if spec.get("source"):
        fetch(have, spec["source"])
    need_packs(have, spec["packs"])
    need_face(have)
    done = os.path.join(out, "built.json")
    was, now = load(done) if os.path.exists(done) else {}, stamps_open(have, o.who, spec)
    was.pop("checked", None)
    save(done, was)

    def made(script, stage):
        return lambda: blender(have, script, log(stage), have["assets"], out, path, env={"HUMAN_WHOLE": "1"} if in_one(have) else None)
    pictures = spec.get("pictures", {})
    look = lambda: looked_at(have, o.who, "read", name("_pictures.json"), *(f"{k}={v}" for k, v in pictures.items()))
    staged((("pictures", look, [name("_pictures.json")]) if pictures else ("pictures", lambda: None, []), ("body", made("body.py", "body"), [name("_body.blend")]), ("head", made("face.py", "head"), [name(".fbx"), name("_face.npz")]), ("hair", made("hair.py", "hair"), [name("_hair.json")])), was, now, done, log)
    with workshop(have, "open") as project:
        content = os.path.join(WORKSHOP, "Content")
        home = os.path.join(content, "Humans", o.who)

        def dress():
            for f in glob.glob(name("_unreal.json")):
                os.remove(f)
            shutil.rmtree(home, ignore_errors=True)    # nothing of the last outfit or haircut stays
            mannequin(have, content)
            unreal(have, project, "open_build.py", log("dress"), f"HUMAN {o.who} done", {"HUMAN_FROM": slashes(out), "HUMAN_WHO": o.who, "HUMAN_QUALITY": quality}, draws=True)
        staged([("dress", dress, [name("_unreal.json"), os.path.join(home, f"BP_{o.who}.uasset")])], was, now, done, log)
    lines, lacking = open_credits(have, spec)
    write_credits(out, o.who, lines)
    print("measuring")
    twice(lambda: blender(have, "measure.py", log("measure"), out, path, str(MOST["high"])), log("measure"))
    found = [*(f for f in load(os.path.join(out, "measured.json")) if f["what"] != "triangles"), *judged_open(o.who, spec, quality, load(name("_unreal.json")), load(name("_fit.json")) if os.path.exists(name("_fit.json")) else None, in_one(have)), credited(lacking)]
    if "front" in pictures:
        found.append(alike(have, o.who, pictures["front"], name("_beside.png"), name("_beside.jpg")))
    save(os.path.join(out, "measured.json"), found)
    save(done, dict(was, checked=now["checked"]))
    verdict(found)
    if not all(f["ok"] for f in found):
        raise SystemExit(1)


# --- import ----------------------------------------------------------------------------------------------------------------------------

def bring(o):
    have, path = settings(), read_person(o.who)
    if not have.get("project"):
        stop("settings.json names no Unreal project. Run init --project X.uproject")
    out = os.path.join(HUMANS, o.who)
    built, said = os.path.join(out, "built.json"), os.path.join(out, o.who + "_said.json")
    checked = os.path.exists(built) and os.path.exists(said) and load(built).get("checked")
    kind = "metahuman" if is_meta(path) else "open"
    if not checked or kind == "open" and "open" not in load(said) or checked != dict(metahuman=stamps_meta, open=stamps_open)[kind](have, o.who, load(said))["checked"]:
        stop(f"{o.who} is not checked as they are now. Run `human.py check {o.who}` first")
    bad = [f["what"] for f in load(os.path.join(out, "measured.json")) if not f["ok"]]
    if bad and not o.anyway:
        stop(f"{o.who} fails {', '.join(bad)}. Fix it, or import with --anyway")
    bring_made(o, have, out, kind)


def digest(path):
    return stamp(path) if os.path.exists(path) else None


def carry(moves, spare):
    """Puts files in their places all together, or none. moves: (from, to); from None takes the old one away. Gives back what undoes it.
    They are copied beside the project first, so a full disk or a lost drive is met before anything has changed; the rest is only renaming."""
    done, made = [], []

    def undo():
        for to, old in reversed(done):
            if os.path.exists(to):
                os.remove(to)
            if old:
                os.replace(old, to)
        for folder in sorted(made, key=len, reverse=True):
            if os.path.isdir(folder) and not os.listdir(folder):
                os.rmdir(folder)
        shutil.rmtree(spare, ignore_errors=True)
    shutil.rmtree(spare, ignore_errors=True)
    os.makedirs(spare)
    try:
        for i, (source, _) in enumerate(moves):
            if source:
                shutil.copy2(source, os.path.join(spare, f"new{i}"))
        for i, (source, to) in enumerate(moves):
            folder = os.path.dirname(to)
            while not os.path.exists(folder):
                made.append(folder)
                folder = os.path.dirname(folder)
            os.makedirs(os.path.dirname(to), exist_ok=True)
            old = os.path.join(spare, f"old{i}") if os.path.exists(to) else None
            if old:
                os.replace(to, old)
            done.append((to, old))
            if source:
                os.replace(os.path.join(spare, f"new{i}"), to)
    except BaseException:
        undo()
        raise
    return undo


def plan(files, source, target, was, who):
    """What to carry into the project. files: those the person needs, relative to Content. was: what earlier imports put there, {file: digest}.
    Gives the moves, the shared files that stay as they found them, and those of this person's that somebody else made or changed."""
    moves, kept, theirs = [], [], []
    for f in files:
        there = digest(os.path.join(target, f))
        strange = there not in (None, was.get(f))
        if strange and f.startswith("Humans/Shared/"):
            kept.append(f)
            continue
        if there != digest(os.path.join(source, f)):
            if strange:
                theirs.append(f)
            moves.append((os.path.join(source, f), os.path.join(target, f)))
    for f in was:    # of an earlier outfit or haircut
        if f.startswith(f"Humans/{who}/") and f not in files and os.path.exists(os.path.join(target, f)):
            moves.append((None, os.path.join(target, f)))
            if digest(os.path.join(target, f)) != was[f]:
                theirs.append(f)
    return moves, kept, theirs


def bring_made(o, have, out, kind):
    """Copies a finished person from the workshop into their project, and takes the pictures there."""
    root, ledger = os.path.dirname(have["project"]), os.path.join(HUMANS, "imported.json")
    theirs = str(loose(have["project"]).get("EngineAssociation", ""))
    if re.fullmatch(r"5\.\d+", theirs) and theirs != version(have):
        stop(f"your project is for Unreal {theirs}, and {o.who} was made with {version(have)}. Run init --unreal with the folder of {theirs}, then check {o.who} again")
    plugins, lines = lacks(have, kind)
    if (plugins or lines) and not o.anyway:
        print("Your project lacks:", *told(have, plugins, lines), sep="\n  ")
        stop("this person would not look right there. Run `human.py init --project-settings` to add these, or import with --anyway")
    files = [f[len("/Game/"):] + ".uasset" for f in load(os.path.join(out, o.who + "_unreal.json"))["files"]]
    every = load(ledger) if os.path.exists(ledger) else {}
    was, content = every.get(have["project"], {}), os.path.join(root, "Content")
    env = {"HUMAN_FROM": slashes(out), "HUMAN_WHO": o.who}
    with workshop(have, kind):
        source = os.path.join(WORKSHOP, "Content")
        moves, kept, changed = plan(files, source, content, was, o.who)
        if changed and not o.replace:
            stop(f"{len(changed)} files in your project are not as import left them, such as Content/{changed[0]}: it would replace them. Save your changes under another name, then import with --replace")
        print(f"copying {sum(1 for m in moves if m[0])} files into {have['project']}")
        try:
            undo = carry(moves, os.path.join(root, "Saved", f"HumanKit-{os.getpid()}"))
        except OSError as e:
            stop(f"nothing was changed: {e}. Is the project open in the editor? Close it")
    try:
        if kind == "metahuman":
            unreal(have, have["project"], "meta_build.py", os.path.join(HUMANS, "logs", o.who + "_whole.log"), f"HUMAN {o.who} whole done", {**env, "HUMAN_STAGE": "whole"}, draws=True, plugins=plugins)    # a commandlet has no level to put anybody in
        else:
            mannequin(have, content)    # their skeleton
    except BaseException:
        undo()
        print("your project is as it was")
        raise
    shutil.rmtree(os.path.join(root, "Saved", f"HumanKit-{os.getpid()}"), ignore_errors=True)
    was = {f: d for f, d in was.items() if not f.startswith(f"Humans/{o.who}/")}
    save(ledger, dict(every, **{have["project"]: {**was, **{f: digest(os.path.join(content, f)) for f in files if f not in kept}}}))
    if kept:
        print(f"left {len(kept)} shared files as they were in your project, such as Content/{kept[0]}")
    print(f"{o.who} is in your project. In the editor: /Game/Humans/{o.who}/BP_{o.who}")
    if os.path.exists(os.path.join(UNREAL, "meta_picture.py")):
        mannequin(have, content)
        print("taking pictures in Unreal")
        unreal(have, have["project"], "meta_picture.py", os.path.join(HUMANS, "logs", o.who + "_picture.log"), f"HUMAN pictures of {o.who} done", {**env, "HUMAN_BLUEPRINT": f"/Game/Humans/{o.who}/BP_{o.who}"}, draws=True, plugins=plugins)
        if os.path.exists(os.path.join(HERE, "video.py")) and os.path.exists(os.path.join(out, "film.json")):
            print("joining the frames")
            run([sys.executable, "-X", "utf8", os.path.join(HERE, "video.py"), "--blender", have["blender"], "--film", out], os.path.join(HUMANS, "logs", o.who + "_film.log"))
        like, front = os.path.join(out, o.who + "_likeness.json"), load(os.path.join(out, o.who + "_said.json")).get("pictures", {}).get("front")
        if front and os.path.exists(like):
            found = alike(have, o.who, front, os.path.join(out, "unreal_like.png"), os.path.join(out, "unreal_beside.jpg"), like)
            print("PASS" if found["ok"] else "FAIL", "likeness in Unreal:", found["says"])
        print(*sorted(f for kind in ("unreal_beside.jpg", "unreal_*.png", "*.mp4", "*.gif") for f in glob.glob(os.path.join(out, kind))), sep="\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="do", required=True, metavar="init | new | check | import")
    a = sub.add_parser("init")
    for n in ("project", "blender", "unreal", "assets", "token-file"):
        a.add_argument("--" + n)
    a.add_argument("--route", choices=("metahuman", "open"))
    a.add_argument("--quality", choices=("high", "light"))
    a.add_argument("--project-settings", action="store_true", help="give the project what a MetaHuman needs")
    a.set_defaults(go=init)
    a = sub.add_parser("new")
    a.add_argument("who")
    a.add_argument("model", nargs="?")
    a.add_argument("--zip")
    a.add_argument("--preset", help="one of Epic's MetaHumans, to start the face from")
    a.add_argument("--skin", help="an open person with one of MakeHuman's own skins")
    a.set_defaults(go=new)
    a = sub.add_parser("check")
    a.add_argument("who")
    a.set_defaults(go=check)
    a = sub.add_parser("import")
    a.add_argument("who")
    a.add_argument("--anyway", action="store_true", help="although a check fails or the project lacks settings")
    a.add_argument("--replace", action="store_true", help="also files that were changed in the project since the last import: the changes are lost")
    a.set_defaults(go=bring)
    o = p.parse_args()
    sys.stdout.reconfigure(line_buffering=True, encoding="utf-8")
    o.go(o)


if __name__ == "__main__":
    main()
