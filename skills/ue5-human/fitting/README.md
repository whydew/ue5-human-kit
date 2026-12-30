# Fit a MetaHuman to illustrated turnarounds

This experimental workshop targets Windows, Unreal 5.9 Creator geometry and Blender 5.3. It builds and previews character parts in a private project. Import into a game remains separate. Read [LESSONS.md](LESSONS.md) before the first fit: it has the order of work, what to accept at each step, the checks to run and the faults met so far.

## Start a private workspace

Use Python 3.12 in a virtual environment. Save the [Face Landmarker](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task) and [six-class selfie segmenter](https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/1/selfie_multiclass_256x256.tflite) outside the repo. The segmenter is needed for hair and clothing. From this folder in PowerShell, adjust the example paths and replace `subject` throughout with a lowercase ID beginning with a letter and containing only letters and digits.

```powershell
python -m pip install numpy scipy opencv-contrib-python mediapipe Pillow scikit-image
$fit = (Resolve-Path ./fit.py).Path
$work = Join-Path $HOME 'PortraitWork/subject'
python $fit init $work --id subject --sheets "$HOME/Drawings/subject" --model "$HOME/Models/face_landmarker.task" --segmenter "$HOME/Models/selfie_multiclass_256x256.tflite"
python $fit prepare $work
python $fit landmarks $work
python $fit masks $work
```

Run one command at a time and stop on errors. Prepare checks the portrait skill's five wide PNGs (portrait, portrait-bald, body, body-bald, body-bald-sculpt) and separate views where available. Fix flagged drawings first. Inspect `shots/lm_subject.jpg` and `hd/subject_*_m.jpg`.

Each new workspace gets its own copy of the tools. Edit the generated literal dictionary in `roster/subject.py`. The defaults and required measurements are in `roster.py` under `KEYS`. Keep drawings, local paths, working meshes, textures and settings out of Git.

## Fit and assemble

Use a **disposable workshop project** with Creator Core Data, MetaHuman Creator, Python editor scripting, Geometry Script, Groom and Alembic groom import enabled. Complete Epic sign-in. Duplicate a Creator character at `/Game/Subject` or set its asset name under `asset` in the roster. The scripts remove the rig, edit and save the character, create a studio level and replace generated assets under `/Game/PortraitFit`, `/Game/Hair` and `/Game/MetaHumans`. Keep unrelated content out of the project.

Close the editor. Set `$editorPath` to UnrealEditor.exe and `$workshopUproject` to the .uproject file. Check `live.txt` and `live.log` after each editor session.

```powershell
$ue = @('--editor', $editorPath, '--project', $workshopUproject)
python $fit basis $work @ue
python $fit topology $work
python $fit fit $work @ue
python $fit build $work @ue
python $fit pose $work @ue
```

- **Basis and topology** sample the installed presets and map the exported body onto the combined mesh. Expect 1,397 coefficients and 24,049 face vertices. If the exports disagree, check pose, units and engine version.
- **Fit** runs the face solver against three angles and fits the standing body. Inspect residuals in `solve.py.log`, measurements in `bodyfit.py.log` and the views in `shots`. Saved coefficients and the base mesh are reused. Start a fresh workspace for a different design.
- **Build and pose** request rigging and textures, export FBX, then capture raw, adjusted and posed meshes. Review bald head and body pictures before dressing.

## Refine and dress

Run direct tools from the workspace with the same virtual environment.

```powershell
Set-Location $work
$config = Get-Content ./fit.json -Raw | ConvertFrom-Json
$env:FIT_LANDMARKER = $config.model
$env:FIT_SEGMENTER = $config.segmenter
python hd/bald.py subject
python hd/sil2.py subject
blender -b -P dumpbody.py -- . subject
python $fit wardrobe $work
python fitbody.py subject
```

Review the measurements before adding `write` to fitbody.py. It changes posture.json. For a head correction, mark `ear_heads` using the roster instructions and run `python heads.py . subject`. Keep the previous head JSON before using heads3.py, likeness3.py or profile3.py as corrections can accumulate. Repeat pose after geometry changes.

Set `side_arm` from the side drawing. In the workspace copy of outfits.py, define `OUTFITS["subject"]` as a dictionary keyed by integer outfit number. Each value is an ordered list of garment dictionaries, outermost first. For example, `OUTFITS["subject"] = {1: [J(), FLAT()]}` starts trousers and shoes. Add a top matched to the drawing. Use the file's measurements in centimetres from the sole. A roster entry such as `'props': {1: [('head', 'headphones', {})]}` attaches an accessory by bone.

```powershell
python wardrobe.py . subject 1
blender -b -P ward_fbx.py -- . subject_01
python props.py . subject 1
blender -b -P props_fbx.py -- . subject_01
python $fit preview $work @ue
```

Preview defaults to outfit 01 without a custom groom. Set `FIT_OUTFIT` to another two-digit number to switch. Inspect stills and movement tests in shots, especially hems, shoulders and joint bends. Use review/make.py for comparisons once the corresponding views exist. Run `python checks.py . subject` before showing a picture; `hd/edges.py subject write` corrects the standing body's outline by number, `hd/dress.py subject 01` measures the dressed one and `hd/grid.py subject` the bald head.

## Hair and paint

Run hair_abc.bat in an x64 MSVC developer shell with four arguments in order. Supply the Alembic and Imath install roots containing include, then full paths to Alembic.lib and the matching Imath library. The exporter goes into tool/.

In hairstyles.py add `STYLES["subject"] = guided_style((0, 0), guides)` with at least four distinct root-to-tip paths, each containing at least three XYZ points in centimetres. Follow the file's coordinate conventions. Supply hair_colour and requested measurements in the roster. Run `python groom.py . subject`, set `$env:FIT_STYLE = 'subject_face'` and repeat preview.

Facepaint, makeup, iris, despot and tattoo scripts need the matching local UVs, masks, capture views and exported textures described in each file. Work on copies. `haircurve.py` and `hairtone.py` correct the hair colour from the last Unreal portraits. Material setup and final texture comparisons are manual.

## Verification boundary

Offline, hair, clothes and the measuring tools were run on one existing character's Creator exports and compared with the scripts they come from. The complete sequence from a new Creator project through a dressed preview still needs an Unreal run. Advanced corrections can require additional landmarks, captures and texture files. No character settings, meshes, images, binaries or learned models are distributed.

## Standalone fitting tools

Run these from the workshop with the programs copied by init. Rebuild with `sh cli/build.sh` before creating a new workspace. For an existing one, copy the updated programs from `tools/` after backing up your work.

- `court <work> <who_nn> [turn_degrees] [v]` fits court shoes and tights. The turn defaults to 32 degrees. Add `v` for detailed measurements.
- `sash <work> <who_nn>` fits a sash to the existing eight-weight Creator top in `ward/<who_nn>_top.npz` and its `_top_c.png` texture.
- Both commands require an explicit outfit tag such as `sample_03`. Supply front, three, side and back comparison images named `sample_body_<view>.png` in `review/r5` under the workspace, or set `FIT_REVIEW` to a different relative folder. Textures use the outfit tag. Run one outfit at a time because previews and intermediate meshes share `tmp/`.
- `seen <pair.png> <height_cm> [low] [high] [limit_cm] [kink_cm]` compares body outlines. `likeface <points.bin>` compares paired face landmarks (468 little-endian float32 XYZ triples per view, reference then result). Both return 1 for measurements outside tolerance.
- `facepush <points.bin> <landmarks.bin> <heads_dir> <posture.json> <who> <yaw> <pitch> <yaw3> <pitch3> [strength] [three]` uses front and three-quarter pairs plus 468 XYZ landmarks to append a correction to the head file. Back up the head file before running.

Court fitting needs prepared mesh arrays. Create `tmp/court_out` and put flat little-endian arrays in `tmp/court_in`. Use the prefixes `legs_`, `shoes_` and `ward_` (the original shoe binding). Supply `v.bin` and `p.bin` as float64 XYZ triples and `wi.bin` and `ww.bin` as eight int32 indices and eight float64 weights per point. For legs also supply `t.bin` (int32 triangle indices) and `uv.bin` (three float64 UV pairs per triangle). The resulting legs and shoes arrays use the same layout in `tmp/court_out`.

## Blood acceleration

The Windows x64 build ships fitnative.dll for AVX2 processors. The Python tools load the library beside the scripts automatically. Set UE5_DISABLE_BLOOD=1 before launching Python to use the original implementations. Missing or incompatible libraries also use the fallback. Keep the Python dependencies installed for the rest of the pipeline.

On Windows, use `./fit.exe` in place of `python $fit` for the workshop commands. Set `FIT_PYTHON` to the Python interpreter for the remaining integration scripts. The standalone tools also cover jawline, image cleanup, outlines, trimming, measurements and headless checks.

To rebuild from this folder, run `sh native/build.sh` with Blood 0.0.25, Clang 16 or newer and a linker on PATH. Use Git Bash on Windows. On Linux, build locally before running the tools. Build before initializing a fitting workspace so it receives the library. `sh cli/build.sh` builds the stand-alone programs (`topology`, `nape`, `earmove`, `headwide`, `nosewide`); the Python script of the same name does the same without them. Hair grown with and without the library differs slightly: OpenCV's distances and Lab colours are rounded, the library's are exact.
