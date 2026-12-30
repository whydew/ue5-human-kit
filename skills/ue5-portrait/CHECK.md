# Check a turnaround

Use a separate Python environment for this optional check. The 3D builder needs none of these packages. With Python 3.12 and the environment active, run

```sh
python -m pip install numpy opencv-contrib-python mediapipe
```

Save Google's [Face Landmarker model](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task) outside the repository. From this skill folder, run

```sh
python scripts/sheets.py "path/to/Character" --model "path/to/face_landmarker.task"
```

The checker reads PNGs locally. It never changes or deletes files. It accepts these wide sheets in the character folder.

| File | Views from left to right |
|---|---|
| `portrait.png`, `portrait-bald.png` | front, three, side |
| `body.png`, `body-bald.png`, `body-bald-sculpt.png` | front, three, side, back |

Except for the sculpt sheet, a complete set of individual views can replace a wide sheet. Append the view name before the extension, as in `portrait-bald-three.png`. When both exist, the checker compares individual drawings with the wide sheet.

Exit 1 means at least one `FIX`. Exit 0 means the automated checks passed. Review any `eye` messages manually. Treat angles and contour differences as estimates. Check identity across views, exact profile and rear angles, outfits beyond the primary, hair details and texture maps by eye.

## Blood acceleration

The Windows x64 build ships portraitnative.dll for AVX2 processors. The Python tools load the library beside the scripts automatically. Set UE5_DISABLE_BLOOD=1 before launching Python to use the original implementations. Missing or incompatible libraries also use the fallback. Keep the Python dependencies installed for the rest of the pipeline.

To rebuild from this folder, run `sh scripts/native/build.sh` with Blood 0.0.25, Clang 16 or newer and a linker on PATH. Use Git Bash on Windows. On Linux, build locally before running the tools. Build before initializing a fitting workspace so it receives the library. The native and Python results can differ slightly due to floating-point rounding.
