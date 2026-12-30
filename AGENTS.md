# UE5 Human Kit

A skill that makes photoreal people for Unreal Engine 5. Start with [README.md](README.md); how it is used is in [SKILL.md](skills/ue5-human/SKILL.md).

- `skills/ue5-human` is all a user gets, and it has to work from any folder, for any Unreal project. No paths, names or tools of one machine or one game.
- `scripts/human.py` runs on plain Python. `scripts/engine` runs inside Blender, `scripts/unreal` inside Unreal; neither may need a package those lack.
- `native` holds the slow parts in Blood; `bake.dll` in `scripts/engine` is built from it. After a change there: `sh native/build.sh`, and commit both. Whatever calls it (`bake.LIB`) keeps a way that works without it.
- After a change: `python -m pytest tests`. After one to the engine or to `scripts/unreal`: `check` and `import` a woman and a man of `people/meta` into a scratch project, open every picture and clip, and lay them beside the last ones, and the same of `people/open`. After one to the cloth: tight and loose clothes, on a woman and a man. After one to `measure.py`: `tests/faults.py`. After one to `likeness.py`, `figure.py` or `pictures.py`: a woman and a man from pictures of them; `tests/places.py` makes and tries `places.npz`.
- Keep downloaded models, tokens and `humans/` out of the repo. Pictures under `docs/` need their makers in CREDITS.md.
- A pull request that changes how people look shows before and after, from the same side.
