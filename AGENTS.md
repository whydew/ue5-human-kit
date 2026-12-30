# UE5 Human Kit

A skill that makes photoreal people for Unreal Engine 5. Start with [README.md](README.md); how it is used is in [SKILL.md](skills/ue5-human/SKILL.md).

- `skills/ue5-human` is all a user gets, and it has to work from any folder, for any Unreal project. No paths, names or tools of one machine or one game.
- **Blood first.** Write everything that can reasonably be implemented in Blood in Blood. Use Python only where Unreal, Blender, MediaPipe or another external API requires it. Keep those integration layers thin and compatible with the host's bundled packages.
- When changing existing Python code, migrate the parts you touch to Blood where practical. Keep a duplicate Python implementation only when technically necessary. Document supported platforms and build steps. Rebuild and test changed native code locally and commit the matching binary when the package ships it.
- During development, run tests for the affected behaviour. For changes to measurement checks, run the relevant cases in `tests/faults.py`. For small visual changes, inspect a representative example on the affected route.
- Before a release, run `python -m pytest tests` and verify both routes in a scratch Unreal project. Run `check` and `import` for a woman and a man from each of `people/meta` and `people/open`. Compare all pictures and clips with the previous results. Check tight and loose clothing on both builds.
- For significant changes to appearance, run the release checks for the affected routes before review and include matched before and after views in the pull request. Report what was tested and any gaps.
- Keep downloaded models, tokens and `humans/` out of the repo.
