# UE5 Human Kit

**Describe a person to your coding agent. Get a dressed, rigged, photoreal human in your Unreal Engine 5 project.**

![Six people made with this kit](docs/people.jpg)

They are Epic's MetaHumans with faces of their own, in this kit's clothes. The mannequin animations you already have just work:

![The same six walking, filmed inside Unreal](docs/walk.gif)
![And running](docs/run.gif)

This is a skill for coding agents such as Claude Code, Codex, Antigravity, OpenCode or Muse Code. You say who you want; the agent gives a MetaHuman a new face, skin and hair, dresses it, checks its own work and imports it, without opening the editor.

## Or without Epic's MetaHumans

![Five people of the open route](docs/open_people.jpg)
![Three of them looking, smiling and speaking](docs/open_face.gif)
![All five walking](docs/open_walk.gif)

The [open route](skills/ue5-human/OPEN.md) needs no Epic account: a free head with real eyes and 53 expressions, free skins, and hair grown strand by strand. Very close up a MetaHuman still looks better. Your project remembers which route you chose.

## Design a character with drawings

For drawings, install [ue5-portrait](skills/ue5-portrait/SKILL.md) separately by copying its folder into your agent's skills folder. Try `$ue5-portrait invent a retired ferry captain in a yellow raincoat`. You can also supply photos to guide an original character's build, coloring and style. **It deletes local original uploads after successful verification unless you ask to keep them.** The [sheet checker](skills/ue5-portrait/CHECK.md) is read-only. On the open route the kit then [shapes the face and body to the drawings by itself](skills/ue5-human/OPEN.md#make-them-look-like-pictures) and shows you both side by side. A MetaHuman is fitted to them by eye.

![Two people made from pictures: the picture, ours in Unreal, and both over one another](docs/like_pictures.jpg)

## Install

```sh
npx skills add Steve524/ue5-human-kit
```

Or copy `skills/ue5-human` into your agent's skills folder.

You also need:

- [Blender](https://www.blender.org/download/) 5.3 or newer
- Unreal Engine 5.6 or newer (tested on 5.9), with a project to put people into
- For MetaHumans, **MetaHuman Creator Core Data**: in the Epic Games Launcher, Library > the arrow beside your engine > Options
- For MetaHumans, an Epic account. The first person opens your browser once to sign in
- Python 3.9 or newer

Then ask your agent, in your project's folder:

> Make me a park ranger, mid-twenties, long brown hair, green plaid shirt and cargo trousers, and put her in my Unreal project.

The first run sets everything up. It downloads about 300 MB to 1 GB of free clothes and skins, once.

## Skirts and lace

![Five people in skirts](docs/skirts.jpg)

Six skirts, cut round whoever wears them, for both routes. The open route also has socks, bows and a lace headdress.

## The four commands

Your agent runs these. You can too.

| Command | What it does |
|---|---|
| `init` | Finds Blender and Unreal, and remembers your project, route and quality |
| `new` | Starts a person: from one of Epic's 29 presets, or on the open route from a free skin or a Sketchfab head |
| `check` | Builds the person in a workshop of its own and looks for faults by itself |
| `import` | Puts them into your project, photographs them and films them walking and running; open people also speak |

Everything about a person is in one short file, `humans/<name>.py`; the rest of that folder is made from it and stays out of git. Change a line and run `check` again: only what changed is made anew.

## Layers

![Body, body with hair, clothes alone, and all together](docs/layers.jpg)

Body, hair, shirt, trousers, shoes and accessories (glasses, hats, a bag; MetaHumans only so far) can each be left out, so you can have a bare body, a body with hair, or the whole person. `init --quality light` makes lighter people for crowds.

## It checks its own work

- **By measuring:** is every layer there, too many triangles, skin or holes in the clothes through whole steps of walk and run, missing credits.
- **By looking:** a second agent that did not build the person goes through the pictures and clips with a [fixed checklist](skills/ue5-human/REVIEW.md).

## Good to know

- **Licences.** Clothes and accessories are CC BY or CC0. Each person comes with a `CREDITS.md`: ship it with your game. MetaHumans come under [Epic's terms](https://www.metahuman.com/license): use them in your game, but don't put the finished files in a public repo.
- **Nobody real.** Faces are reshaped into new people. Please don't use it to copy real ones.
- **Not yet:** lip sync, expressions for MetaHumans, swinging hair, glasses, hats and bags on the open route, belts, scarves, backpacks.
- **Tested on** Windows 11 with Blender 5.3 and Unreal 5.9. Mac and Linux paths are in the code, but nobody has tried them.

## Working on the kit

```sh
pip install numpy hypothesis pytest
python -m pytest tests                                            # rules, in seconds
python tests/faults.py <blender> humans/kofi humans/kofi.py       # puts faults into a finished person: are they found?
sh native/build.sh                                                # after a change to native/
```

The slow parts, cloth and painting, are written in [Blood](https://github.com/anomalyco/blood) in `native/` and shipped built, as `bake.dll`, so nobody has to install a compiler. It is for 64-bit Windows. Everywhere else the kit falls back on Blender's cloth and numpy: about twice as slow, and clothes fold a little differently.

## Thanks

By **Steven** ([Steve524](https://github.com/Steve524)), **Matt** ([whydew](https://github.com/whydew)) and **Paul** ([pauls0309](https://github.com/pauls0309)). The method and most of the engine are by **Matt**, who made them for the game BuckWild and let this kit be built from them. [MIT licence](LICENSE). The people in the pictures are credited in [CREDITS.md](CREDITS.md). The idea of pairing automatic checks with a reviewer that did not do the work comes from [Impeccable](https://github.com/pbakaus/impeccable).
