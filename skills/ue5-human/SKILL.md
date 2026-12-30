---
name: ue5-human
description: Make or edit photoreal human characters for Unreal Engine 5, dressed, rigged and with a face of their own, from one short file and without opening the editor. As Epic's MetaHumans, or on an open route that needs no Epic account. Use when asked for a person, NPC, crowd member or human character for an Unreal project, or to change the face, hair, body, clothes or accessories of one made with this kit.
---

# UE5 human

You write one short file per person, `humans/<who>.py`. Four commands make the person from it and bring them into the user's project, where the mannequin's animations play on them at once. Run them from the user's project folder with Python 3.9 or newer; `human.py` stands for `<this skill>/scripts/human.py`, and its first lines list every option.

| Command | Does |
|---|---|
| `human.py init --project X.uproject` | Once per project. Finds Blender and Unreal, and remembers the route and quality in `humans/settings.json` |
| `human.py new <who> --preset <name>` | Starts the person's file. Without a preset it lists the 29 |
| `human.py check <who>` | Builds what changed, in a workshop of its own, and measures it |
| `human.py import <who>` | Copies the finished person into the project, photographs and films them there |

**The route is settled once.** `settings.json` keeps it, so ask nobody twice. `metahuman` is the default. It needs Unreal 5.6 or newer, an Epic account and MetaHuman Creator Core Data; `init` says where to click if that is missing. If the user cannot or will not use MetaHumans, run `init --route open` and follow [OPEN.md](OPEN.md) for the steps that differ.

**Quality** is settled once too. `high` keeps the whole body under the clothes, so every layer comes off. `--quality light` is for crowds: far fewer triangles, and the skin that clothes cover is cut away. Buzz cuts and stubble are only painted on there, too pale, and `check` fails them: give a crowd longer hair and no stubble, or use `high`.

## Defaults

- **Match the references.** Approved drawings are the target, and the aim is a nearly identical result. Keep every distinctive feature, and go ahead without asking whether a close likeness is meant.
- **No triangle limit.** Use what the visible detail needs, and report counts for information only. `light` is for crowds the user asks for.
- **Resolve routine choices yourself.** Ask only when conflicting or missing information changes the result. If something technical prevents a match, name it briefly and get as close as possible.

## Fit an approved turnaround

For a request to fit MetaHuman geometry to approved drawings, follow [the experimental fitting workflow](fitting/README.md) and its [lessons](fitting/LESSONS.md). It needs a separate workshop project and Python environment. Keep its private outputs outside the kit. The normal description workflow below has no fitting dependencies.

## Make a person

1. **Settle who it is.** Age, build, clothes, and at least three things that set them apart from the people already in `humans/`. If the user's references disagree, ask which one rules what. If they want a real person or a known character, take the type (long nose, moustache, lined face) and make someone new. Done when the file's first lines describe them.

   If the user asks for a turnaround first, use `$ue5-portrait` when installed. If they already have approved drawings, start there. Describe the fictional character in the person file and leave source photos and paths out.

2. **Start the file: `human.py new`.** Pick the preset nearest in bone structure and descent; hair, beard and skin all change later. `people/meta/` holds six finished people to learn from.

3. **Make the face somebody else's.** Everybody who starts from a preset has its face until you change it, and `mix` with one or two other presets changes it most; then set 5 or more parts by 1 to 3 mm, and `uneven`. The top of `scripts/unreal/meta_looks.py` says what `face`, `skin`, `eyes`, `hair` and `body` take. For somebody past fifty: `wrinkles=1`, a mix of Walter, Bruce or Lani, `jowls`, `lids`, and `white` hair.

   On the open route the pictures shape the face by themselves: see "Make them look like pictures" in [OPEN.md](OPEN.md). A MetaHuman is fitted by eye. With approved sheets, use the bald front and profile to choose the preset and mix. Compare eye spacing, cheek width, nose projection and chin from those same angles when tuning the face. Use the barefoot sculpt sheet for build and the dressed sheet for hair and clothing. Keep the portrait's proportions and render realistic skin and hair in Unreal. Sheet measurements in pixels do not give millimetres without a known scale.

4. **Dress them.** Clothes are the names in `SHIRTS`, `TROUSERS` and `SHOES` at the top of `scripts/engine/person.py`, with `shirt_colour`, `trousers_colour` and `mud`. Accessories are the names in `WARDROBE` in `scripts/engine/accessories.py`. A hat goes only over the hairstyles in its `hair` list. The names that end in `_skirt` go in the place of trousers: `pencil_skirt`, `straight_skirt`, `skater_skirt`, `midi_skirt`, `ruffled_skirt`, `tiered_skirt`. The kit makes them round the body, so there is no maker to credit; the shirt is tucked in, and in the same colour the two are a dress. `lace = True` makes the ruffles of the last two lace, in `trim_colour`. `None` leaves a garment off; a wrong name or value is refused with what is allowed.

5. **Build: `human.py check`.** Before the first one, tell the user that a browser may open for them to sign in to Epic. A first build takes several minutes; later ones redo only what changed, and new hair or clothes need no rigging. Done when every line says PASS.

6. **Import: `human.py import`.** Close the project in the editor first. If it stops because the project lacks plugins or renderer settings, show the user the list and ask before you run `init --project-settings`, which changes their project and keeps copies of both files.

7. **Look for yourself.** Open every still and step through the clips, the whole person each time, front, side and back. Go through [REVIEW.md](REVIEW.md). Look up each fault in [LESSONS.md](LESSONS.md): most have a known cure. Fix, repeat.

   For a sheet-based character, compare Unreal stills with the approved drawings at matching angles and scale. Check the silhouette and facial proportions before changing paint or hair. Adjust the person file, repeat steps 5 to 7 and report any differences the available settings cannot reproduce.

8. **Have it reviewed** by an agent that did not build it, in a fresh context. Give it REVIEW.md, the pictures and clips, the person file's first lines and anything the user decided. Give it no earlier findings, scores or hopes. Check each fault it reports against the picture before you act. If you cannot start another agent, go through REVIEW.md once more, back to front, and tell the user that nobody independent has looked. Stop when a review finds nothing you can confirm, or after three rounds.

9. **Show the user** the stills and the walking and running clips, the triangle count, what is still weak and what you did not test. Point to `CREDITS.md`: CC BY makers have to be named wherever the character ships.

## Change a person

Edit their file, then steps 5 to 9. When the user has approved a look, copy the person file before you change it and lay the new pictures beside the old: an approved look outranks any measurement or reviewer. For a second outfit, copy the file under a new name.

## Layers

In Unreal the person is one blueprint, `/Game/Humans/<who>/BP_<who>`, and body, hair, clothes and each accessory are parts of it that can be shown, hidden or swapped alone; at `light` the clothes stay on, because the skin under them is gone. With `shirt`, `trousers` and `shoes` all `None` the body stands in plain underwear.

## Limits

Say these before the user finds them; OPEN.md has those of the open route. A MetaHuman's face is rigged, but this kit makes no expressions or lip sync for it yet, and hair does not swing: long ends stand off the back when somebody leans forward. No sleeveless tops, scarves, belts, watches or backpacks: there is no free one good enough. Judge a MetaHuman in play: in the editor, without play, head and neck do not follow the body. MetaHumans come under Epic's terms: the finished files belong in the user's game, not in a public repository; the person file may be shared.
