# The open route

For people who may not be MetaHumans: the user has no Epic account, or wants files that are free of Epic's MetaHuman terms. The head is ICT-FaceKit's (MIT) with real eyes, teeth and 53 expressions; its skin is copied from a head on Sketchfab or from one of MakeHuman's; the hair is grown strand by strand; the body is MakeHuman's, dressed by this kit and standing like Unreal's mannequin. `init --route open` makes it the project's route. `people/open/` holds finished people to learn from.

The commands, and steps 5 to 9, are those of [SKILL.md](SKILL.md). No sign-in is needed, and the first build fetches the head (130 MB, once per computer).

## Make a person

1. **Settle who it is,** as in SKILL.md.

2. **Choose the skin, and start the file.** Either
   - `human.py new <who> --skin <name>`: one of MakeHuman's 18, by age, descent and sex. Always there, nothing to credit; softer than a good scan from very close. The old Asian man's and the old Caucasian woman's are ruddy: `red` below 0 in `complexion` cools them. Or
   - `human.py new <who> <Sketchfab address>`: only the skin of that head is used, so its hair and eyes do not matter much. Search `https://api.sketchfab.com/v3/search?type=models&downloadable=true&license=by&q=realistic+head` (no token needed). Take an adult with a closed mouth, even light and a face at least 1500 pixels wide in the texture, best bald or with the hair off the face, with a colour picture. Any licence but CC BY and CC0 is refused; read the description too, some forbid there what the licence field allows. Never a real person's scan or likeness, never game rips.

   Downloading needs the user's own Sketchfab token in a file outside any repo (`init --token-file`), or they download the glTF by hand and you pass `--zip`. Never print the token.

3. **Mark it, if `new` says "needed".** A head with eyeballs of its own needs no marks. One whose eyes are painted on (a whole standing figure, not a bust) does: open `marks_front.jpg` and `marks_left.jpg`, where lines are 100 pixels apart, and add `marks` as in `people/open/mila.py`: `turn` until the face looks straight ahead and the eyes are level, then `eyes`, the two pupils; then `hairy` and `waste`, rules for what is hair and cloth. Run `new <who>` again after each edit. Done when `marks_hair.jpg` shows all hair red and all cloth blue, and no skin.

4. **Make the face somebody's own.** Try a few `seed`s: each is another face under the same skin, so one skin makes many people. Then move 3 or more parts by 1 to 3 mm. Keep `own` at .5 or less, so that nobody keeps the source's face. `body` is in MakeHuman's sliders, 0 to 1: `gender`, `age`, `muscle`, `weight`, `height`, `proportions`, `race`; `like_body` says how much the face follows them. Everybody stands about 1.80 m tall: scale the character in Unreal for somebody shorter.

5. **Give them hair.** `style`, `beard` and `brows` are named at the top of `scripts/engine/hair.py`; `melanin`, `redness` and `white` set the colour, `length`, `volume` and `recede` the cut.

6. **Dress them,** as in SKILL.md, with the same clothes. On this route they also wear
   - `socks = .20` and `socks_colour`: how high they reach, in metres. They are painted on, like the underwear, so no shoe lets them through.
   - `bows = ("back", "front", "hair")`, any of them: the first two are tied at a skirt's waist, the last sits at the back of the head.
   - `headdress = True`: a band from ear to ear with lace that stands up from it.

Then `check` and `import`. The import adds a clip of the face, which blinks, looks aside, smiles and speaks.

## Make them look like pictures

For a character who exists as drawings or renders, such as sheets from `$ue5-portrait`. The rule about real people stays: never from photographs of somebody real who has not agreed to it.

Put the pictures in `humans/pictures/`, which stays out of git, and name them in the person's file in place of the face:

```python
skin = "middleage_asian_female"    # pores and lines come from here, shape and colour from the pictures
pictures = dict(front="pictures/ada_front.png", three="pictures/ada_three.png", side="pictures/ada_side.png", body="pictures/ada_body.png", body_side="pictures/ada_body_side.png")
```

| Picture | What it gives | What it has to be |
|---|---|---|
| `front` | the face, the colour of skin and lips | looking into the camera, mouth closed, even light, 250 pixels or more from forehead to chin |
| `three` | cheeks and nose in depth | about 45 degrees aside, either way |
| `side` | the profile | exactly from the side, on a plain ground, nothing before the face |
| `body` | weight and the girth of chest, waist, hips, thighs and calves | whole, from the front, plain ground, legs apart, arms held off, tight clothes: loose ones count as body |
| `body_side` | how deep chest, waist and hips are | the same from the side |

`front` alone is enough, and so is `body` alone. Each more picture brings the face nearer. One picture shows one view: cut a wide sheet apart. The first time, `check` fetches MediaPipe, which finds the face (about 300 MB); the pictures never leave the computer.

- Leave out `seed`, `own`, `like_body` and `uneven`. The lengths in millimetres still work, on top of the pictures: `ears=2`.
- Choose `skin`, `hair` and the colour of the `eyes` yourself, by the pictures. `complexion = dict(makeup=0)` leaves out the colour of lips, cheeks and lids.
- `check` ends with `likeness` and writes `<who>_beside.jpg`: the picture, the head still bald, and both over one another with the points found on each. `import` does the same in Unreal, with hair and light, as `unreal_beside.jpg`. **Look at both:** the number knows the features, not the ears, the hair or the skin.
- Not from pictures: ears, hair, how tall they are and how long their limbs are. Everybody stands on the mannequin's bones.

## The face in Unreal

The mesh of `BP_<who>` carries 53 morph targets with ARKit's names, left and right apart (`eyeBlink_L`, `jawOpen`, `mouthSmile_R` ...). Whatever drives such names, such as Live Link Face, can drive them; the kit itself brings no lip sync.

## Limits

Close up a MetaHuman still looks better. At `light` the hair is made of cards, which look right from about 3 metres: nearer, long hair ends in a hard edge. Hair does not swing. No glasses, hats or bags on this route yet, and no sleeveless tops. Skirts go with the legs by their bones: they do not blow, and somebody who sits down in a wide one holds its hem out in front. Before Unreal 5.9 the clothes come in one mesh with the body, as slots that can be hidden.
