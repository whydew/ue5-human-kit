---
name: ue5-portrait
disable-model-invocation: true
description: "Draw character turnarounds from uploads or a description, check the sheets and prepare MetaHuman makeup maps."
---

# UE5-Portrait

Use the latest available Codex model with built-in ImageGen by default. Follow the imagegen skill when available. If ImageGen is unavailable, give the user the adapted prompts and filenames or check supplied sheets.

## Choose the reference

- **Invent from a description.** With a text brief alone, design a new person. Choose a consistent build, face and outfit for unspecified details. Draw the head first, then use it and the brief for the primary body sheet. Use those two drawings as the references for all later edits and comparisons. Skip requests for photos. If the user asks to invent while providing style examples, use them only for style and leave them untouched.
- **Design from uploads.** Capture what gives the person their look, such as a long face, heavy brows, an athletic build and a particular haircut. For a likeness, match the jaw taper, eye spacing, nose profile and other distinctive features. For an original design, use the uploads as broad visual cues. Follow the user's brief where it overrides the examples.

In both modes, compare the first portrait with the brief. For a likeness, compare it with the supplied views and correct differences before continuing. Once the design is settled, use that drawing as the sole face reference for every angle, outfit, map and Unreal comparison. Use clothing and body crops for later references. Keep the rendering in Unreal photoreal even when the drawing has visible pencil strokes.

## Prepare uploads (skip for text alone)

Inspect every upload. Ask for missing photos or ambiguous character groupings. Use project labels, defaulting to Character for one unnamed subject. Keep characters separate. List each distinct outfit per character in upload order and group repeated views of the same outfit together. Count visible changes in garments, layering, colors or accessories. Ignore differences caused by lighting or pose.

Give ImageGen the actual images. Inspect local images before passing their paths. Generate each character separately. If generation or verification fails, report what remains.

## Lock the turnaround angles

Include these exact camera-relative yaw angles in every generation and edit prompt, including alternate outfits, bald variants and sculpt sheets. Front faces the camera at 0°, three-quarter turns 45°, either side is a true 90° profile, and back faces directly away at 180°. Keep pitch and roll at 0° with a level orthographic camera. Turn the head, shoulders and pelvis together. Keep the gaze along the nose. Correct any off-axis pose in the input. Every angled and profile view of every character turns to the right of the picture.

## Draw for measuring

These drawings are measured by scripts that build the 3D character, so what looks like a small slip becomes a wrong face or body. Put these rules in every generation and edit prompt.

- **One picture for each view.** First make the wide sheet, which keeps the views consistent. Then redraw each of its views alone, with the approved sheet as the reference, at the largest size imagegen offers. Heads are square, chin and crown filling three quarters of the height. Figures are upright, crown to feet filling nine tenths. The two sheets named below plus their bald edits give `portrait-{front,three,side}.png`, `portrait-bald-{front,three,side}.png`, `body-{front,three,side,back}.png` and `body-bald-{front,three,side,back}.png`. Scale is equal across the views of a set.
- **Flat light.** The same brightness on both cheeks and on the neck. Leave out cast shadows under the jaw, hair, nose, arms and feet, and highlights on skin and hair. Skin color is copied from these pictures.
- **Level camera.** The front view shows neither the underside of the chin nor the top of the head.
- **Arms clear.** Straight arms 20 to 30° out from the body, with paper visible from armpit to fingertips in front and back views, so that waist, hips and the sides of the clothes show. When moving an arm in a finished drawing, keep the body it used to cover as full as in the approved sheet, above all the front of the thighs in side view.
- **Paper nobody wears.** Plain and even to the edges, with no floor line or vignette. Ivory by default. For an outfit with white, cream or pale cloth use light blue throughout that sheet, because pale cloth on ivory has no measurable outline.

## Illustrate the head

For uploads, choose the clearest front, angled and available profile views. For text alone, describe the new face in the prompt.

Adapt this prompt to visible details. Specify the intended age, complexion, hair, build and defining features. Preserve distinctive marks when matching a person. Avoid guessing ethnicity or inventing character traits.

> Illustrate the subject from the brief. Match the supplied face when a likeness is requested. Use style examples only for style. Wide 2:1 horizontal fine pencil and soft gouache character model sheet on plain ivory paper. Three equally sized head and neck portraits in one row of the same person. Left faces the camera at exactly 0°, center turns exactly 45°, right faces right in exact 90° profile. Use a level orthographic camera with zero head tilt. Level heads, aligned eyes, flat shadowless light, relaxed closed mouth, gaze along the nose. Show the full crown through neckline. Precise drawn contours, delicate natural color, minimal shading and realistic proportions. Keep the new features and coloring consistent across views. No scenery, props, labels, graphics or beauty retouching.

For anyone whose hair shows, add two close-ups from the finished portrait: `hair-back.png` (back of the head, parting, ties and clips to the ends) and `hair-line.png` (forehead and temple from the front angle, single strands at the roots visible). Mark what no reference shows as inferred.

## Illustrate the full body

In upload mode, if only close-ups are available, ask for body views. When photos are available, use the clearest upright full-length view to estimate shoulder, waist and hip widths, torso and leg lengths, and thigh-to-calf taper. Check depth against side and rear views. Allow for foreshortening and compression in seated or crouched poses. For mirrored photos, use a consistent anatomical side for asymmetrical marks and flag uncertain placement.

Make one four-view sheet per outfit. Start with the user-selected primary outfit or the best documented one. Tell imagegen which reference controls the face (approved portrait), proportions and clothing. Check the primary silhouette against the brief and any standing views before using it for other outfits.

For each additional outfit, edit a copy of the verified primary sheet using the outfit brief or photos. Preserve the face, build, pose, scale and framing across all four views. Match garment fit, layers, colors, patterns, footwear and accessories. Keep unseen details simple and note what was inferred.

> Draw the same character four times on a wide ivory sheet in the portrait's fine pencil and soft gouache style. Arrange exact 0° front, 45° three-quarter, 90° side and 180° back views in one row. Align head, shoulders and pelvis at each angle without twisting or tilting. Show crown through feet with clear margins, equal scale and a shared baseline. Use a level orthographic camera, flat shadowless light, relaxed neutral stance, feet hip-width apart and straight arms held 20 to 30° away from the torso with clear paper between. Match the individual silhouette, proportions, musculature, complexion, hair and markings. Keep the selected outfit and anatomy consistent in all views. Omit scenery, props, labels and borders.

## Create bald variants

For each character, use imagegen to edit the finished sheets separately. Keep the standard sheets intact.

- Use the three-view portrait to make `<Name>/portrait-bald.png`.
- Use the four-view primary outfit sheet to make `<Name>/body-bald.png`. Supply the bald portrait as a facial reference. Keep all four figures visible from crown to feet. For any other outfit whose collar, shoulders, back or chest the hair covers in some view, also make `<Name>/outfits/<nn>-bald.png`. Other outfits need bald variants only when requested.

Remove scalp hair, stubble, hair accessories, headwear and headphones from every angle. Draw the exposed scalp, ears and neck consistently across both sheets. Preserve eyebrows, lashes, facial hair, makeup, earrings and markings. Match the original face, build, clothing, pose, framing and illustration style.

## Create the sculpting reference

For each character, edit the verified `body-bald.png` directly with imagegen and save a separate `<Name>/body-bald-sculpt.png`. Keep the original intact. Use the approved body views to check the underlying build. Retain the four aligned poses, face, markings and pencil and gouache style. Remove footwear, jewelry and accessories. Show the entire scalp through bare feet.

For adults, use plain opaque high-cut briefs with slim sides and separate opaque, strapless, backless adhesive cups where needed. Keep intimate areas covered in every view and leave the shoulder blades, spine and waist visible. For minors or uncertain ages, use a fitted athletic shirt and shorts.

## Bake the MetaHuman face maps

For each character, create `<Name>/face/`. Export a 4096 x 4096 UV layout from the target head skin in Blender (UV Editor > UV > Export UV Layout). Use it locally for registration. If the mesh or matching atlas is missing, deliver the sheets, report the maps as pending. Use the approved portrait for color and placement. Keep the wireframe out of the finished textures.

- Use imagegen with the matching flattened skin atlas and portrait for `face-albedo.png`. Preserve the UV islands and remove lighting, makeup, hair and accessories. Report upscaling and inferred details.
- Bake separate linear grayscale coverage maps named `mask-brows.png`, `mask-eyeliner.png`, `mask-eyeshadow.png`, `mask-lips.png`, `mask-blush.png` and `mask-marks.png`. Leave absent features black. Project the individual brow contours from the portrait and keep them independently switchable for characters with groomed brows. Follow the mesh eyelid and lip edges.
- Combine the tinted masks into `face-makeup.png` with straight alpha over transparent space. Record layer order, tints, strengths and import settings in `README.md`. Explain how to blend over the existing skin. Check target material channel packing before claiming direct compatibility.

## Check the face masks before handoff

Reopen all eight 4096 x 4096 maps. Check channels, coverage and stray pixels at the borders. Rebuild the overlay from the saved masks using the documented order, sRGB tints converted to linear color and layer strengths. Compare alpha and the result over the same skin at full size and reduced resolution. Resolve visible differences or fringes.

Render a straight 0° front view and an angled view with eyes, brows and lashes visible as `fit-check.png`. Compare enlarged eye and mouth crops with the portrait and inspect the flat masks alongside them. Use each character's own landmarks and makeup.

- Trace the liner along the upper lash margin. Check for exposed skin, doubled strokes across lid folds, inner taper and a continuous sweep through the outer corner. Check shadow falloff below the wing. Toggle the liner off and document any shadow dependency.
- Inspect brows at low mask thresholds for stray islands and bridges across intentional gaps. Preserve asymmetry and feather the edges.
- Follow the lip border around both corners and the lower outer curves. Check for pale rims or spill. Check blush and freckles for abrupt cutoffs, repeated dots and unnatural bands.
- After edits, rebuild the overlay and regenerate the views and crops. Identify any proxy head and preview-only features. A UV-matched proxy verifies placement only. Reserve final likeness, color, groom overlap, blinking and open-mouth checks for the fitted head in Unreal. If no matching mesh is available, report incomplete verification.

## Verify and deliver

Follow [checker setup](CHECK.md). Run the sheet check on every character folder. It measures turn, tilt, facing, size, light, scale, arms and paper, holds each single view against its wide sheet for the same face, build, hips, glutes and thigh depth, and exits 1 while anything needs fixing:

```sh
python "<skill>/scripts/sheets.py" "<folder>/<Name>" --model "<path>/face_landmarker.task"
```

Redraw what it marks FIX and run it again. If a view still fails after two redraws, keep the best one and tell the user which check it fails. Review every eye warning manually. If unavailable, check by eye and report incomplete verification. Beards, hats and glasses can mislead its tilt reading, so judge those by eye.

Check each view independently before using it for another sheet or fitting. In front view, check the facial midline and equal perspective on both sides. In profile, check that the far eye is hidden and the shoulders and hips align in depth. From behind, check that the head and spine face directly away with no cheek turned toward the camera. Preserve natural asymmetry. Reject even slight rotation, tilt or twist and regenerate the affected sheet. For 3D renders, verify the relative transforms. For illustrations, report the sheet check's numbers as estimates.

Create a fresh folder at the requested destination or under `maintenance/<date>/ue5-portraits/`. Save `<Name>/portrait.png` and the primary outfit as `<Name>/body.png`, with the single views and hair close-ups beside them. Save additional outfits in upload order as `<Name>/outfits/02.png`, `03.png` and so on. Omit the outfits folder for a single outfit. Never create masked copies.

Reopen every saved PNG. Require the bald portrait, clothed bald body and sculpting sheet for each character. Compare all three bald head views and all four views of each bald body sheet with their matching originals. Check the sculpt against the approved primary silhouette for shoulder and hip width, waist shape, rear projection in profile and fullness through the upper thighs. Account for shoe height and garment thickness. Verify opaque coverage and flag inferred anatomy. Check for stray hair, obscured scalps, cropped figures and changes to identity or proportions. Check each character against the outfit list for missing or duplicate sheets. Compare the three head views and all four views of every outfit with the approved design. Check consistency, angles, anatomy, scale, clothing and markings, including left and right placement. Regenerate and recheck any failed sheet. Verify the complete package. For a UE5 build, pass the approved sheets and a short description of the subject to ue5-human. Include the defining face and body features, colors, selected outfit and any inferred details. The agent can start the build from the drawings while maps await the target mesh. The builder does not load the PNGs or apply makeup automatically. Changing a drawing later means fitting that character again.

## Deliver both modes

Show the portrait, all three bald variants and every outfit sheet in chat, caption each outfit with its filename and a short description, show the face fit check, link the texture folder and character folder and note inferred details.
