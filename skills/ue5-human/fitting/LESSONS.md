# Lessons from fitting MetaHumans to drawings

Worked out in Unreal on six characters, with the scripts this workshop was cut from. Paths are those of a workspace made by `fit.py`: garments and hair of a character are in `outfits.py` and `hairstyles.py`, stance in `posture.json`, head shape in `heads/<who>.json`, everything else about them in `roster/<who>.py`. A script that tests for a name is a fault to repair.

## Order of work

Finish one character in one outfit to the user's approval before starting a second. Five were once built side by side, and each fault then had to be found and cured five times.

1. **Drawings.** `prepare` must end with 0 to fix, or the user accepts what is left. Fitting to a faulty drawing costs more than redrawing it.
2. **Face.** Accept at 2 mm or less in the front view; 1.2 to 1.7 is usual.
3. **Body.** The shape comes from the barefoot sculpting sheet, where nothing hides the outline; check that `refs/sculpt/<who>_body.png` is there, because `bodyfit.py` falls back to the dressed sheet in silence. Accept when `hd/sil2.py` shows the outline within 1 cm. The dressed sheets decide only the clothes' outline and the shoes' height.
4. **Head shape.** `likeness3.py`, `heads3.py` and `profile3.py` add to `heads/<who>.json`: run each once for each new set of portraits.
5. **Skin.** Start from one even colour. Try the supplied makeup maps in Unreal first, and paint from the drawings only what they do not give.
6. **Hair.** Take the nearest style and change its guides. Accept hairline, silhouette and colour from front, side and back.
7. **Clothes,** after `fitbody.py` has fitted the standing body to outfit 01.
8. **Photograph and review.** `final.py` takes the pictures, `review/make.py` pairs them with the drawings. Two review rounds, then the user sees the pairs and decides. Fix the largest measured difference first.

Steps 2 to 4 are measured, so finish them by number and spend reviewers on 5 to 7.

## Faults met and their causes

- **Waxy skin, missing hair, or a picture that did not change.** Look for grooms left standing in the scene, an old picture file, or textures not yet loaded. Compare the file time with `DONE` in `live.txt` before judging any picture.
- **Blurred grey-blue makeup.** Creator's stock makeup was baked under the projected paint. Clear it before the first bake.
- **White band at the neck.** The portrait's collar was measured as skin. `collar` in the roster file sets where skin ends.
- **Doubled prints and tattoos.** Two drawings were averaged. Take each place from the one drawing that sees it best, and set `mirror` to False for one-sided marks.
- **Dark cloth drifting in colour from round to round.** Damp the correction, as `tone()` in `wardrobe.py` does.
- **Loose lashes.** Library lashes stay where the unshaped lids were. `lashes.py` grows them on the reshaped lids.
- **Wrong back or hips.** Long hair and arms hid the outline. Fit to the sculpting sheet, and read the hips' sides from the three-quarter figure.
- **Tilted front portraits.** The five were drawn 3 to 16° off level, and their three-quarter views at 30 to 40°. The fit solves the camera for each drawing, so render from `views_<who>.json`.
- **Rigging fails.** Epic's server refuses now and then. The build step retries.
- **Unreal dies.** Another program was on the graphics card, or several pictures with dense hair rendered at once. Take one picture at a time and keep other programs off the card. Run at most two paint jobs together, about 5 GB each.

- **Garments sewn side by side (`ONLY=top` and so on) do not fit each other yet.** Tights cover the shoes and show at the hips. Run `wardrobe.py . <who> look <nn>` after sewing and before the FBX export: it tucks the tights into the shoes and under the skirt.
- **Ears and crown too high from the front, but right from the side.** Look at the front pitch in `views_<who>.json` before touching the head: a solved pitch of 13 degrees looked down on her and also made the face broad. Setting it to 4 cured it.
- **A script stops for a missing file.** Order that works: `lm.py` before the solve; an empty `cloth/<who>_under.txt` before the dump; `seg_fix.py` after `ward_seg.py`; `hd/masks.py` before the groom; `iris.py` before dressing.
- **Hair shooting out at the ears.** The strands start on sockets inside the head. `outer()` in `groom.py` removes most of them, not all: this is still open.

## Checks before anyone sees her

Every fault the user points out by hand becomes a check here, so that nobody has to point it out twice. This holds for every character.

- **Run the checks** after each shape change and before showing a picture, starting a photo run or asking for a review: `python checks.py . <who>` in the workspace, after the shape dump and `hd/sil2.py`. Fix a `FAIL` first. If one has to stay, say so with the picture.
- **When a fault is marked, add its check in the same task as the fix.** Name the fault, measure it, and set the limit so that the check fails on the marked version and passes on the corrected one. Keep a copy of the marked version until both are proven. A check that passes the marked version is no check: change what it measures, not only its limit.
- **Measure the finished mesh or the Unreal render, never the preview.** A preview once showed a round hip that the real mesh did not have.
- **Write a check for any body.** Take heights as shares of the crotch height and compare with the drawing or with Creator's untouched mesh, never with one character's numbers. Run it on every finished character too: where a check first fails on one the user accepted, look before changing the limit.
- **If a fault cannot be measured yet, put it under "By eye"** and look for it in every view.

Measured by `checks.py`:

| Check | Finds | Usual cause |
|---|---|---|
| hollow at the outside of the seat | sides that fall away instead of one round curve to the hip | surface looked up before the hips were narrowed; hollow copied into the target |
| flat pad between the thighs | ledge on the inner back thigh under the seat | seat surface carried on to the middle below the fold |
| ankle changed from the base | thick, turned or lumpy ankles | corrections fitted to trousers, or a table copied from another character |
| outline from front, back, side | legs, waist or chest off the bald body sheet | height tables in `posture.json` |
| corner of the shoulder | round, sloping shoulders; the outer third of the upper outline too low | `cap` in `posture.json`: lift by distance from the middle |
| strips or patches of colour on arms, legs | limbs that look painted twice, a flat patch where a hand hid the leg | each drawing is shaded towards its own edge, so a join carries both; `evened()` in `wardrobe.py` |
| head width from the front, by height | pinched temples, crown too wide, narrow cheeks | outline of the bald portrait not compared above the eyes; `head_wide` in the roster, `headwide.py` |
| width of the nose across the wings | a pinched nose that profile work never shows | only the profile was fitted; roster `nose_wide`, `nosewide.py`. The measure reads small: 7 % here was 20 % to the eye |
| height of the ears from the front | ears too high or low although they fit the side sheet | `ear_move` in the roster, `earmove.py`; move the second list of `ear_paint`, the hairline and the sweep's `ear` along |
| muscle definition kept from the drawings | airbrushed legs and arms: knees, quads and calves gone | the whole limb was evened; even only the joins and the filled patches, keep what a drawing shows squarely |
| hue of neck and shoulders against the chest | yellow or red shoulder tops | light measured beside a coloured shirt and divided out; on the neck only its brightness may vary |
| smudges on the hips, per outfit | clouds and hard edges on plain shorts or trousers | that garment lacks `bland`, `calm`, `calmside` in `outfits.py` |

The paint checks read `tex/` and `ward/`; run them again after the last colour pass. `python checks.py . <who> <folder>` reads another set of textures, such as the marked version. A printed pattern can fail the hip check: look at it, then say so.

By eye, in every view:

- Seat fold: lowest under the middle of each side, rising towards the hip and the middle, as drawn.
- Chest: as full and as high as drawn; a top spans the middle instead of dipping in.
- Skin: no bands, stains or cloth colour on chest, neck, inner arms and inner thighs.
- Tops: no paint of another part on the sleeves near the armpit; edges and second colours even.
- Waistbands: the pattern runs on round the hips.
- Jaw: from the side one soft edge from ear to chin, as drawn. Two or three lines mean Creator's jaw turning under in two steps (`jawline.py`), or the drawn jaw shadow painted beside the real edge (cleared in `facepaint.py` where roster `jawline` is set).
- Black dots along lines in a texture preview are unfilled seam pixels; the finished texture must have none.
- Patterned cloth: stripes run on unbroken across the front, the sides and the sleeves; no plain or smeared patch at a side seam or on a covered shoulder.
- An off-the-shoulder neckline is one line across the trunk and round the sleeve, without a cap or step on the arm.
- Cuffs flat, no holes or loose tips on straps, no light line of the top's hem on the trousers.
- Face: front and side equally lit; no double nostril, double chin, jowls, or jaw corner too far back; make-up on its features; hair above the ear.
- In movement: no tears between the thighs, no lip or dent on the front of a seated thigh.

## Lessons from the review rounds

Proven on Unreal renders. Apply them before the first review.

**Shape and placement**
- **Measure before moving a feature.** Compare brow, eye, nose, mouth and chin heights with `lm.py`, once as shares of eye distance and once as absolute heights in the paired picture. Right shares at the wrong height mean that the whole head sits wrong, so move the head and leave the features alone.
- **Portrait and full-length sheets can place the head differently.** `HEADS` (size) and `LOW` (height) in `final.py` apply only to dressed pictures. When the face moves down, move the hairline up on the skull by the same amount so that it stays put in the picture, and refit the headphones or hat.
- **Read side views to the near leg and near buttock line.** The far one drawn behind it adds false depth.
- **`profile3.py` modes add up.** `jaw`, `eyes` and `spot` each append to `heads/<who>.json`. Back that file and `ward/posed_<who>_face_v.bin` up together before a run.

**Face paint**
- **Pin chin and jaw paint to the real edge.** The landmark finder puts it too high (`edge_fix`). Give the underside an even shadow of its own (`JAW`).
- **Do not project the drawn shading of nose wings, nostrils and ears.** It lands beside the real form and doubles it. Take the colour from the drawing and the shade from the mesh (`NOSE`, `EARS`).
- **A pale ring at a crease or lip edge is paint, not shape.** Dividing by the light measured in a crease brightens it. Use the light of the open skin beside it. Look at the flat texture before changing the mesh.
- **Hairline paint and hair roots must use the same ear and eye points,** or a tinted band shows at the temple.

**Hair**
- **Keep tied hair on the skull** (`lie`, low `rise`). Hair lifted on a ball round the head looks puffy.
- **Scale and move a dressed hairstyle with the head** (`ward/<who>_head.json`), or the parting opens.
- **Guides rooted forward of the ear run across it.** Keep `earfree` below 0.

**Clothes and pictures**
- **One hue per cloth in `tone()`.** Free colour correction leaves stains.
- **Jagged fold lines are drawings that disagree between views.** Soften that band with `melt` in `outfits.py`.
- **Paint the face before taking the dressed pictures.** Otherwise they show the old face.
- **Order after a change of shape:** dump the shape, clothes, hair and props, tone, face paint, dressed pictures, portraits. One full run takes about 25 minutes.

**Movement**

Do this test before the last review, in every outfit. `moves.py` poses her (stride, squat, sumo, arms up, reach, twist, bend) and photographs each pose from two sides. Look closely between the thighs, at the armpits and at every hem.

- **Fit legs, ankles and feet to the barefoot sheet.** Flared trousers hide them. When measuring an ankle, leave out the shading drawn beside it: counted in, it makes the ankle about 1 cm too wide. Straighten the back of the heel with `heel` in `posture.json`.
- **Thighs that dome up when she sits** follow the thigh bone too rigidly. Tie the front of the thigh about 10% to the pelvis (`quad` in `posture.json`), in body and cloth alike.
- **Cut trousers and shorts apart per leg up to the crotch.** Where the thighs touch, one surface otherwise fuses into a web that tears when the legs part.
- **Colour the inner thighs of the cloth evenly.** The drawings only have shadow there, and it shows as a stain when the legs part. Limit this to surfaces that face straight inward or down. Any wider and it wipes the seam and the fold under the seat off the back view.
- **Cut short sleeves with one flat plane in the standing pose, at the drawn hem (`cuff`).** The plane must pass a few centimetres below the armpit, or the tube is open when the arm goes up. A different line underneath hangs as a lobe at the back.
- **Hide the skin under the cloth wherever the thighs press together,** right down to the hem. It otherwise comes through beside the inner hem.
- **A lip at the hem of tight shorts is a crease of the skin copied by the cloth.** `span()` in `wardrobe.py` carries the cloth straight over it at the side and keeps the fold behind. It runs for every garment with a `hemline`.
- **Check every fix from all four sides, standing, before the pose test.** Two repairs for movement spoiled the standing back view.
- **Shoes are one mesh per foot, and hair ties belong to the hair.** Tied to the body as one piece, they stay behind.

**Reviews**
- **Use two fresh reviewers each round,** and hand them the user's rulings in writing. When a ruling changes what is scored, say so beside the new scores.
- **Sheets contradict themselves** (braids that hang behind in one view only). Ask the user which view rules.
- **Dark scraps at the armpit have two causes.** Either skin hidden under the shirt is missing through the sleeve opening, or the shirt itself is open under the arm. Draw the cloth's wrong side in red offline to tell which.
- An arm that pinches in below the sleeve is a body fault, not a cloth fault. Compare its depth with the side drawing row by row and fill it with `armf` in `posture.json`, then measure her shape again and cut the clothes anew.
- **Hair must take the light.** Self-glowing hair reads as matt rope. Give the character an entry in `LIGHT` (`wig.py`): a small `Shine`, some `Fill`, and shadows on. Lashes go in their own group without shadows, or they turn into a black blot.
- **White or grey hair tips are light shining through the strands.** Keep `Back` (the hair material's backlit input) at 0. Turning down the lamps' shine does nothing.
- **Skin in shadow turns red-black without fill light.** `studio.py` has four lamps without shadows (`AMBIENT`). A sky light had no effect in this set-up. A step must call `EE = studio()` to rebuild the stage after a change.
- **Build half-up hair as one shell** (`sweep` in `hairstyles.py`, run by `sweep.py`): a smooth sheet to the tie, then a curtain that parts at the shoulder. Patching single guides left a notch in the crown three times.
- **Cloth detail is a table, not a drawing.** `fold`, `stitch`, `seam`, `tuck` and `plain` in `outfits.py` give folds, hems and clean leg outlines. The offline preview shows them in a minute.
- **Curled trouser hems came from the shoes,** which cut the drawn hem row in two. Extend the leg outline from above the shoe.
- **Bent wrists came from the trunk table** in `final.py`, which also moved the hands. Corrections for the trunk must leave out everything beside the hips.
- Judge hair in groom.py's own preview (about a minute) before a full run. Compare where the lengths hang in profile first: a front lock marked `front` slides down the chest.
- **Hard-edged pale patches in a crease (nostril wings, ear folds) are missing coverage, not weak shading.** Where no portrait view sees the skin, `facepaint.py` falls back to plain colour and loses the shade. Look at `tex/<who>_face_pure.png` first; making the shade stronger does nothing there.
- **A line painted on cloth must use the cloth's final points (`X["p"]`), not the drawing's (`X["s"]`).** Otherwise it zigzags. The same goes for any seam, fold or piping. `wardrobe.py` also smooths the shift from cloth to drawing before it samples the colours, which took the sawtooth out of every drawn fold.
- **Light through loose hair in profile means a thin band between two strand groups.** Spread the back group evenly in depth and give the tail more depth (`deep`); more strands alone do not close it.
- **Where loose hair ends up is decided by its group, not only by its path.** `front=True` on a group in `hairstyles.py` sends it before the shoulder whatever the `curtain` says. If the side drawing has it behind, set `front=False`.
- **Dotted black specks up at the brows are lashes that are too long.** `lashes.py` runs each curve on past its card. Keep the upper ones under about .9 cm and at least .02 cm thick at the root, or they break into dots.
- **A ragged collar in Unreal over a clean mesh is skin poking through.** Lift the collar band off the neck (`tee()` in `wardrobe.py`).
- **Hair that looks like matte ribbons with black gaps needs finer strands, not other colours.** Use about 130,000 strands at `thin=.62` and build the gloss into their colour with `sheen=(strength, narrowness, darkest percentile)` in `hairstyles.py`. Then set depth with `lively`, `top` and `lockv`. Check it with one portrait step before a full render.
- **An orange, stubbly stain at the temple or neck is hair, not paint.** Lone hairs thinner than a pixel and their shadows blend with the skin. Compare with the bare-head portrait first. Then drop `temple` and shorten `soft` in `hairstyles.py`.
- **Keep the scalp tint neutral** (`SCALP`). Unreal's light reddens it, and it shows through thin hair and partings.
- **Drawn braids and arms leave marks on the cloth beneath,** also as pale scribbles in its relief. `bland` blurs the sides back to plain cloth.
- **Plain, close-fitting cloth looks smeared when its folds are copied from the drawing.** Melt them away (`melt`, low `calm`) and draw the sewing instead: `piping` with `stitch` along the edges, `bandseam` for a band, `shade` beneath the chest, `bridge` to span the middle of the chest. Measure the colour before changing it, since smears make a right colour look wrong.
- **The gap drawn between the legs comes out as a pale speck below the seat.** `cleft()` in `wardrobe.py` paints the centre line on from the fold into the gap instead.
- **Give each outfit its own arm colour when sleeves change** (`ARMS_NN`). A correction made for a sleeved outfit turns bare forearms pale and pink.
- **Lines on bare chest or shoulder blades are the edges of drawing patches.** `tattoo.py` blends them out before it lays the tattoo.
- **Check that `profile3.py` really wrote `heads/<who>.json` before a long run.** A locked file fails with OSError 22, and the render then shows the old head.
- **An outline hides faults inside the face.** After every shape change run `hd/grid.py <who>` (bald portraits) and `hd/sil2.py <who>` (bald body sheet) and look at both grids. `grid.py` also marks and measures brows, eye corner, nostril crease, mouth corner and the full jaw line. Mark the drawn profile once by hand in the roster (`marks`); the landmark finder fails in full profile.
- **Read the jaw line off the portrait's shading, not its rim:** darkest ridge from under the lobe, round the corner, to the chin. A jaw can match the outline and still lack its corner. `profile3.py jawline` with `jaw_points` carries the whole edge there.
- **Never nudge an ear with `spot`.** The reach is smaller than the ear, so its middle moves and the rim stays: the hollow becomes a slot. Use `profile3.py ears` with matching points on rim, folds, hollow, notch and lobe.
- **Get picture-to-mesh scale from the camera** (`level` in `profile3.py`): portraits without hair are taken 7.5 degrees wide, those with hair 7. A guessed scale puts every correction off by up to 7%.
- **Head carried too far forward looks like a wrong view angle** in the three-quarter outline. Check the side view first. Change `fwd` in `posture.json` and keep the old value as `made`, or the head's shape tables are sampled in the wrong place.
- **Long wavy hair vanishes in the crumple cull.** `groom.py` prints how many strands it dropped; over about 5% is wrong. Raise the style's `bend`. A deep skull also needs a larger `skull`.
- **Take the body outline from the sculpting sheet,** and check it dressed against the closest-fitting outfit, not the loose one. Measure front, back and width every few centimetres, then correct the height tables in `posture.json`. Look for steps between neighbouring values: +.9 beside -1.1 gave a visible bump at the waist.
- **When a whole lower leg is off by the same amount, move it** (`shift` in `posture.json`). Do not reshape it.
- **The fold under the seat needs its own table** (`seat`): its line rises and fades towards the outside. Smoothing removes it, and a fold at one height all the way round shows as a band on the thigh.
- **Strappy and cropped garments** use `round` (edges by angle), `strap` (a path over the shoulder) and `hemline` in `outfits.py`. Lift straps from front and back separately, or they sink into the back.
- **Tattoos come straight from the bald outfit sheet** with `tattoo.py`. Run it after `facepaint.py`. A tattoo taken from the general skin texture was mirrored and had strap colour in it.
- **Hair made on the portrait head must be scaled for the full-length head.** `worn=True` in `hairstyles.py` writes a second groom, `<who>_tall`.
- **Bare skin over the ear in side view:** measure the lowest hair against the ear top. The cause was the upward bow in `sweep` (`over`), not the hairline. Lowering the hairline only tangles hair round the ear.
- **An armhole that tears when the arm lifts follows the wrong skin.** Weights read while the arm hangs come from the arm. `reweigh()` in `wardrobe.py` reads them again in the rest pose for every `round` top. Test with arms up.
- **A skin-coloured hole at the nape that stays put however the shirt is cut is the foot of the head's own mesh.** Unreal does not hide it under cloth. Stand the cloth off there (`tee()` does).
- **Pale specks on strongly coloured plain cloth are pencil marks in its texture.** On red they are invisible in the file but not in Unreal; `onehue=.05` on the garment removes them.
- **A collar's rib and seam are measured along the cloth from its edge, not straight down.** On a flat shoulder a straight drop puts the seam centimetres too far out.
- **Colour freshly cut cloth twice** (two tone passes), and never rebuild clothes while a tone pass is running.
- **Pale or golden strips down the temples and cheeks are the joins between drawings,** which are each lit differently. `facepaint.py` takes the broad colour from a slow mix of all views (`numb`) and only fine detail from the nearest one. If a strip is left, give the front view more say in that mix.
- **Measure the hair colour correction again whenever the hair light changes.** An old `hair/<who>_curve.json` turned fair hair green-white with dark blotches. Set the curve to a straight line, render once, then run `haircurve.py <who>`; trust it only when the likeness is above .9.
- **Fair hair that stays khaki has hit a brightness ceiling.** The strand colour is already 1 and the red cannot rise. Raise `Lit` and `Fill` in the roster's `light` together and lower the curve by the same factor, then correct the colour level by level against the drawing.
- **Drawn-back hair looks chopped when the waves start before the tie.** `comb` in `hairstyles.py` keeps it smooth and unwaved to the tie; `streaks` (width in cm, strength) lays light and dark along the strands the whole way back.
- **A tail that ends in a straight cut needs `point`** (outer locks shorter) and `fray`. Check it from behind against the hair-back sheet: length, taper, width at the shoulders.
- **Hair pressed under a hat is a copy** (`<who>_face_0.bin`). `groom.py` renews it; make the hat's hair again after every groom.
- **A dark thorn on a strap is the folded hem on a sliver triangle,** with its normals turned about. `hem()` evens them along the edge.
- **One half of the crown light, the other dark, comes from the drawing's lamp.** `sides=1.` in `hairstyles.py` brings the broad light of both halves to their mean. Look at the hair with `hairprev.py <work> <who> <out>` (ten seconds) before any Unreal step.
- **A flat, matte face means the evening-out took the drawn light with it.** `relief` (about 1.3) under `paint` in the roster file puts the drawing's broad light and shade back on forehead, nose bridge and lids, the same on both sides. It can leave orange round the eyes: `eye_hue` in the same table gives that skin the cheek's hue. .5 works; more turns the lids grey in Unreal.
- **Fair hair needs small differences between locks** (`vary` and `lockv` about .5) and darker roots (`roots`: how much, over how many cm). Dark-hair values make it patchy.
- **Matted or crimped loose hair means every lock waves to its own rhythm,** so the locks cross. `waves` in `hairstyles.py` (how far, how long in cm, how much each lock goes its own way, light on ridges, dark between locks) lets neighbours wave together. Read the length off the sheet. Keep the ridge light low (about .13): with shared waves a strong one makes level stripes. `inner` puts darker hair beneath, so gaps do not show the neck.
- **Bars across drawn-back hair come from taking its colour by place on the head.** `run` (about .8) takes light and dark by the distance along each hair, from root to tie.
- **A dark crown patch with a hard edge, though the preview is even, is Unreal's light.** After a portrait run `hairtone.py <work> <who>`, grow the hair again and photograph; `toned=1.` in the style applies it. Two passes settle it.
- **A hard, square hairline at the temple has two causes.** The fade was measured straight up where the line runs steeply (`slant=True` measures across it), and the line was fitted from the front only. The front view hardly shows a line 1 to 2 cm too far back, so set it from the profile.
- **An upright line on the cheek can be drawn light that stops where the front drawing ends.** Anything taken from one view must fade out before that view's edge.
- **A cheek that hides the wing of the nose in profile** needs a small push back beside the nose (`spots`, applied once, then emptied).
- **A tab of cloth between the thighs of short legs** is cut with `inhem=(front, back)` in `outfits.py`. One height for both leaves a notch behind.
- **Dark cloth exaggerates painted light.** Shading (`form`, `shade`) of .4 and mottling (`heather`) of .09 gave a black top glowing spots, a hard band and a purple cast. Start at about .1 and .03, and check at full size in Unreal.
- **Stripes joined from several drawings always break up.** `stripes` in `outfits.py` lays them anew from the shape: on the trunk they turn from neckline to hem, on sleeves they run round the arm. Give number, pitch and the two colours read off the sheet.
- **An off-the-shoulder edge read view by view comes out as a lump on the sleeve.** `slant` gives it as one line, front and back, with `bare` for the side. Judge left and right in an Unreal picture: +x in the mesh is on the right of the front view.
- **A smeared patch on a covered shoulder is the texture folded over itself,** because the shoulder top is flat. `shelf=.35` lays it out by distance as well as height.
- **Pink and yellow patches on the neck are paint brighter than white, cut off colour by colour.** `neck_even` in the roster's `paint` gives the neck one hue and broad light.
- **A chest that comes to a point in profile** is a step in the `front` table of `posture.json`. Smooth the neighbouring rows, and let `span` in the outfit reach from below the chest to its top.
- **Under-layer showing through at a hem means the hem was tucked further in than it stands off.** Keep `tuck` below `off` on the outer garment, and tuck the garment beneath as well.
- **Change every row of a height table, odd ones too.** One row left out made a dent in the hips.
- **Approved hair changes when the shoulders do,** because it grows around them. Keep the posture and head files it was approved with, grow it on those, then put the new ones back.
- **A dark patch down the neckline when she bends is the back of the cloth.** The skin below the edge was hidden too close to it; keep about 3 cm.
- **Unreal's asset cache on C: grows by tens of GB in a few days of builds.** Trim it with `zen gc --maxcacheduration 43200`; it is safe while the editor runs.
- **Waist folds taken from the drawings look printed** and break at the side seam. Model them: `foldbase` clears what was drawn, `fold=bunched(...)` lays folds round her, `foldup=.45,foldshade=1.05` gives them height and shade. They must show in the outline.
- **The fold under the seat: lay it as one curve.** `seat` in the shorts or leggings clears the band and draws a line that dips under each side and rises towards the hip. Taken from the drawing it ends in a pinched star in the middle.
- **Teeth in an armhole when she lifts her arm** come from a corner in its edge. `pitround=300` rounds it; a small nick can stay.
- **Skin through a short skirt in a wide squat:** hide the front of the thighs further down under the skirt.
- **Coloured specks on a covered shoulder** are the folded texture again: `shelf=.35`, and let `bland` reach over the shoulder.
- **Do not grow hair beside three garment builds.** Memory runs out, and the failed job shows only in its log. Clothes first, then hair.
- **Jowls and a rolled double chin after moving a jaw edge** come from a neck left too narrow under it. Widen the upper neck and cheek sides, then smooth lightly (`smooth`, .8 cm, 12 turns). Strong smoothing thins the cheeks.
- **Check face shape as plain grey first** (`hd/shape.py <who> before.bin`, 20 seconds) before spending a paint run on it.

**Outlines, long hair and heels**
- **Correct outlines by number, height by height.** `hd/edges.py <who> write` compares every edge of the bald figure with the sculpting sheet and writes the correction itself. It took the trunk from 1.5 cm off to about 0.2. Aim for 0.5 cm on the body and 1.5 mm on the face; `hd/dress.py <who> <nn>` does the same for the dressed width.
- **Look below the calf too.** `edges.py` stops above the ankle, and feet stood 1.5 cm too far out unnoticed. `ankle` in `posture.json` moves the four sides of ankle and foot by height; compare in the dressed picture, enlarged. The ankle check then fails on purpose where the drawn ankle is slimmer than Creator's.
- **A narrow gap drawn between the legs is not the edge of the trunk.** Read as one, it dents the thighs.
- **The head solver can take drawn ears for cheeks** and puff them out. Keep the ears out of the front outline.
- **Portraits with the head tipped up** need `drawn_tilt` in the roster, or ear and nose heights are judged wrong.
- **Heels:** `lift` in `posture.json` lowers the ball of the foot and leaves everything above in place; `heels()` in `props.py` makes the block. `under` in the shoe thickens the back of the sole when the block looks too tall.
- **A court shoe** is `topline` (share of the foot from the heel, height). `tuckin()` presses the tights beneath it and `hugrim()` lays its edge on them. Judge the opening from front and three-quarter, enlarged.
- **A thin line across the seat of a skirt is the top edge of the tights.** `inset` draws it in. If a line does not move after a correction, check in the `.npz` that the correction was saved before trying a bigger one.
- **Sash, bow and buttons** are props; take what is drawn there off the cloth with `blank`, a little larger than drawn. The hem's drawn outline needs the same.
- **The cuff of a hanging arm prints itself on a skirt's side.** Keep `bland` over that height, and strengthen gathers with `pleat` instead of a lower `calm`.
- **Hair beside the face decides how wide the face looks.** `faceline=(low, high)` moves the front locks to the drawn cheek line, by the hairs that can be seen from the front.
- **An ear showing through long hair:** `overear` lays the hair over it as one sheet, before the hair is pushed off the skin. Pushing it off the ear parts it.
- **A slanting fringe** takes its lower edge as a list of points in `edge`; `uneven` keeps it from looking cut with a ruler. Carry the list on past the last lock, or stubs stay on the forehead. `locknear` drops front hairs rooted over the forehead.
- **`hairtone.py` settles in about four passes and only knows the three portraits.** Smooth it with `tonewide`; the back of the head takes one even value by itself.
- **Wait for `groom.py` to end before importing hair.** A quick preview (`HAIRS=22000`) writes the same file, and was photographed once by mistake. Below 16000 hairs its shape and colour are noise.
- **Keep the toned `_c.png` files when only a garment's cut changes,** and put them back after sewing: it saves a tone pass or two.
- **In a one-line function a comment swallows what follows it.** That cost three rounds. Put the comment at the end or on its own line.
