# Training

The network was trained on 28 and 29 December 2026, on one desktop GPU (RTX 4070, 12 GB) up to run 7 and on a rented one for run 8. It was built up in stages. Each run began from the weights of the one before, and the network was made larger along the way.

| Run | What was new | Steps |
|---|---|---|
| 1 | From nothing. A small network, 128 numbers a point. Objectives: same sheet or not, windings between traced points, and masked reconstruction (filling in hidden scan) | about 5,600 |
| 2 | Trained for about half an hour together with a transformer that judged links between patches. The transformer isn't part of turnfield | not kept |
| 3 | The direction across the sheet as an input. The number of windings between points weighted most. Papyrus from 14 more scrolls and fragments, with turnfield 1.0's winding numbers as pseudo-labels | about 530 |
| 4 | The scan along a line straight across the sheet as an input. The air on each side of a sheet as an objective | about 1,350 |
| 5 | A wider network and 192 numbers a point. The number of windings now read from the first 128 numbers. Pairs of places as an objective: same side of a sheet, crack, or a gap with the next sheet beyond it | under 1,000 |
| 6 | The spacing between sheets, read from the embedding, now sets how fast the winding number rises | about 570 |
| 7 | A longer line across the sheet, 48 voxels each way. Synthetic papyrus with swollen sheets. From about step 530, the same block shown at two sizes, so the spacing it reports must follow | 4,162 |
| 8 | Layers that look along the sheet at each point. Layers of their own for numbers 129 to 192. Placing the surfaces as an objective: which papyrus carries a hidden part of a surface on, and which layer of a sheet it follows where the layers have come apart (delamination). 1,199 more traced places, about half of them compressed | 4,000 |

Steps are the last ones scored. A step was two or three places, and a place is two blocks of papyrus a short way apart. The first run saw fewer sorts of place than the last.

## Training data

In the last run:

| | Places | Labels |
|---|---|---|
| PHerc. 139 and PHerc. 172 | 3,617 | People's published tracings |
| Fragments PHerc. 500P2 and PHerc. MANBp | 720 | People's published tracings |
| 14 more scrolls and fragments, without using any tracing of them: PHerc. 175A, 175B, 306B, 483A, 483B, 490A, 490B, 814, 841, 846A, 846B, 1299, 1451 and P.Herc. Paris 3 | 540 | Pseudo-labels: turnfield 1.0's winding numbers, helped by its air gaps step |
| Synthetic compressed papyrus, made from PHerc. 139 by squeezing out the air between traced sheets | 265 | Known, as the traced points move with the papyrus |
| Synthetic swollen papyrus, made from PHerc. 139 by thickening its sheets 1.5 to 3 times | 153 | Known in the same way |
| Synthetic papyrus with its layers apart, made from traced sheets | 267 | Known in the same way |

Turnfield 1.0 also acted as a second teacher on much of the traced papyrus, for the winding numbers and their fractions. It wasn't used on PHerc. MANBp, where its winding numbers are known to be wrong. Turnfield 1.0 was trained on PHerc. 139 and 172 too.

None of these is one of the 13 Grand Prize scrolls. PHerc. 1667, Scroll 1 (PHerc. Paris 4), PHerc. 332 and PHerc. 9B were never trained on, only scored on.

**Held out:** z 6900 to 8600 of PHerc. 139, z 10200 to 12200 of PHerc. 172, and all of PHerc. 343P (218 traced places).

## Training objectives

Every objective is read from the same embedding, each through a small head of its own.

- **The winding number:** how many windings lie between traced points, the same at places between two traced windings, and the fraction of a winding a point is at. A sheet's inner side is 0 and its outer side is .3, so the step to the next winding falls in the gap.
- **The spacing between sheets,** which sets how fast the winding number rises.
- **Which sheet:** whether two places are on the same one. The first 32 numbers are for this.
- **What lies between two places:** nothing, a crack or bend, or a gap with the next sheet beyond it. And whether two places are on the same side of the same sheet.
- **The air on each side of a sheet:** how far off and how wide.
- **What the papyrus is like there:** thickness, lean, fibre direction, and how much papyrus lies around it.
- **Masked reconstruction.** Part of the block is blanked out and the network fills it in. In the last run only numbers 129 to 192 were trained by this.
- **Placing the surfaces:** part of a surface is hidden and the network picks the papyrus that carries it on. And which layer of a sheet a surface follows, where the layers have come apart.
- **How unsure it is** of the winding number. turnfield doesn't use this.

## How we chose the weights

The last run was set to 3,000 steps and then extended to 4,000, and we took the weights it ended on. It was started because we wanted the network to see along the sheet, not because of a score.

Its starting point was run 7's step 4,162, and PHerc. 1667 had a hand in that choice:

1. A rule was fixed before PHerc. 1667 was run: exact winding numbers in small blocks of PHerc. 343P first, then the held-out heights of PHerc. 139 and 172. It chose step 531 of run 7.
2. Both step 531 and step 4,162 were then run on the whole of PHerc. 1667, and step 4,162 did better.
3. After seeing that, we changed the rule to full solves on held-out papyrus, as scores in small blocks had pointed the wrong way. By the new rule step 4,162 won too.

So PHerc. 1667 was never trained on, but it did help choose what the last run started from. We'd looked at PHerc. 332 and Scroll 1 while making turnfield too, but they had no part in choosing the weights.

The held-out heights of PHerc. 139 also helped choose how air gaps are joined, so they aren't an untouched test either.

## Heads trained afterwards

**Edges.** This one finds the boundary between papyrus and air. It says how papyrus-like each voxel is, from the first 128 numbers, and turnfield follows the edges of the air gaps in that. It has about 5,500 weights. It was trained on one block each of nine scrolls (PHerc. 139, 175A, 306B, 483A, 483B, 490B, 814, 841, and 846A) and the fragments 500P2 and MANBp. Its label is the scan's own grey, so it needs no tracing and no winding numbers. `training/fit_edges.py` trains it, from the public scans. That's a tidied version of what we used, so it gives a head that agrees with ours on 96 to 98% of voxels, not the same file. We picked it over two other ways of finding air gaps on held-out, hand-traced papyrus:

| Same sheet over 5 mm / two windings apart, averaged | Edges | `--air-from scan` | `--air-from numbers` |
|---|---|---|---|
| PHerc. 139 | 74.5% | 73.8% | 72.5% |
| PHerc. 139, shrunk to .7 of its size | 66.4% | 64.5% | 59.2% |
| PHerc. 172 | 56.0% | 56.8% | 51.6% |
| PHerc. 172, shrunk to .7 of its size | 54.9% | 54.8% | 52.6% |

These are scored on the winding numbers, before any surfaces are made. We gave turnfield each scroll's centre, winding direction, and brightness of air and papyrus here, where it would normally find them itself, and all three columns had the same ones.

All three were also scored on PHerc. 1667 before we settled on it. There, edges and `--air-from scan` came out level, and `--air-from numbers` was 3 points behind.

There's another one you can pick with `--air-from numbers`. It says which neighbouring patches lie on the same side of the same sheet, and turnfield joins them up. It was trained on 17 of the scrolls and fragments above, partly from turnfield 1.0's air gaps step, with 343P and Paris 3 held out.

**Weights for the solver.** The solver tries to agree with every link between neighbouring bits of papyrus, and this head sets what it costs to disagree with each one. It was trained on 100 pieces of traced papyrus from PHerc. 139, 172, 500P2, and MANBp. We picked its design by comparing versions on 343P, where it does better than the table we'd set by hand. So does giving every link the same weight, though, so what it learned hasn't bought anything yet.

**Which layer to follow.** This one picks which layer of a sheet the surface follows, where the layers have come apart. It has 250,000 weights and was trained on the traced papyrus of PHerc. 139, 172, 500P2, and MANBp, with 343P to check it. It reads the embeddings and where the points lie. Most of what it needs is in where they lie: without the embeddings it scores within a point. We looked at one piece of PHerc. 1667 while fixing it. `training/drawing.py` trains it.

Each of these only works with the network it was trained on. With another `--network`, turnfield goes back to following air gaps in the scan, the fixed table, and taking the innermost layer.

The confidence on each surface isn't a network. It's a short formula in `steps/confidence.json`, fitted on 40 windings of PHerc. 139 at held-out heights. It looks at things like whether the winding's own points lie on its surface, and how much the network doubted itself.

## Training it yourself

You can repeat the traced part from the public scans and tracings. This is what you can't repeat from this repo alone:

- The pseudo-labels for those 14 scrolls and fragments came from turnfield 1.0 and its air gaps step.
- The synthetic places (compressed and swollen) and the pseudo-labelled ones were cut by scripts that aren't in the commands below, and we haven't published the files.
- The exact chain of runs. The code changed between them. The commands below use the final code, and we have not trained the final network from nothing in one go, so we can't say how it would score.
- Turnfield 1.0's weights, which we haven't published, are needed for `--guide` and `--map`. The command below sets both to 0, and we've only run it for a few steps, to see that it works.

Run these in `training/`. They need one more package, `uv pip install imagecodecs`.

1. Cut the traced places from the public scans of PHerc. 139 and 172, over the network. You don't need a GPU for this.

```
python lessons.py out/lessons --workers 12
python thicken.py out/lessons out/sides --workers 6
```

The second adds points on the side of each sheet that the tracing leaves out.

2. Train from nothing.

```
python -u train_points.py out/lessons out/mine --facing --line --stored --direct --wide --far --more \
  --follow fine middle coarse --own --doubt 0.3 --onward 1 --page 1 --through 0.25 \
  --grow 1 --own-lap 1 --spacing 1 --twice 0.6 --alike 1 --air 0.5 --clear 2 \
  --laps 1 --pace 1 --between 1 --between-places 1 --guide 0 --map 0 --gaps 1 --facts 0.3 --sheets 1 --round 0.3 --fill 0.5 \
  --zoom -0.6 0.4 --rate 1e-3 --batch 2 --hours 6 --whole --sides out/sides
```

It took 5.4 GB of GPU memory at two places a step before run 8, which needs somewhat more. It scores itself every 10 minutes and keeps the weights each time. A file called `STOP` in the output folder stops it, and the same command carries on. The six hours are a suggestion, not something we measured.

3. To carry on from our weights, use the same command with `--start ../network.pt` and a new output folder. That's how every run after the first was done.

More places of your own go in with `--extra FOLDER --share 0.2`, where the share is how much of the training comes from that folder. They're files like those `lessons.py` writes.

4. To make it wider, or give it more numbers, set `WIDE` (channels at each scale) and `MORE` (numbers past the first 128) in `steps/points.py`, then use `--start` with the smaller network's weights. The old numbers keep their places, and the new network gives the same first 128 numbers and the same winding numbers at its first step, to within rounding. Anything that reads the first 128 goes on working. This is how 128 became 192.
