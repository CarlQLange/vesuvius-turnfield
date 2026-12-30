# Results

These are the scores for unrolling, which is the first thing built on turnfield's embeddings. We scored every tool ourselves, on the surfaces it makes, with the same places and the same rules. A place with no surface within 8 voxels (0.08 mm) counts as wrong. For the other tools we used the surfaces they published, and didn't run anything of theirs. Other people, TurnLinks and VOLUTA among them, have also published surfaces for some of these scrolls, which we haven't scored.

## PHerc. 1667

The whole scroll was unrolled, and the scored places run from height 4,620 to 9,020 in 9.6 um voxels, which is about half of it. That goes for every tool here. turnfield's network wasn't trained on it, but we tuned turnfield while looking at it, and it helped us choose between versions. scrollturns and Forrest's use the Vesuvius team's winding network, which was trained on parts of it, and on fibres followed in Scroll 1 and PHerc. 332.

| | turnfield | scrollturns | Forrest's | sheetstack |
|---|---|---|---|---|
| Compressed: stays on its sheet over 5 mm | 81.3% | 84.4% | 84.5% | 64.7% |
| Compressed: two windings apart comes out as two | 87.7% | 85.2% | 91.7% | 67.5% |
| Compressed: windings skipped | 5.2% | 2.4% | 2.6% | 3.6% |
| Compressed: windings added | 2.6% | 8.6% | 2.4% | 2.1% |
| The rest: stays on its sheet over 5 mm | 83.9% | 86.4% | 88.7% | 59.7% |
| The rest: two windings apart comes out as two | 87.5% | 82.1% | 92.0% | 61.8% |
| The rest: windings skipped | 5.7% | 2.7% | 3.5% | 2.3% |
| The rest: windings added | 2.2% | 10.5% | 1.7% | 1.7% |

- **Stays on its sheet:** both ends of a 5 mm piece of a hand-traced sheet get the same winding number. If they don't, that's a sheet switch, or there's no surface at one end. There are 5,550 compressed pieces and 16,310 others.
- **Two windings apart:** a place on one hand-traced winding and a place on the next but one. There are 22,551 compressed pairs and 65,980 others.
- **Compressed** is where the papyrus is packed tightest. We picked those places from the scan, before scoring anything.
- The tracing itself is on the wrong sheet in places, mostly where windings are pressed together. We haven't corrected any score for it, and a point or two between tools doesn't mean much.
- The README joins the compressed parts and the rest, weighted by how many places each has.
- sheetstack only makes a surface where it's sure, and has nothing for 27 to 34% of the places. Where it has an answer, it's right 92 to 94% of the time.

## PHerc. 332

Two parts were unrolled, heights 2,304 to 6,272 and 7,168 to 8,192 in 9.6 um voxels. We'd already used this scroll while making turnfield, so it isn't a blind test. The places come from 163 fibres that people followed by hand and gave a winding number, which is the turn of the scroll a point is on, counting out from the centre. A place with no surface counts as wrong.

| | turnfield | scrollturns | Forrest McDonald's | sheetwalk |
|---|---|---|---|---|
| Right winding number | 26% | 76% | 47% | 36% |
| Within one winding | 51% | 90% | 81% | 59% |
| Two windings apart comes out as two | 51% | 64% | 56% | 50% |

turnfield skips about 5 windings in the lower part and 8 in the upper one, so its winding numbers are off from there on. Over two windings it does about as well as Forrest McDonald's and sheetwalk, and less well than scrollturns. Part of it is the network. It reads too few windings between neighbouring sheets there. In an earlier run, the learned weights and the air gaps each cost 2 or 3 more windings in the upper part. We don't know yet why the network reads too few.

scrollturns publishes a test of its own for this scroll: how many points of a hand-followed line lie within 38 um of the winding that most of the line is on. We ran its script unchanged on the heights above.

| | turnfield | scrollturns | Forrest McDonald's | sheetwalk |
|---|---|---|---|---|
| 46 lines in cross-sections | 75% | 89% | 80% | 68% |
| 20 fibres | 65% | 84% | 75% | 58% |

This test doesn't check the winding number over the whole scroll, so it doesn't show the windings turnfield skips. A surface on the right winding but at a random place between its neighbours would get 71%, by scrollturns' own sum for its full set of lines. Nearly all the points are in the lower part, and scrollturns says its full set of cross-section lines covers only seven neighbouring windings.

## PHerc. 1447

Heights 13,120 to 14,000 were unrolled and scored. This is an ordinary scan with 8.64 um voxels, where the other three were 2.4 um scans shrunk to 9.6 um. We'd worked on this stretch with an earlier turnfield, so it isn't a blind test. We found no surfaces from scrollturns for it.

| | turnfield | Forrest McDonald's | sheetwalk |
|---|---|---|---|
| Hand-traced windings: on the right sheet | 63.7% | 59.7% | 62.6% |
| Hand-traced windings: two apart comes out as two | 69.9% | 69.0% | 69.7% |
| Compressed: stays on its sheet over 5 mm | 56.3% | 63.2% | 56.3% |
| Compressed: two windings apart comes out as two | 72.1% | 62.3% | 58.2% |
| The rest: stays on its sheet over 5 mm | 62.4% | 65.2% | 69.6% |
| The rest: two windings apart comes out as two | 70.6% | 69.2% | 70.1% |
| Published patches: a surface within 4 voxels | 90.5% | 98.5% | 93.5% |
| Published patches: of those, on the same winding as the rest of the patch | 96.4% | 99.0% | 97.8% |

sheetwalk stays on its sheet more often than turnfield in the rest, which is most of the places (1,353 pieces and 1,446 pairs). The other hand-traced rows are too close to call. There are only three hand-traced windings (58,313 points, and 2,040 small areas for the second row), 87 compressed pieces, and 122 compressed pairs, and we doubt some of the tracing. The last two rows are 47,639 points on 102 small published surfaces from ATLAS-15k. There the other two are ahead, mostly because turnfield is more often missing a surface close by.

We think the two hand-traced rows are too low for all three tools. The traces (w058, w060, and w062) go round clockwise, but as far as we can tell the sheet runs counter-clockwise, so each trace seems to slip onto neighbouring sheets on its way round, mostly in a torn corner. [TurnLinks](https://github.com/marttibot/turnlinks/blob/HEAD/docs/DIRECTIONS.md) spotted the direction first, and our own check agrees. This is how the two rows change if we leave out that part of the traces (100 to 180 degrees):

| | turnfield | Forrest McDonald's | sheetwalk |
|---|---|---|---|
| On the right sheet, whole traces | 63.7% | 59.7% | 62.6% |
| On the right sheet, without the torn corner | 74.0% | 68.5% | 72.1% |
| Two apart comes out as two, whole traces | 69.9% | 69.0% | 69.7% |
| Two apart comes out as two, without the torn corner | 77.3% | 75.8% | 76.6% |

The order is the same either way. We chose which part to leave out after seeing where the traces seem to go wrong, so the first table keeps the scores on the whole traces.

The centre turnfield found was about 3.5 mm off at the bottom of this stretch. The scores at those heights were no worse for it, but we haven't run it with the right centre to compare.

## Scroll 1

Heights 8,352 to 9,440 in 9.6 um voxels were unrolled, and scored from 8,704 to 9,088. We'd looked at this stretch before while making turnfield, so it isn't a blind test. The first four rows are places on 22 rows of sheets that people counted by eye, and five of those rows are over 30 sheets long. None of them are in the most compressed papyrus. A place with no surface counts as wrong.

| | turnfield | scrollturns | Forrest McDonald's | sheetwalk | pairs |
|---|---|---|---|---|---|
| Next to each other | 92.9% | 86.6% | 96.2% | 97.5% | 239 |
| Two windings apart | 91.7% | 85.7% | 95.4% | 97.2% | 217 |
| 5 to 7 windings apart | 95.8% | 89.8% | 95.8% | 98.9% | 471 |
| 10 to 19 windings apart | 94.1% | 90.0% | 95.8% | 100% | 1,025 |

At 10 to 19 windings apart, turnfield's misses are mostly places with no surface (4.9%). The other 1% came out too many. That row comes from only five of the 22 rows of sheets. With so few, turnfield, scrollturns, and Forrest McDonald's can't be told apart here. sheetwalk is ahead of turnfield.

For compressed papyrus there's only the organisers' own unrolling to check against. It has mistakes of its own, so these are lower for every tool, and only good for comparing them. Forrest McDonald's scores higher than turnfield on all four rows.

| Against the organisers' unrolling | turnfield | scrollturns | Forrest McDonald's | sheetwalk |
|---|---|---|---|---|
| Compressed: two windings apart | 58.3% | 50.2% | 65.6% | 59.3% |
| Compressed: six windings apart | 40.5% | 47.8% | 54.1% | 48.8% |
| The rest: two windings apart | 73.3% | 68.6% | 77.0% | 76.2% |
| The rest: six windings apart | 67.8% | 63.0% | 70.5% | 72.3% |

## Area

The surfaces of PHerc. 1667 come to 1,085 cm2, and 9 of that is gaps turnfield filled in. This is one side of the papyrus. It counts every surface, right or wrong.

## Time

| PHerc. 1667 on a home PC (RTX 4070) | minutes |
|---|---|
| Reading the scan, following the air gaps, and solving for the winding numbers | 30.2 |
| Making the surfaces and their pictures | 7.8 |
| Rating how far to trust each point | 0.7 |
| From the scan on disk to the surfaces | 39 |

This covers everything from reading the scan off the disk to the finished surfaces, pictures, and confidence. The first time you run a scroll, turnfield also finds its centre, which way it winds, and how bright air and papyrus are. That took about 4 minutes more on this one. Downloading the scan isn't in there either. It's 37.5 GB.

## Confidence

Every point of a surface gets a confidence from 0 to 1. We checked it on three hand-traced stretches of PHerc. 1667, which it wasn't trained on. "Right" means the surface is on the sheet that most of the square centimetre around it lies on, within 7 voxels of the tracing. It says nothing about whether the winding number is right, so skipped windings like the ones on PHerc. 332 won't show up in it.

| It says about | Right | Share of places |
|---|---|---|
| .92 | 98% | 11% |
| .85 | 93% | 33% |
| .75 | 84% | 34% |
| .66 | 72% | 15% |
| .56 | 65% | 4% |
| under .5 | 55% | 3% |

## Where it goes wrong

Most of turnfield's mistakes on PHerc. 1667 are windings it skips. That happens far more often where sheets are close: about 60% of the time when two windings span under 20 voxels (0.2 mm), and 2% of the time when they span 40 to 60.

## Tools

| | what we scored |
|---|---|
| [scrollturns](https://github.com/NikhilGogu/scrollturns) | release v0.1.0: `pherc1667_surfaces`, and its surfaces for PHerc. 332 and Scroll 1 |
| [Forrest McDonald's](https://dl.ash2txt.org/community-uploads/forrest/volcomp/PHerc1667/segments/max-unroll-20261227/) | `max-unroll-20261227` for PHerc. 1667, and [`max-unroll-20261224`](https://dl.ash2txt.org/community-uploads/forrest/volcomp/PHerc0332/segments/max-unroll-20261224/) for PHerc. 332, where the one from 29 December scores lower, and [`max-unroll-20261229`](https://dl.ash2txt.org/community-uploads/forrest/volcomp/PHercParis4/segments/max-unroll-20261229/) for Scroll 1, and [`max-unroll-20261227-vctomo`](https://dl.ash2txt.org/community-uploads/forrest/volcomp/PHerc1447/segments/max-unroll-20261227-vctomo/) for PHerc. 1447 |
| [sheetwalk](https://github.com/musicowololo-source/sheetwalk) | scrolls-1.1.0, PHerc. 332, PHerc. 1447, and Scroll 1 |
| [sheetstack](https://github.com/brilliantnodes/sheetstack) | v1.1.0, the `pages` branch, PHerc. 1667 |
