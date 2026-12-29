# turnfield

#### Humans.txt

This part is the part I, [Carl Lange](https://redfloatplane.lol), actual human being with teeth, eyelashes, and a home for the influenza A virus, wrote. The rest of this doc under “slop below” and everything else in this repo is Claudese. It’s relatively okay to read but if you only like reading things that a human has written, this is the part for you, and I will endeavour to disabuse you of the notion that humans are better at writing than AI.

turnfield is one stop shop for scan2whatever, starting with scan2page. Basically we generate a set of embeddings (at time of writing, len 192, 128 supervised features and the rest unlabeled features) from a *small* embedding network (4m params, as compared to the much larger DINOVOL with 216m for eg). From there, everything is just a different head on the embeddings (more or less). This means that it is *fast* which, if you’re dealing with an LLM that has a 1h k/v cache, is a nice bonus. Going from scan2page, start to finish, on the entire PHerc. 1667 took 39 minutes on my Ryzen 3900/RTX 4070. You don’t need a H100 for this.

For unrolling, the performance is quite good. Not quite as good as best in class afaik (field is moving fast), a few % behind, but given the constraints I think they are pretty stellar actually. It’s a small model, it’s pretty fast, it’s trained on non-Grand Prize scrolls (training source specifics below and/on in another doc) so you can use it for Grand Prize, and it can do more than just scan2page without any refactoring or what have you.

To try and be more clear, it’s an ‘embedding backbone’ type architecture where most stuff gets trained on as a head for the embedding network.

An incomplete history of this in case claude has left reference to a “1.0” in the repo somewhere: originally, I used [samesheet](https://github.com/CarlQLange/vesuvius-samesheet) and [plymatch](https://github.com/CarlQLange/vesuvius-plymatch) alongside some other things not fit for human consumption and plugged them all together into a pipeline that ran a bunch of different models for different purposes. This worked (actually, frankly, it probably worked better than this does and for a time may have had near SOTA unrolling ability), but it felt inelegant, and if we’re not running on vibes in this cyberpunk future, I don’t know what the point of it all is.

Anyway, so instead of a pipeline of a bunch of disparate models stuck together with python, I decided a more elegant solution would be a pipeline-as-network, aka an embedding model with a bunch of different heads for the different outputs. If we have it learn all that together and maybe bolt on a head for something else that we think of later, it’s somewhat more elegant and I guess on vibes means that there’s more room for the embeddings to learn structure that independent models for specific purposes may not learn, so you are starting ahead if you want to add a head. Also, I got to use the initial version to generate pseudo-labels for this, so that was good.

So anyway, for unrolling it’s: scan -> embeddings -> specialist winding and air gap heads -> solver -> draw head -> drawer. (the solver here is originally inspired by HerculeX’s solver, thank you HerculeX). (Yes, the draw head actually works and adds ~1% of correctness over a heuristic, even though it sounds weird). For eg windings it’s just scan -> embeddings -> windings head. etc. You can bolt on all kinds of heads with varying degrees of success but crucially not a ton of computation. You can even train them on CPU if you want to heat your home/data center. Unrolling also includes confidence values.

Ultimately I guess I chose this architecture because I wanted to set myself up for the bitter lesson. The loss was still decreasing when I ran out of electrons to feed the GPU and with more training data and more training time I think this could approach Really Quite Good performance. The model initially released here is probably only Quite Good or even Good, but it depends on what you’re using it for. For unrolling, scores are below, and are Comparatively Pretty Good Actually And You Should Stop Underselling It.

The model architecture itself is somewhere below. Note that we use deformable convolutions, which sounds pretty cool. We did try adding a transformer for luck (and also I was interested in [Superpoint Transformer](https://github.com/drprojects/superpoint_transformer)s robots in disguise) but couldn’t really get it to pan out within my strict computation budget of however long it takes before I get impatient.

Anyway, the hope here is that this much smaller embedding model makes it easier for people with less compute and/or less patience to work on the scrolls from an embeddings perspective. It is not likely to be SOTA for anything but it is likely to be pretty fast and pretty ok. Also, Claude tells me it’s easy to install and use. Ask your agent if that’s true.

The [weights](https://github.com/CarlQLange/vesuvius-turnfield/blob/main/network.pt), [training code](https://github.com/CarlQLange/vesuvius-turnfield/tree/main/training), and [embeddings](https://github.com/CarlQLange/vesuvius-turnfield#downloads) and [unrollings](https://github.com/CarlQLange/vesuvius-turnfield#downloads) (+confidence) for all of 1667 and parts of 1447, 332 (where it is Pretty Bad Actually), and Paris 4 are also available (for an initial version of the model; I can’t promise to keep them up to date). I hope to release the training data but I’m not sure I can afford the egress presently.

Enjoy!

**Slop below!**

---

turnfield makes embeddings from the CT scan of a Herculaneum scroll, and reads what you want to know out of those. One small neural network reads the scan once and gives every point of papyrus 192 numbers, its embedding, that say what the papyrus is like there and which sheet it belongs to. Then smaller networks, called heads, each read one thing from the embeddings.

Unrolling is the first thing built that way. One command takes a scan to a surface for every winding, which is one turn of the roll, with a picture of its papyrus laid flat. Nobody has to trace anything by hand. It uses four heads: how many windings lie between two bits of papyrus, where papyrus meets air, how far to trust the winding answers, and which layer to follow where a sheet has split.

You can use the embeddings for other things too. `turnfield embed` saves them as numpy files, and [docs/adding-a-head.md](docs/adding-a-head.md) shows how to train a head of your own without touching the rest.

turnfield unrolled 1,076 cm2 of PHerc. 1667 in 39 minutes on a home PC with an RTX 4070, from the scan on disk to the finished surfaces and pictures.

The network is our own, about 4 million weights, and it wasn't trained on any of the 13 Grand Prize scrolls. The weights and the training code are in this repo.

![A slice through PHerc. 1667 with every winding traced in its own colour, and one winding laid flat](docs/pictures/pherc1667.jpg)

A slice through PHerc. 1667 with the windings coloured from the core outwards, and one of the more complete ones laid flat.

## How it works

Everything starts with the embedding network. This is the network, with the four heads that read it:

![The embedding network: three levels of 3D convolutions with deformable layers, two attention layers, and a way back up to 192 numbers for every 2 voxels, read by four heads](docs/pictures/network.png)

### Unrolling

The hard part of unrolling is the winding number, which is the turn of the scroll a point is on, counting out from the centre. A scroll has dozens of windings, pressed together and cracked, and if you miss one, everything outside it gets the wrong winding number.

![The pipeline: roll setup finds the scroll's centre and the point finder finds points on the papyrus, the embedding network describes them, the winding, edges, and trust heads read the embeddings, the solver works out the winding numbers, and the draw head and drawer make a surface for each winding, with a confidence](docs/pictures/pipeline.png)

1. The network reads the scan in overlapping blocks and gives every point its embedding.
2. A head reads the embeddings and says how many windings lie between a point and its neighbours.
3. Another head marks the edges, where papyrus meets air. turnfield follows those edges along the sheet for as far as they go, and everything on one side of a gap is on the same sheet. That's the best clue there is in a scroll.
4. A solver works out the winding numbers for the whole roll at once, keeping to as many of those answers as it can. A third head helps weigh the winding answers.
5. Each winding becomes a surface through the points on it. In compressed papyrus a sheet's layers can come apart (delamination), and there a small network picks the layer the surface follows.

## Results

| PHerc. 1667 | |
|---|---|
| Follows one sheet for 5 mm | 83% |
| Two places that are two windings apart come out two apart | 88% |
| Papyrus unrolled, without the gaps turnfield filled in | 1,076 cm2 |
| Time on an RTX 4070, from the scan on disk to the finished surfaces | 39 minutes |
| Size of the network | 4 million weights |

The time and the area are for the whole scroll. The first two are measured against sheets people traced by hand, at thousands of places over about half of the scroll. A place with no surface counts as wrong. The network wasn't trained on PHerc. 1667, but we used it to choose between versions of turnfield, so expect a bit less on a scroll we've never looked at.

It can skip windings. On PHerc. 332 it came out about 5 windings short in the lower part we tried and 8 short in the upper one. Part of that is the network, which reads too few windings there, and we don't know why yet. So check the winding numbers before you rely on them. [All the results](docs/results.md), PHerc. 332 included, are in the docs.

On Scroll 1 it held on much better. On rows of sheets that people had counted, places 10 to 19 windings apart came out right 94% of the time. That's from five rows in less than 4 mm of its height, though, and none of them are in its most compressed papyrus.

PHerc. 1667, PHerc. 332, and Scroll 1 were 2.4 um scans shrunk to 9.6 um. PHerc. 1447, in the table below, is an ordinary 8.64 um scan, which is softer.

### Beside other unrollings

| | turnfield | [scrollturns](https://github.com/NikhilGogu/scrollturns) | [Forrest McDonald's](https://dl.ash2txt.org/community-uploads/forrest/volcomp/PHerc1667/segments/max-unroll-20261227/) | [sheetwalk](https://github.com/musicowololo-source/sheetwalk) |
|---|---|---|---|---|
| PHerc. 1667: follows one sheet for 5 mm | 83% | 86% | 88% | |
| PHerc. 1667: two windings apart comes out as two | 88% | 83% | 92% | |
| Scroll 1: two windings apart comes out as two | 92% | 86% | 95% | 97% |
| Scroll 1: 10 to 19 windings apart comes out right | 94% | 90% | 96% | 100% |
| PHerc. 1447: two windings apart comes out as two | 70% | | 69% | 70% |
| PHerc. 332: two windings apart comes out as two | 51% | 64% | 56% | 50% |
| PHerc. 332: right winding number | 26% | 76% | 47% | 36% |

We measured the surfaces they published, at the same places and with the same script as ours. We didn't run their code. A gap means we found no finished surfaces from that tool for that scroll. Other people, TurnLinks and VOLUTA among them, have also published surfaces for some of these scrolls, which we haven't scored.

Forrest McDonald's is ahead of turnfield on PHerc. 1667, sheetwalk is ahead on Scroll 1, and scrollturns is well ahead on PHerc. 332, where all three get the winding numbers right more often. On PHerc. 1447 the three that have surfaces are too close to call on that measure, though sheetwalk follows one sheet more often outside the most compressed parts. On Scroll 1's two rows in this table, turnfield, scrollturns, and Forrest McDonald's are too close to call. scrollturns and Forrest McDonald's use the Vesuvius team's winding network, which was trained on parts of PHerc. 1667, and on fibres followed in Scroll 1 and PHerc. 332.

![The same 10 mm square of PHerc. 1667 with the surfaces from turnfield, scrollturns, and Forrest McDonald drawn across it](docs/pictures/pherc1667-beside.jpg)

This is the same 10 mm square of PHerc. 1667 cut across, with each tool's surfaces drawn on it and neighbouring windings in different colours. It's about half way up the scroll, at the spot with the most papyrus in it. We fixed that before looking at any of them. The colours only tell neighbouring windings apart, so the same winding can have a different colour in each panel.

[docs/results.md](docs/results.md) says where every number comes from, and has the compressed parts of the scroll on their own.

## Install

You need Python 3.12 or later, and gcc and g++ on Linux.

```
git clone https://github.com/CarlQLange/vesuvius-turnfield
cd vesuvius-turnfield
uv venv && source .venv/bin/activate
uv pip install --torch-backend auto -e .
```

Keep the `-e`, since turnfield runs from the folder you cloned.

## Try it

```
turnfield unroll PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr/2 --box 6000 1680 1560 6240 2160 2040 --into out/try
```

This unrolls a small piece near the middle of PHerc. 1667, and you get parts of about 15 windings. It takes 10 to 45 minutes on 4 cores without a GPU.

## Unroll a scroll

```
turnfield unroll PHercXXXX/volumes/SCAN.zarr/LEVEL --from 13120 --to 14000
```

The scan can be a path, a web address, or a name in the [organisers' bucket](https://scrollprize.org/data). LEVEL is the resolution level with voxels of about 9 um. `--from` and `--to` are heights in that level's voxels. Leave them out to unroll the whole scroll.

turnfield finds the scroll's centre, how bright air and papyrus are, and which way it winds, and writes them to `roll.json`. If it can't tell which way the roll winds, it stops and asks you.

The centre it finds can be a few millimetres off. On PHerc. 1447 it was 3.5 mm off at one end, though the scores there were no worse for it. To set your own, change `axis` in `roll.json`, which is a list of points down the middle of the scroll, each as z, x, y. Copy that file into a new folder, and run the same command with `--into` that folder.

You get a folder with a tifxyz surface for each winding, numbered outwards from an arbitrary one, which [VC3D](https://github.com/ScrollPrize/villa/tree/main/volume-cartographer) opens, and a picture of the papyrus along each one. Every point of a surface also gets a confidence from 0 to 1, for whether it's on its own sheet there, and a mark where turnfield filled in a gap. The confidence doesn't say whether the winding number is right, so skipped windings like the ones on PHerc. 332 won't show up in it. On PHerc. 1667, which it wasn't trained on, it's a bit cautious: places it gave about .85 were on the right sheet 93% of the time. `times.json` says how long every step took. You can stop it any time, and the same command carries on.

For a whole scroll you'll want an Nvidia card with 12 GB, and plenty of memory. The most we've seen it take is 88 GB. PHerc. 1667 needs 38 GB of disk for the scan and 33 GB for everything else. It takes as much memory as it can use, so it may run with less, only slower, but we haven't tried.

## Downloads

You don't have to run turnfield to use what it makes. An unrolling is a surface for every winding, the confidence at each point, and the pictures. The embeddings are the 192 numbers for each small patch of papyrus, with where the patch is and its winding number.

**The files are in a public bucket: [redfloatplane-vesuvius-public/turnfield-2.0](https://redfloatplane-vesuvius-public.s3.fr-par.scw.cloud/turnfield-2.0/README.md).** You don't need an account. This downloads one folder from the table:

```
aws s3 sync --no-sign-request --region fr-par --endpoint-url https://s3.fr-par.scw.cloud \
  s3://redfloatplane-vesuvius-public/turnfield-2.0/unrollings/PHerc1667 PHerc1667
```

| Scroll | Heights | Unrolling and confidence | Embeddings |
|---|---|---|---|
| PHerc. 1667 | all of it | `unrollings/PHerc1667`, 1.8 GB | `embeddings/PHerc1667`, 13.4 GB |
| PHerc. 332, upper part | 7,168 to 8,192 | `unrollings/PHerc0332-upper`, 0.4 GB | `embeddings/PHerc0332-upper`, 3.3 GB |
| PHerc. 332, lower part | 2,304 to 6,272 | `unrollings/PHerc0332-lower`, 1.5 GB | `embeddings/PHerc0332-lower`, about 9 GB |
| PHerc. 1447 | 13,120 to 14,000 | `unrollings/PHerc1447`, 1.0 GB | `embeddings/PHerc1447`, 8.7 GB |
| Scroll 1 (PHerc. Paris 4) | 8,352 to 9,440 | `unrollings/PHercParis4`, 2.1 GB | `embeddings/PHercParis4`, about 14 GB |

[The bucket's readme](https://redfloatplane-vesuvius-public.s3.fr-par.scw.cloud/turnfield-2.0/README.md) says how the files are laid out. This opens one tile of PHerc. 1667's embeddings, and takes the patches on the winding that surface `w+03` follows. The files are packed with LZMA, which numpy reads but some unzip programs don't:

```python
import numpy as np

tile = np.load("012-001-003.npz")
on_w3 = np.floor(tile["turn"]) == 3
print(tile["at"][on_w3][:5], tile["numbers"][on_w3].shape)
```

They go with this version of turnfield. If the network changes we may not make them again, but you can make your own with `turnfield embed`.

## Embeddings

```
turnfield embed out/try
```

This gives you the embedding of every small patch of papyrus, along with where it is and its winding number, as plain numpy files. They're made while the scan is read, so it doesn't have to be read again. You can use them to train something of your own without going back to the scan.

If you'd like turnfield to know about something else, you can train a head to read it from the embeddings. [docs/adding-a-head.md](docs/adding-a-head.md) goes through one that trains in a few minutes.

[docs/embeddings.md](docs/embeddings.md) says what's in them and how to make the network bigger. [docs/training.md](docs/training.md) says how it was trained.

## Credits

- **Scans and tracings:** the [Vesuvius Challenge](https://scrollprize.org/data) and the people who traced the sheets.
- **Finding points on the papyrus:** our code, on a design we learned from [HerculeX](https://github.com/adambetka2/herculex) by Adam Betka.
- **GPU code:** [NVIDIA Warp](https://github.com/NVIDIA/warp).

The papers behind the solver and the network are in [docs/references.md](docs/references.md), with the full citation for the scans.

## Licence

MIT, weights included. Warp is Apache 2.0, and is installed alongside it. The network was trained on the Vesuvius Challenge's scans and hand-traced sheets, which are [CC BY-NC 4.0](https://scrollprize.org/data).
