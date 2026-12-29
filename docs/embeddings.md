# Embeddings

The embeddings are what the rest of turnfield is built on. Unrolling is the first use of them, and you can train heads for others.

The network gives every second voxel of papyrus an embedding of 192 numbers. It's small, about 4 million weights, and it only sees the block of scan it's given and which way is outward. Nothing tells it where in the scroll the block came from.

## What's in them

- **1 to 32** say which sheet a point is on. Two points on the same sheet close together get similar numbers, and points on neighbouring sheets get different ones. They hold over a few millimetres at most, so don't use them to match papyrus from one side of a scroll to the other.
- **33 to 128** are what the rest of turnfield reads. From them you can get how many windings lie between two points, how thick the sheet is, how far off the next one is, how far the air is on each side, which way the fibres run, and how much papyrus is around. The first 64 were also trained to do those jobs without the rest, if you want something shorter.
- **129 to 192** were trained on one objective only, masked reconstruction: part of the scan is hidden and the network fills it in. They have a few layers to themselves, so they can pick up things the other objectives don't ask about. Nothing in turnfield reads them. About four fifths of what's in them can be worked out from the first 128.

The number of windings between two points is read from the first 128 and the direction across the sheet, and from nothing else. Two more things are read from those 128 to get it: the fraction of a winding a point is at, and how far away the next winding is.

That distance is the weak spot. If you enlarge a piece of scan, the network notices most of the change. But it doesn't know how tightly a whole scroll is wound just from the scan, so it reads a bit too many windings on some scrolls and too few on others. On the fragment 343P it read about 1.12 windings for every one there was, and on PHerc. 139 and 172 about .92 and .86. The solver has to make up for that, and we haven't found a way to fix it in the network.

A point only sees the block around it, about 1.5 mm. Anything further comes from the solver joining neighbours together.

## Files

`turnfield embed FOLDER` works on any folder that `turnfield unroll` made. `FOLDER/embeddings` gets one `.npz` for each tile of the scan, with a row for each patch:

| | |
|---|---|
| `at` | the middle of the patch, z y x, in the scan's voxels |
| `turn` | its winding number, with the fraction. It rises outwards from an arbitrary winding, as turnfield can't always see the centre |
| `across` | the direction straight across the sheet, z y x |
| `numbers` | the 192 numbers, averaged over the patch. `nan` where the network couldn't read it |

To compare two patches, take away the average of the patches around them first, then use the angle between the first 32 numbers. The numbers belong to one set of weights, so don't mix them with ones from another.

For the numbers at every second voxel instead of every patch, call the network yourself. [steps/point.py](../steps/point.py) does it for one block of PHerc. 1667, and gives you the 192 numbers, the direction across the sheet, and the 8 voxels of scan for each point.

## Training data

Traced sheets from PHerc. 139, PHerc. 172, and two fragments, synthetic papyrus made from them, and fourteen more scrolls and fragments without any tracing, where an earlier turnfield's winding numbers were the pseudo-labels. None of the 13 Grand Prize scrolls is in there, and neither are PHerc. 1667, PHerc. 332, and Scroll 1, which we score on.

[training.md](training.md) has the list, the training objectives, and the commands.

## Making it bigger

- **Wider.** The three layers have 36, 96, and 160 channels. You don't have to start again to widen them: this network was grown from a narrower one, and gave the same answers on its first step. [training.md](training.md) says how.
- **More numbers.** Add them after the ones that are there, so everything already using these carries on working. The layer underneath has 132 channels, so more numbers won't help much unless that gets wider too.
- **More scrolls.** Any scroll with traced sheets can go in.
- **Something new for it to know.** Try a head on the finished embeddings first. It takes minutes to train, and [adding-a-head.md](adding-a-head.md) goes through one. If the numbers don't hold what you need, train the network along with it, carrying on from these weights.
