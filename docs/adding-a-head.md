# Adding a head

A head is a small network that reads the [embeddings](embeddings.md) and answers one question. turnfield uses one to say how many windings lie between points, one to mark where papyrus meets air, one to give the solver a weight for each link, and one to pick which layer of a sheet the surface follows where the layers have come apart (delamination). If you want something else from a scroll, you can probably train a head to do it without touching the main network or reading any scan twice.

## An example

```
python training/fit_edges.py network.pt out/my-edges.pt --check PHerc0841 PHerc0500P2
```

This trains the head turnfield finds air gaps with. It says how papyrus-like each voxel is, from the embeddings alone, and has 5,448 weights. It's trained on a block each of nine scrolls and fragments, and checked on two that are held out. It took about 7 minutes without a GPU, nearly all of it reading the blocks from the public scans. They're kept, so the next try takes under a minute.

To train it on something else, change `wanted` in [the script](../training/fit_edges.py), which gives the label for each voxel. [training/edges_blocks.json](../training/edges_blocks.json) lists the blocks.

## Making your own

1. **Pick the question.** It should be about something you can see within a millimetre or so, since that's all a point knows about. Anything further away is for the solver.
2. **Get the embeddings.** If one answer for each small patch of papyrus is enough, run `turnfield embed` on a folder you've unrolled and use the files it writes. If you need an answer for every voxel or two, read blocks as `training/fit_edges.py` does.
3. **Get labels.** They can come from hand-traced sheets, from the scan, or from another program. Read them at the same places as the embeddings.
4. **Train it.** Start with two layers of 32. Use the first 128 numbers, or all 192 if you think the last 64 might help. Normalise the embeddings first (take off the mean and divide by the standard deviation), as the example does.
5. **Hold out a scroll.** Check the head on one it wasn't trained on. Blocks from the same scroll look alike, so a good score there doesn't say much.
6. **Save the network's checksum with it.** The embeddings mean something else in another set of weights, so a head only works with the network it was trained on. The example saves it as `fitted_to`, and turnfield checks it before using a head.

If the head can't learn it, the embeddings may not hold what you need. You can check by giving a head of the same size the scan itself. If that does much better, the main network needs to learn it too, and [training.md](training.md) says how to carry on from these weights.

## Using it in a run

If you only need the answers, run your head on the `embed` files afterwards. Nothing in turnfield has to change.

To use it while the scroll is being unrolled, `steps/edges.py` is the one to look at. `steps/reader.py` calls it on each block while the embeddings are still on the GPU, so it costs almost nothing, and it writes its answers to a folder that the next step reads. `steps/worth.py` is simpler: it runs after the reading, on embeddings that have been saved.
