"""The embedding of every patch of papyrus in a folder that `turnfield unroll` made.

    turnfield embed FOLDER

`unroll` keeps the numbers as it reads the scan, so this only sorts them: nothing is read again. FOLDER/embeddings gets a file for each tile of the scan, with a
row for each patch: `at`, its middle (z, y, x, in the scan's voxels), `turn`, which turn it's on, `across`, the direction straight across its sheet (z, y, x), and
`numbers`, the embedding. Finished tiles are kept."""
import json
import os

import numpy as np


def main(folder):
    os.environ["TILES"] = json.dumps(json.loads((folder / "box.json").read_text())["TILES"])  # patches are numbered by it, so before the next line
    import loop
    from whole import embedded

    winding, to = json.loads((folder / "roll.json").read_text())["winding"], folder / "embeddings"
    to.mkdir(exist_ok=True)
    whole, joined = (np.load(folder / "turns/count" / f"{k}.npy") for k in ("whole", "joined"))
    sizes = {name: n for name, n in sorted(json.loads((folder / "sizes.json").read_text()).items()) if n}
    first = 0
    for done, (name, n) in enumerate(sizes.items(), 1):
        mine, first = slice(first, first + n), first + n
        if (to / name).exists():
            continue
        tile = [int(v) for v in name.removesuffix(".npz").split("-")]
        with np.load(folder / "patches" / name) as d:
            at, out, angle = d["at"], d["out"], d["angle"]
        try:
            numbers = embedded(folder, "count", tile, loop.number(tile) + np.arange(n))
        except SystemExit:  # none of its patches were read
            print(f"{done} of {len(sizes)} tiles, nothing read there", flush=True)
            continue
        turn = np.where(joined[mine], whole[mine] + winding * angle, np.nan)
        part = to / f"part-{name}"
        np.savez_compressed(part, at=at, turn=turn.astype("f4"), across=(out / 127).astype("f2"), numbers=numbers.astype("f2"))
        part.replace(to / name)
        print(f"{done} of {len(sizes)} tiles, {n:,} patches", flush=True)
