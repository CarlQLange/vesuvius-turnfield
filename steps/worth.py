"""How far the count can be trusted at every cell, learned from traced papyrus and read from the embeddings. It sets what every step costs in the count by cells, in place of reader.py's table.

    worth = load("prices.pt")
    worth(numbers, table)      (..., 128) and (..., 3) to (..., 3): the logs of three doubts, as cells-NAME keeps them:
                               a step's doubt whichever way it goes, that of having missed turns going outward, and that of having counted too many

The table says what the lap map's strength tells; this learns how far to move from it. Turns missed and turns too many cost the same.
The file says how much of what was learned is used. For step 4162: all of it for steps whichever way they go, none for turns, as the latter lost turns on traced PHerc. 343P.
It must be fitted to the very weights that make the embeddings"""
import torch
import torch.nn as nn

LONG = 128


class Worth(nn.Module):
    def __init__(self, wide=32, drop=0.3):
        super().__init__()
        self.even = True
        self.much = 1.0, 1.0  # how much of what it learned is used: for steps whichever way they go, and for turns
        self.net = nn.Sequential(nn.LayerNorm(LONG), nn.Dropout(drop), nn.Linear(LONG, wide), nn.SiLU(), nn.Dropout(drop), nn.Linear(wide, 2))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, numbers, table):
        far, turns = self.net(numbers[..., :LONG]).clamp(-2.5, 2.5).unbind(-1)
        far, turns = far * self.much[0], turns * self.much[1]
        if self.even:
            both = table[..., 1:].exp().mean(-1).log() + turns
            return torch.stack([table[..., 0] + far, both, both], -1).clamp(-7, 0.5)
        return (table + torch.stack([far, turns, turns], -1)).clamp(-7, 0.5)


def load(path):
    kept = torch.load(path, map_location="cpu", weights_only=True)
    net = Worth(kept["wide"])
    net.load_state_dict(kept["worth"])
    net.fitted_to, net.much = kept["fitted_to"], kept.get("much", (1.0, 1.0))
    net.even = kept.get("even", True)
    return net.eval().requires_grad_(False)


def beside(weights):
    """The learnt prices fitted to this file of weights, or None: worth-NAME.pt beside it or in this folder, and only if it was fitted to these very weights."""
    import hashlib
    from pathlib import Path

    weights = Path(weights)
    name = "prices.pt"
    for path in dict.fromkeys((weights.with_name(name), Path(__file__).with_name(name))):
        if path != weights and path.exists():
            worth = load(path)
            if worth.fitted_to == hashlib.sha256(weights.read_bytes()).hexdigest():
                return worth
            print(f"{path} was fitted to other weights, so prices are set by hand", flush=True)
    return None


def by_hand(count):
    """Have count.py take the table's doubts, which every reading keeps beside the learnt ones. A reading without them has only the table's."""
    import numpy as np

    usual = count.Readings.layer

    def layer(self, k):
        fresh, held = k not in self.held, usual(self, k)
        if fresh:
            with np.load(self.files[k]) as d:
                if "table" in d.files:
                    held["doubt"] = d["table"]
        return held

    if not getattr(count.Readings, "hand", False):
        count.Readings.layer, count.Readings.hand = layer, True
