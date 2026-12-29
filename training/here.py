"""Import this first: it puts the network and the pipeline where the rest can find them."""
import sys
from pathlib import Path

sys.path += [str(Path(__file__).resolve().parents[1] / folder) for folder in ("parts", "steps")]
