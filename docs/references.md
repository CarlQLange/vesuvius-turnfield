# References

## Used here

**Scans and tracings.** Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker, and W. Brent Seales. *Vesuvius Challenge - CT Scans of Herculaneum Papyri*. [scrollprize.org/data](https://scrollprize.org/data). The scans and people's published tracings are what the network was trained on and what we score on. CC BY-NC 4.0.

**Finding points on the papyrus.** The design is learned from [HerculeX](https://github.com/adambetka2/herculex) by Adam Betka: points on the surface, joined into small patches, then linked along the sheet.

**Joining points into patches.** S. Wolf and others, *The Mutex Watershed: Efficient, Parameter-Free Image Partitioning*, ECCV 2018. [doi](https://doi.org/10.1007/978-3-030-01225-0_34)

**The solver.** Written from these published methods:

- A. V. Goldberg and R. E. Tarjan, *A New Approach to the Maximum-Flow Problem*, 1988. [doi](https://doi.org/10.1145/48014.61051)
- L. R. Ford and D. R. Fulkerson's primal-dual method for flows of least cost.

**The network.** The code is ours, and these ideas are in it:

- Each point picks its own places to look: J. Dai and others, *Deformable Convolutional Networks*, 2017. [arXiv](https://arxiv.org/abs/1703.06211)
- Each point learns how far to look: Y. Qin and others, *Autofocus Layer for Semantic Segmentation*, 2018. [arXiv](https://arxiv.org/abs/1805.08403)
- The first 64 numbers work without the rest: A. Kusupati and others, *Matryoshka Representation Learning*, 2022. [arXiv](https://arxiv.org/abs/2205.13147)
- Training it on the shape of the sheet around each point: A. Sheridan and others, *Local shape descriptors for neuron segmentation*, 2022. [PubMed](https://pubmed.ncbi.nlm.nih.gov/36585455/)

**GPU code.** [NVIDIA Warp](https://github.com/NVIDIA/warp), Apache 2.0.

## Related work

- D. Robert, H. Raguet, and L. Landrieu, *Efficient 3D Semantic Segmentation with Superpoint Transformer*, 2023. Early designs of turnfield's network started from this paper: cut the scan into small patches, and describe the links between them. The patches and links are still here, the transformer isn't. [arXiv](https://arxiv.org/abs/2306.08045)
- [DINOvol](https://huggingface.co/scrollprize/dinovol_v2_ps8_with_paris4_352500), from the Vesuvius Challenge, also describes scroll scans with learned numbers. It's a much larger model, with 216 million weights in its backbone.
- S. Dorkenwald and others, *Multi-Layered Maps of Neuropil with Segmentation-Guided Contrastive Learning* (SegCLR), 2023, gives places along a neuron numbers in a similar way. [doi](https://doi.org/10.1038/s41592-023-02059-8)
- M. Costantini, *A Novel Phase Unwrapping Method Based on Network Programming*, 1998, solves a problem much like working out winding numbers, in radar images. [doi](https://doi.org/10.1109/36.673674)
