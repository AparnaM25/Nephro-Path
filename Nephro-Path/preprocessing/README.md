# WSI preprocessing

The latest project presentation describes hybrid HSV/grayscale tissue segmentation with morphological refinement and Otsu fallback, 256 × 256 patches with approximately 10% overlap, tissue coverage at least 40%, blur and brightness filtering, and HDF5 storage with spatial/QC metadata.

The exact script that produced the final V6 patches was not supplied. An earlier Swin-based script used different patching settings and is intentionally not included as the final preprocessing implementation.

The included feature extractor expects already extracted RGB patches stored in HDF5 under the key `patches` (shape N × H × W × 3). Attention visualizations additionally require `coords` (N × 2, x/y coordinates in the same coordinate scale as the patch dimensions). Preserve the order of patches and coordinates.

Locate the original final preprocessing script from the project team before claiming that the WSI-to-patches step is reproducible.
