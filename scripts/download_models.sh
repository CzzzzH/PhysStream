#!/bin/bash
# Pretrained models used by PhysStream, downloaded into models/ (run from the repository root).
huggingface-cli download Wan-AI/Wan2.2-TI2V-5B --local-dir models/Wan2.2-TI2V-5B
huggingface-cli download depth-anything/DA3NESTED-GIANT-LARGE --local-dir models/DA3NESTED-GIANT-LARGE
wget -P models https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt
