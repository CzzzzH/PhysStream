<h1 align="center">PhysStream: Streaming Physics-Grounded Video Generation with Structured Scene Memory and Fine-Grained Motion Control</h1>
<h3 align="center">SIGGRAPH Asia 2026</h3>

<p align="center"><a href="https://arxiv.org/abs/2609.17521"><img src='https://img.shields.io/badge/arXiv-Paper-red?logo=arxiv&logoColor=white' alt='arXiv'></a>
<a href="https://czzzzh.github.io/PhysStream"><img src='https://img.shields.io/badge/Project_Page-Website-green?logo=googlechrome&logoColor=white' alt='Project Page'></a>
<a href="https://drive.google.com/drive/folders/1L-_ZGz-TU7rRcyh6rIzbNYLc7jzl0Fqu?usp=sharing"><img src='https://img.shields.io/badge/Dataset_%26_Model-Google_Drive-blue?logo=googledrive&logoColor=white' alt='Dataset & Model'></a>
</p>

Official implementation of ***PhysStream: Streaming Physics-Grounded Video Generation with Structured Scene Memory and Fine-Grained Motion Control***.

PhysStream is an autoregressive image-to-video model built on Wan2.2-TI2V-5B. Users interact with a scene by giving objects velocity increments at any time; the model generates the video frame by frame, conditioned on the velocity increments and on a structured scene memory (a positional map from Depth Anything 3 and an object-tracking map from SAM 2) that is estimated online from the frames generated so far.



## 🔔 Updates

[12/04/2026] We released our code, model and test set!



## 🚧 TODO List

- [ ] Release the in-the-wild results 
- [ ] Release the compressed full training set



## ⚙️ Installation

The code was tested on Ubuntu 22.04 with NVIDIA A40 / L40 GPUs (48 GB), CUDA 12.8 and Python 3.10 (required by the Blender Python module used for data generation).

```bash
conda create -n physstream python=3.10
conda activate physstream

# PyTorch
pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128

# Training / inference dependencies
pip install numpy==1.26.4 pillow==9.5.0 accelerate==1.12.0 deepspeed==0.18.3 \
    diffusers==0.33.1 transformers==4.57.3 sentencepiece ftfy regex einops \
    imageio==2.37.2 imageio-ffmpeg==0.6.0 omegaconf==2.3.0 safetensors pandas tqdm \
    opencv-python==4.8.0.76 scipy==1.10.1 huggingface_hub

# FlashAttention 2 (prebuilt wheel for torch 2.9 + CUDA 12.8; PyTorch SDPA is used if it is not installed)
pip install https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.9.0/flash_attn-2.8.3+cu128torch2.9-cp310-cp310-linux_x86_64.whl

# Depth Anything 3 and SAM 2 (scene memory)
pip install --no-deps "git+https://github.com/ByteDance-Seed/Depth-Anything-3.git@4173623"
SAM2_BUILD_CUDA=0 pip install --no-deps "git+https://github.com/facebookresearch/sam2.git@2b90b9f"
pip install numpy==1.26.4 addict pycolmap evo hydra-core iopath

# Data generation (Blender as a Python module, PyBullet, SAGE's mesh utilities) and evaluation
pip install numpy==1.26.4 bpy==4.0.0 --extra-index-url https://download.blender.org/pypi/
pip install numpy==1.26.4 pybullet==3.2.7 trimesh==4.10.1 xatlas==0.0.11 pygltflib==1.16.5 \
    plyfile==1.1.3 fvmd==1.0.0
conda install -c conda-forge ffmpeg
```

Download the pretrained models (Wan2.2-TI2V-5B, Depth Anything 3, SAM 2.1) into `models/`:

```bash
bash scripts/download_models.sh
```

Then download our Stage-2 checkpoint `physstream_stage2.safetensors` (10 GB) from [Google Drive](https://drive.google.com/drive/folders/1L-_ZGz-TU7rRcyh6rIzbNYLc7jzl0Fqu?usp=sharing) into `models/`.

All commands are run from the repository root. The training, inference and SAGE scripts read their configs from `configs/`; any config entry can be overridden on the command line as `key=value`.



## 📦 Dataset

### SAGE dataset (training and testing)

The test set can be downloaded directly from [Google Drive](https://drive.google.com/drive/folders/1L-_ZGz-TU7rRcyh6rIzbNYLc7jzl0Fqu?usp=sharing) (`sage_test.zip`, 1 GB; `unzip sage_test.zip -d data`). `data/sage_test/` holds the 64 SAGE test clips on which we evaluate (test set (ii) of the paper), their prompt embedding `prompt.pt` and the I3D features of our FVD reference videos `fvd_reference_i3d.npy`. The full training set is too large to share for now, so we only provide the steps to build it below; we will release a compressed version of it in the future.

Our data are rendered from the indoor scenes of [SAGE-10k](https://huggingface.co/datasets/nvidia/SAGE-10k). For every scene, each support surface that holds at least 3 objects (a "floor object": table, shelf, cabinet, ...) is filmed by 10 random cameras, and for each camera we simulate 49 frames of rigid-body physics in which random objects on the surface receive random velocity kicks. Every clip has 49 frames at 832×480 and 16 fps (lossless FFV1 `.mkv`):

- `video/`: RGB video; frame 0 is the input image.
- `video_acc1/`: velocity increments (the motion control). Kicks happen on frames 0, 4, ..., 44. On a kick frame, every kicked object is painted on its frame-0 mask with its velocity change Δv (m/s) in the camera frame (Blender camera axes: x right, y up, z towards the viewer) as `RGB = 255 · (0.5 + Δv / (2 · 2.6))`, where 2.6 m/s is the largest possible kick speed; frames without a kick are gray (128).
- `video_traj/`: object-tracking maps. Every object on the support surface is painted on its mask of each frame with a fixed color of `TRAJ_PALETTE` (`pipelines/utils/tracking.py`). At inference the model only reads frame 0 (the initial masks of the online SAM 2 tracking).
- `video_position/`: positional maps. The rendered 3D position `p` of every pixel in the camera frame (OpenCV axes: x right, y down, z forward) is normalized with a per-axis center `c = (min + max) / 2` and one common half range `h = (max − min) / 2` over all three coordinates, and encoded as `RGB = 255 · ((p − c) / h + 1) / 2`. The steps below normalize with the first frame like the online estimate at inference (`pipelines/utils/position.py`); the test set and the training data of our released model are normalized over all 49 frames. At inference the model estimates these maps online with Depth Anything 3.

All data go to `data/` (paths in `configs/sage.yaml`) and need a lot of disk space: make `data` a symlink to a large disk, or change the paths.

1. **Download** SAGE-10k at the revision we used and unzip the scenes:

   ```bash
   huggingface-cli download nvidia/SAGE-10k --repo-type dataset \
       --revision d425de49ff445fd3903d790a11461d23ffd0c7dd --local-dir data/SAGE-10k

   python dataset_toolkits/sage/extract_scenes.py data/SAGE-10k/scenes
   ```

2. **Process + simulate** (CPU). Index the scenes once (`data/sage_processed/scenes.csv`, which fixes the scene indices and the clip ids), then process + simulate ranges of its rows: scene meshes, cameras, Blender / PyBullet scenes and kicks. The row index seeds the random sampling.

   ```bash
   # Index all scenes (once)
   python dataset_toolkits/sage/generate_scenes.py --config configs/sage.yaml --index

   # Process + simulate the scenes [0, 100); run several ranges in parallel
   python dataset_toolkits/sage/generate_scenes.py --config configs/sage.yaml --simulate 0 100
   ```

3. **Render** (CPU, Blender Cycles at 4 spp) ranges of global clip ids into `data/sage`. Clip ids are ordered by camera group (25,534 clips per group); our dataset consists of the clips `[0, 128860)`. Clips in which no kicked object is visible are not used.

   ```bash
   # Render the clips [0, 1000); split the range to run in parallel
   python dataset_toolkits/sage/generate_scenes.py --config configs/sage.yaml --render 0 1000
   ```

4. **Metadata**: the rendered clips are shuffled (`random.seed(42)`) and split into a held-out pool (0.5%) and the training set (`metadata_control_train.csv`). The first 64 clips of the pool form the test set (`metadata_control_test.csv`; the full pool is `metadata_control_test_full.csv`).

   ```bash
   python dataset_toolkits/make_metadata.py data/sage
   ```

5. *(Optional)* **Depth Anything 3 positional maps**: label the positional maps of the training clips with Depth Anything 3 instead, exactly like the online memory at inference (GPU; overwrites `video_position/`). Our released model was trained with the rendered maps.

   ```bash
   # One shard per GPU
   for i in $(seq 0 7); do
       CUDA_VISIBLE_DEVICES=$i python dataset_toolkits/estimate_position_da3.py \
           data/sage models/DA3NESTED-GIANT-LARGE $i 8 &
   done; wait
   ```

6. *(Optional, recommended)* **Cache the VAE latents** of all videos (`<id>.pt` next to `<id>.mkv`), which makes training much faster (`use_cached_latents` in the configs):

   ```bash
   # One shard per GPU
   for i in $(seq 0 7); do
       CUDA_VISIBLE_DEVICES=$i python dataset_toolkits/cache_vae.py \
           data/sage models/Wan2.2-TI2V-5B/Wan2.2_VAE.pth $i 8 &
   done; wait
   ```

7. **Prompt embedding** used by Stage 2 (all clips share one prompt):

   ```bash
   python dataset_toolkits/encode_prompt.py data/sage models/Wan2.2-TI2V-5B
   ```

**FVD reference videos.** FVD compares the generated videos with 2,500 further clips that we rendered at 8 spp (ids beyond the training range). Their I3D features come with the test set; to build your own reference set, render clips into another folder:

```bash
python dataset_toolkits/sage/generate_scenes.py --config configs/sage.yaml \
    --render <start> <end> spp=8 data_dir=data/sage_fvd
```

### In-the-wild dataset

An in-the-wild case (input image, object masks and kicks) is created with `dataset_toolkits/in_the_wild/build_case.py`:

1. **image**: an LLM writes a scene prompt from a random theme, the camera of our training data (60° field of view, looking down at the surface at 15–45°) and the rules of a complexity level (`dataset_toolkits/in_the_wild/prompts/`), and GPT-image (`IMAGE_MODEL`) generates the image;
2. **masks**: [SAM 3](https://github.com/facebookresearch/sam3) segments the listed objects;
3. **camera**: since the image model does not always follow the camera of the prompt, Depth Anything 3 estimates the tilt of the support surface;
4. **kicks**: the LLM schedules the kicks; their velocity changes are sampled on the support surface (kick A horizontal, kick B also upward) like in the training data, rotated into the estimated camera frame and scaled so that their largest component is 0.9 · 2.6 m/s (`V_SCALE`).

The LLM steps use Claude through the Anthropic API; any other multimodal LLM can be used by replacing `call_llm`. Fill in the API keys at the top of the script and install SAM 3, `openai` and `anthropic`; SAM 3 and Depth Anything 3 need a GPU.

```bash
# Each call creates one case: <complexity level 1-4> <seed> <output folder>, e.g. 20 cases
for i in $(seq 0 19); do
    python dataset_toolkits/in_the_wild/build_case.py $((i % 4 + 1)) $i <cases_dir>/case_$i
done
```

Then turn the cases into model inputs (velocity and tracking videos, metadata, prompt embedding); `<itw_dir>/control_vis/` visualizes the kicks:

```bash
python dataset_toolkits/in_the_wild/make_conditions.py <cases_dir> <itw_dir>
python dataset_toolkits/encode_prompt.py <itw_dir> models/Wan2.2-TI2V-5B
```



## 🔥 Training

Both stages use a global batch size of 8 (`total_batch_size`). The scripts run on one node with 8 GPUs by default (`NUM_GPUS=N bash scripts/...` otherwise); gradient accumulation keeps the global batch.

1. **Stage 1**: bidirectional fine-tuning of Wan2.2-TI2V-5B with the velocity-increment condition (`pipelines/bidirectional/`, built on a trimmed copy of [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio) in `libs/diffsynth/`). Our model was trained for 30k steps on 8 H100 GPUs. The DiT is fine-tuned with DDP (the text embedding and the cross-attention key / value layers stay frozen), which needs 80 GB GPUs.

   ```bash
   bash scripts/train_stage1.sh
   ```

2. **Stage 2**: the frame-wise causal model with the positional / tracking memory, trained with teacher forcing (`pipelines/causal/`, built on [Causal-Forcing](https://github.com/thu-ml/Causal-Forcing)). It starts from the Stage-1 checkpoint of step 30k:

   ```bash
   # Build the Stage-2 initialization from the Stage-1 checkpoint
   python convert_stage1.py models/Wan2.2-TI2V-5B \
       outputs/stage1/step-30000.safetensors outputs/stage2_init.pt
   
   # Train
   bash scripts/train_stage2.sh
   ```

To resume training, pass the checkpoint to the same script:

```bash
bash scripts/train_stage1.sh resume_from=<output_dir>/step-XXXXX.safetensors
bash scripts/train_stage2.sh resume_from=<output_dir>/checkpoint_model_XXXXXX
```



## 🎬 Inference

**SAGE test set** with our checkpoint (48 GB per GPU suffice; about 3 minutes per clip on one L40 / A40 / A6000). The positional and tracking maps of each new frame are estimated online with Depth Anything 3 and SAM 2 (SAM 2 starts from the object masks in frame 0 of `video_traj`); every clip uses the same noise, drawn from `seed` (`configs/stage2_inference.yaml`).

```bash
# 8 GPUs (NUM_GPUS=N for another number)
bash scripts/inference_stage2.sh models/physstream_stage2.safetensors \
    data_dir=data/sage_test use_cached_latents=false output_dir=outputs/stage2_test

# Single GPU
python inference_stage2.py checkpoint=models/physstream_stage2.safetensors \
    data_dir=data/sage_test use_cached_latents=false output_dir=outputs/stage2_test

# Your own checkpoints on your own SAGE data (data/sage, with cached latents)
bash scripts/inference_stage2.sh <stage-2 output_dir>/checkpoint_model_XXXXXX/model.pt
bash scripts/inference_stage1.sh <stage-1 output_dir>/step-30000.safetensors
```

**In-the-wild images** (`<itw_dir>` from above):

```bash
bash scripts/inference_stage2.sh models/physstream_stage2.safetensors \
    data_dir=<itw_dir> use_cached_latents=false output_dir=<output_dir>
```

Results are written to `<output_dir>/generation/` (mp4), `generation_mkv/` (lossless) and `generation_compare/` (ground truth | generated, or `control_vis` | generated for in-the-wild inputs).



## 📊 Evaluation

**SAGE benchmark**: FVD, FVMD, trajectory error (traj-ADE, traj-ADE-median, failure rate; CoTracker3), scene / object consistency (DINO; objects tracked with SAM 2) and photometric consistency (WorldScore; RAFT). Row `i` of the CSV is compared with `generation/{i:05d}.mp4`; the metrics are printed and saved to `<gen_dir>/eval_results.json`.

```bash
python evaluate.py --gen_dir outputs/stage2_test \
    --data_dir data/sage_test \
    --csv metadata_control_test.csv \
    --fvd_reference data/sage_test/fvd_reference_i3d.npy \
    --sam2_checkpoint models/sam2.1_hiera_large.pt
```

`--fvd_reference` also takes a folder of reference videos (`*.mkv`). The ground-truth tracks of the trajectory metric are computed once and cached in `<data_dir>/gt_tracks/` (`--gt_cache_dir`), so all methods are compared with the same ground truth. The evaluation networks (I3D, CoTracker3, DINO, RAFT and the PIPs2 tracker of FVMD) are downloaded on first use.

**In-the-wild**: GPT-4o rates Semantic Adherence and Physical Commonsense (1–5). Fill in `API_KEY` in `evaluate_mllm.py`, then

```bash
python evaluate_mllm.py --gen_dir <output_dir> --data_dir <itw_dir>
```



## 🍀 Acknowledgement

We acknowledge the following repositories for borrowing the codes:

**DiffSynth-Studio:** https://github.com/modelscope/DiffSynth-Studio

**Wan2.2:** https://github.com/Wan-Video/Wan2.2

**Causal-Forcing:** https://github.com/thu-ml/Causal-Forcing



## ⚖️ License

This project is released under the [MIT License](LICENSE). Code adapted from DiffSynth-Studio, Wan2.2 and Causal-Forcing keeps its Apache-2.0 license (`libs/diffsynth/LICENSE`, `libs/wan/LICENSE`): `libs/diffsynth/`, `libs/wan/` and the other files whose header says "Adapted from".



## 📜 Citation

If you find this repository useful in your project, welcome to cite our work :)

```
@inproceedings{chen2026physstream,
  title = {PhysStream: Streaming Physics-Grounded Video Generation with Structured Scene Memory and Fine-Grained Motion Control},
  author = {Chen, Chuhao and Wonka, Peter and Wang, Chaoyang and Wang, Chen and Feng, Qiao and Tulyakov, Sergey and Liu, Lingjie},
  booktitle = {SIGGRAPH Asia 2026 Conference Papers},
  year = {2026},
  doi = {10.1145/3829340.3842176}
}
```
