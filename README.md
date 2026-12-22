<p align="center">
  <img src="docs/static/images/logo.png" alt="NeoAD" width="170">
</p>

<h2 align="center">Drive Like Humans, Plan Like Machines:<br>An Explicit Sense and Safety Aware Autonomous Driving Framework</h2>

<p align="center">
  Xia Wang, Ziyan An, Yuhang Zhang, Meiyi Ma, Daniel B. Work, Jonathan Sprinkle<br>
  Vanderbilt University
</p>

<p align="center"><b>CVPR 2026 Workshops (AUTOPILOT) &middot; Oral Presentation &middot; 🏆 Best Student Paper Award</b></p>

<p align="center">
  <a href="https://openaccess.thecvf.com/content/CVPR2026W/AUTOPILOT/html/Wang_Drive_Like_Humans_Plan_Like_Machines_An_Explicit_Sense_and_CVPRW_2026_paper.html"><img src="https://img.shields.io/badge/Paper-CVF%20Open%20Access-1d63c4.svg" alt="Paper: CVF Open Access"></a>
  <a href="https://openaccess.thecvf.com/content/CVPR2026W/AUTOPILOT/supplemental/Wang_Drive_Like_Humans_CVPRW_2026_supplemental.pdf"><img src="https://img.shields.io/badge/Supplementary-PDF-475569.svg" alt="Supplementary material"></a>
  <a href="https://summer72wang.github.io/NeoAD/"><img src="https://img.shields.io/badge/Project-Website-12a89a.svg" alt="Project website"></a>
  <a href="https://www.autopilot-cvpr.net/"><img src="https://img.shields.io/badge/Workshop-AUTOPILOT%20%40%20CVPR%202026-0f172a.svg" alt="AUTOPILOT Workshop at CVPR 2026"></a>
  <img src="https://img.shields.io/badge/Award-Best%20Student%20Paper-d97706.svg" alt="Best Student Paper Award">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License: MIT"></a>
</p>

<p align="center">
  <img src="docs/static/images/concept.png" alt="NeoAD concept: a human driver's physical common sense and embodied safety and comfort sense, next to NeoAD's machine versions, large-model reasoning that highlights salient agents and a robustness map that encodes risk, smoothness and uncertainty" width="900">
</p>

## News

- **Jun 2026**: 🏆 NeoAD received the **Best Student Paper Award** at the [AUTOPILOT Workshop](https://www.autopilot-cvpr.net/) at CVPR 2026.
- **Jun 2026**: NeoAD was presented as an **oral** at AUTOPILOT @ CVPR 2026 (June 3, Denver, Colorado).
- The paper is published in the CVPR 2026 Workshops proceedings, pp. 695–706: [paper](https://openaccess.thecvf.com/content/CVPR2026W/AUTOPILOT/papers/Wang_Drive_Like_Humans_Plan_Like_Machines_An_Explicit_Sense_and_CVPRW_2026_paper.pdf), [supplementary](https://openaccess.thecvf.com/content/CVPR2026W/AUTOPILOT/supplemental/Wang_Drive_Like_Humans_CVPRW_2026_supplemental.pdf), [project page](https://summer72wang.github.io/NeoAD/).

## Abstract

Humans master driving after only a few trials by blending two complementary faculties: physical common sense, the intuitive grasp of which objects and motions matter in a glance; and safety, comfort awareness, the embodied sense of speed, curvature, and smoothness that guides continuous control. Modern end-to-end (E2E) planners learn such priors only implicitly from data, leaving them fragile under distribution shifts and long-tail events. We introduce NeoAD, an explicit-sense autonomous driving framework that internalizes human-like intuition and safety awareness as first-class, auditable planning tokens. At the same time, autonomous systems possess representational advantages that humans do not, most notably the Bird's-Eye-View (BEV) representation, which provides a global, top-down spatial context ideal for planning. NeoAD integrates human-inspired inductive priors with machine-level computational advantages to achieve safe, robust, and interpretable autonomous planning. NeoAD exhibits strong scaling efficiency with low-resolution BEV inputs, achieving an average L2 error of 0.12, representing a 5–6× improvement over existing baselines. With higher-resolution BEV features, the collision rate approaches zero, establishing state-of-the-art performance in open-loop evaluation on nuScenes while approaching the expert upper bound in closed-loop test.

## Method

<p align="center">
  <img src="docs/static/images/overview.jpg" alt="NeoAD pipeline: the Cosmos MLLM turns the front camera image into a common-sense JSON and attention objects; six-view images, CAN bus and map go through a BEV backbone to BEAM tokens; a robustness map built from safety-oriented temporal logic and a transformer decoder produce the predicted waypoints" width="900">
</p>

NeoAD adds two explicit signals to the BEAM features (**B**EV, **E**go state, **A**gents, **M**ap):

- **Common-sense attention (physical common sense).** [Cosmos-Reason1](https://github.com/nvidia-cosmos/cosmos-reason1) reads the front-camera keyframe under a strict prompt schema and returns a categorical JSON tuple *CS* = {*S*, *I*, *O*, *X*, *D*}: scene context, infrastructure, attention objects, risk factors and driving recommendations. The attention objects are matched to BEV agents and marked in the agent mask (0 padding, 1 agent, 2 attention object).
- **Robustness map (safety and comfort sense).** Directional clearance requirements are written in signal temporal logic, φ = □<sub>[t₁,t₂]</sub>(d<sub>front</sub> ≥ δ<sub>front</sub> ∧ d<sub>left</sub> ≥ δ<sub>side</sub> ∧ d<sub>right</sub> ≥ δ<sub>side</sub> ∧ d<sub>rear</sub> ≥ δ<sub>rear</sub>). Their quantitative robustness at every BEV position gives a continuous safety field, with extra weight on attention objects, which is distilled into a robustness token.
- **Token fusion and planning.** Map and robustness features are gated into the BEV tokens; a planner query (ego track, recent trajectory, navigation command) cross-attends to them, and a regression head predicts a 3 s, 6-waypoint trajectory, trained with an L1 displacement loss and collision losses.

## Results

NeoAD-Tiny uses 50×50 BEV features and NeoAD-Base uses 200×200, both on nuScenes.

- **0.12 m average L2** for NeoAD-Tiny, against 0.65 m for VAD-Tiny and 0.77 m for UniAD-Tiny (a 5–6× reduction).
- **0.00% collision rate** for NeoAD-Base at 1, 2 and 3 s (open loop).
- **0.94 closed-loop driving score**, against 0.95 for expert replay, with the highest no-collision rate (0.97) of the tested planners.
- **10% of the training data** is enough for NeoAD-Tiny (0.16 m average L2) to beat UniAD and VAD trained on all of it.

**Open-loop planning on nuScenes** (selected rows: UniAD and VAD, plus the two planners with the lowest average L2 in each category; full table in the paper and on the [project page](https://summer72wang.github.io/NeoAD/#results)):

| Planner | Type | L2 1s | L2 2s | L2 3s | **L2 Avg** | Coll. 1s | Coll. 2s | Coll. 3s | **Coll. Avg** |
|---|---|---|---|---|---|---|---|---|---|
| UniAD-Tiny | Learning-based | 0.32 | 0.71 | 1.29 | 0.77 | 0.70 | 0.37 | 0.86 | 0.64 |
| VAD-Tiny | Learning-based | 0.36 | 0.62 | 0.96 | 0.65 | 0.07 | 0.19 | 0.39 | 0.25 |
| SparseAD | Learning-based | 0.15 | 0.31 | 0.56 | 0.34 | 0.00 | 0.04 | 0.15 | 0.06 |
| SSR | Learning-based | 0.18 | 0.36 | 0.63 | 0.39 | 0.01 | 0.04 | 0.12 | 0.06 |
| Reasoning-VLA | Language-enhanced | 0.05 | 0.19 | 0.41 | 0.22 | 0.02 | 0.06 | 0.13 | 0.07 |
| FasionAD++ | Language-enhanced | 0.13 | 0.26 | 0.45 | 0.28 | 0.05 | 0.08 | 0.15 | 0.09 |
| DriveDreamer | World model | – | – | – | 0.29 | – | – | – | 0.15 |
| EMMA | World model | 0.14 | 0.29 | 0.54 | 0.32 | – | – | – | – |
| **NeoAD-Tiny** | Ours | **0.04** | **0.11** | **0.21** | **0.12** | 0.02 | 0.02 | 0.22 | 0.08 |
| **NeoAD-Base** | Ours | 0.13 | 0.28 | 0.44 | 0.28 | **0.00** | **0.00** | **0.00** | **0.00** |

L2 error in meters, collision rate in percent; lower is better.

**Closed-loop evaluation** (NAVSIM-style non-reactive simulation, 850 nuScenes scenes, 3 s horizon) and **ablation** (NeoAD-Tiny):

| Method | NC ↑ | DAC ↑ | TTC ↑ | EP ↑ | Comf ↑ | Score ↑ |
|---|---|---|---|---|---|---|
| *Expert replay* | *0.93* | *1.00* | *0.86* | *1.00* | *0.96* | *0.95* |
| Constant velocity | 0.86 | 1.00 | 1.00 | 0.00 | 1.00 | 0.71 |
| Constant acceleration | 0.86 | 1.00 | 1.00 | 0.00 | 1.00 | 0.71 |
| Centerline | 0.90 | 1.00 | 0.82 | 0.96 | 0.85 | 0.92 |
| Car-following | 0.85 | 0.93 | 0.96 | 0.18 | 1.00 | 0.73 |
| **NeoAD-Tiny** | **0.97** | 0.98 | 0.83 | **1.00** | 0.75 | **0.94** |

| Variant | Cosmos attention | Robustness map | L2 Avg (m) | Coll. Avg (%) | NC | EP | Score |
|---|:-:|:-:|---|---|---|---|---|
| A | | | 0.12 | 0.26 | 0.93 | 0.63 | 0.85 |
| B | ✓ | | 0.12 | 0.20 | 0.95 | 0.96 | 0.92 |
| C | | ✓ | 0.12 | 0.16 | 0.90 | 0.79 | 0.87 |
| **D (NeoAD)** | ✓ | ✓ | 0.12 | **0.08** | **0.97** | **1.00** | **0.94** |

As the paper notes, near-zero open-loop collision rates reflect conservative planning and the sparsity of the dataset rather than perfect safety.

<p align="center">
  <img src="docs/static/images/scaling.png" alt="Average L2 error and collision rate of UniAD, VAD and NeoAD against training data fraction, for 50 by 50 and 200 by 200 BEV features; NeoAD is lowest in both" width="820"><br>
  <sub>Scaling with training data (10–100%) and BEV resolution (dashed: 50×50, solid: 200×200).</sub>
</p>

## Qualitative Results

<p align="center">
  <img src="docs/static/images/waypoints.jpg" alt="Six BEV scenes with the ego vehicle, ground-truth and predicted trajectories: parking lot, turn behind a lead vehicle, waiting for pedestrians, cut-in vehicle, passing pedestrians and a parked car, decelerating before an intersection" width="900"><br>
  <sub>Predicted waypoints (pink) against ground truth (green).</sub>
</p>

<p align="center">
  <img src="docs/static/images/cosmos_attention.jpg" alt="Six camera views where Cosmos labels a vehicle as the attention agent, and the robustness map where that agent has a stronger red contour" width="900"><br>
  <sub>Cosmos identifies the attention agent, which is carried into the robustness map.</sub>
</p>

<p align="center">
  <img src="docs/static/images/robustness_maps.jpg" alt="Robustness maps for three scenes over five time steps; blue is safe, red is unsafe, attention agents carry larger contours" width="900"><br>
  <sub>Robustness maps over five time steps in three scenes.</sub>
</p>

## Getting Started

- [Installation](docs/install.md): the `neoad` environment (Python 3.9, PyTorch 2.0.1, mmdet3d 1.0.0rc6) and a separate `cosmos-reason1` environment (Python 3.10)
- [Prepare Dataset](docs/prepare_dataset.md): nuScenes v1.0, CAN bus expansion, BEVFormer checkpoints
- [Run and Eval](docs/getting_started.md): feature extraction, training, scenario-wise evaluation and ablations
- [BEAM feature format](docs/BEAM_FEATURES.md)

The pipeline in brief (see [getting_started.md](docs/getting_started.md) for the full commands and the NeoAD-Base variant):

```bash
# 1. Common sense: Cosmos-Reason1 responses (cosmos-reason1 env), then attention-object annotations
python tools/save_cosmos_json.py
python tools/filter_cosmos_anns.py --nuscenes-root data/nuscenes --cosmos-json-dir outputs/cosmos_json \
  --out-dir outputs/filtered_anns --camera-channel CAM_FRONT

# 2. BEAM features (NeoAD-Tiny, 50x50 BEV)
python tools/extract_beam.py projects/configs/bevformer/bevformer_tiny.py ckpts/bevformer_tiny_epoch_24.pth \
  --export-beam --beam-out-dir outputs/beam_features_tiny \
  --cfg-options model.export_beam=True model.beam_out_dir=outputs/beam_features_tiny \
                model.motion_head=None model.occ_head=None model.planning_head=None

# 3. Safety: robustness map tokens
python tools/extract_robustness.py

# 4. Train the planner with robustness-token fusion
python tools/train_planner.py --nusc-dataroot data/nuscenes --nusc-version v1.0-trainval \
  --train-info-pkl data/nuscenes/nuscenes_infos_temporal_train.pkl \
  --val-info-pkl data/nuscenes/nuscenes_infos_temporal_val.pkl \
  --planning-steps 6 --batch-size 4 --epochs 50 --lr 2e-4 --save-interval 5 --fuse-map-robust --amp \
  --train-fraction 1.0 --beam-dir outputs/beam_features_tiny --robust-dir outputs/robustness_results \
  --work-dir work_dirs/planner_tiny
```

With precomputed features, NeoAD-Tiny trains in about 25 s per epoch (about 20 minutes for 50 epochs) on 8 RTX 4090 GPUs; NeoAD-Base takes about 4 minutes per epoch.

## Repository Structure

```
NeoAD/
├── projects/                 # mmdet3d plugin (BEVFormer backbone, planning heads, datasets) and configs
├── tools/                    # data conversion, Cosmos extraction, BEAM export, robustness map,
│                             # planner training, scenario evaluation, ablations, visualization
├── cosmos-reason1/           # Cosmos-Reason1 (run in its own environment)
├── docs/                     # installation, dataset and usage guides; project page (index.html)
├── requirements.txt          # neoad environment
└── requirements_cosmos.txt   # cosmos-reason1 environment
```

## Citation

```bibtex
@InProceedings{Wang_2026_CVPR,
    author    = {Wang, Xia and An, Ziyan and Zhang, Yuhang and Ma, Meiyi and Work, Daniel B. and Sprinkle, Jonathan},
    title     = {Drive Like Humans, Plan Like Machines: An Explicit Sense and Safety Aware Autonomous Driving Framework},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) Workshops},
    month     = {June},
    year      = {2026},
    pages     = {695-706}
}
```

## Acknowledgements

This work was supported in part by the National Science Foundation (NSF) under Grant Nos. 2151500, 2434400, 2135579, and 2443803; by the United States Department of Transportation (USDOT) under Grant No. 693JJ22140000Z44ATNREG3202; and by the Lacy-Fischer Interdisciplinary Research Grant (PI: Xia Wang). Any opinions, findings, and conclusions or recommendations expressed in this material are those of the authors and do not necessarily reflect the views of the National Science Foundation.

NeoAD builds on [BEVFormer](https://github.com/fundamentalvision/BEVFormer), [UniAD](https://github.com/OpenDriveLab/UniAD), [Cosmos-Reason1](https://github.com/nvidia-cosmos/cosmos-reason1), [MMDetection3D](https://github.com/open-mmlab/mmdetection3d) and the [nuScenes](https://www.nuscenes.org/) dataset. We thank their authors.

## License

MIT (see [LICENSE](LICENSE)).
