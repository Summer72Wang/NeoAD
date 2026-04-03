# Getting Started

This guide walks you through the feature extraction and training process for NeoAD.

## 1. Feature Extraction

### 1.1 Extract COSMOS Response

Extract the COSMOS (large-model reasoning) responses, you need to use cosmos-reason1 conda env.

```bash
python tools/save_cosmos_json.py
```

### 1.2 Get Filtered Annotations

Filter the COSMOS annotations for specific camera channels:

```bash
python tools/filter_cosmos_anns.py \
  --nuscenes-root data/nuscenes \
  --cosmos-json-dir outputs/cosmos_json \
  --out-dir outputs/filtered_anns \
  --camera-channel CAM_FRONT
```

### 1.3 Get BEV Beam Features

Extract BEV (Bird's-Eye-View) beam features. Choose one of the following options based on your BEV resolution:

#### BEV 50×50 (Tiny Model)

```bash
python tools/extract_beam.py projects/configs/bevformer/bevformer_tiny.py ckpts/bevformer_tiny_epoch_24.pth \
  --export-beam \
  --beam-out-dir outputs/beam_features_tiny \
  --cfg-options model.export_beam=True \
               model.beam_out_dir=outputs/beam_features_tiny \
               model.motion_head=None \
               model.occ_head=None \
               model.planning_head=None
```

#### BEV 200×200 (Base Model)

```bash
python tools/extract_beam.py projects/configs/bevformer/bevformer_base.py ckpts/bevformer_r101_dcn_24ep.pth \
  --export-beam \
  --beam-out-dir outputs/beam_features_base \
  --cfg-options model.export_beam=True \
               model.beam_out_dir=outputs/beam_features_base \
               model.motion_head=None \
               model.occ_head=None \
               model.planning_head=None
```

### 1.4 Get Robustness Map Tokens

Extract robustness map tokens for safety awareness:

```bash
python tools/extract_robustness.py
```

## 2. Training

### NeoAD-Tiny (BEV 50*50)

```bash
python tools/train_planner.py   --nusc-dataroot data/nuscenes   --nusc-version v1.0-trainval   --train-info-pkl data/nuscenes/nuscenes_infos_temporal_train.pkl   --val-info-pkl   data/nuscenes/nuscenes_infos_temporal_val.pkl   --planning-steps 6   --batch-size 4   --epochs 50   --lr 2e-4   --save-interval 5   --fuse-map-robust   --amp   --train-fraction 1.0   --beam-dir outputs/beam_features_tiny   --robust-dir outputs/robustness_results   --work-dir work_dirs/planner_tiny
```

### NeoAD-Base (BEV 200*200)

```bash
python tools/train_planner.py   --nusc-dataroot data/nuscenes   --nusc-version v1.0-trainval   --train-info-pkl data/nuscenes/nuscenes_infos_temporal_train.pkl   --val-info-pkl   data/nuscenes/nuscenes_infos_temporal_val.pkl   --planning-steps 6   --batch-size 4   --epochs 50   --lr 2e-4   --save-interval 5   --fuse-map-robust   --amp   --train-fraction 1.0   --beam-dir outputs/beam_features_base   --robust-dir outputs/robustness_results   --work-dir work_dirs/planner_base
```

### Note: Change ''--train-fraction'' to train model on 10%, 20%, 50, 100% training set data, using 0.1, 0.2, 0.5, 1.0 respectively. Use ''--fuse-map-robust'' means turn on robustness token fusion, remove this parameter to train planner only beased on BEAM features.

## 2. Other Experiments

### Scenario-Specialized Evaluation

```bash
python tools/extract_scenario_tokens_from_val_infos.py
```

```bash
python tools/eval_scenario_splits.py --checkpoint work_dirs/planner_tiny/epoch_50.pth # change to the checkpoint you want to eval
```


### Ablation Studies

```bash
python tools/remove_cosmos_from_beam.py # remove cosmos from beam
```

```bash
python tools/extract_robustness.py --beam-dir outputs/beam_features_tiny_remove_cosmos   --out-dir outputs/robustness_results_remove_cosmos # build robust on beam which excludes cosmos
```

#### A. BEAM-Only

```bash
python tools/train_planner.py   --nusc-dataroot data/nuscenes   --nusc-version v1.0-trainval   --train-info-pkl data/nuscenes/nuscenes_infos_temporal_train.pkl   --val-info-pkl   data/nuscenes/nuscenes_infos_temporal_val.pkl   --planning-steps 6   --batch-size 4   --epochs 50   --lr 2e-4   --save-interval 5   --amp   --train-fraction 1.0   --beam-dir outputs/beam_features_tiny_remove_cosmos   --work-dir work_dirs/planner_tiny_A
```

#### B. +Cosmos Attn

```bash
python tools/train_planner.py   --nusc-dataroot data/nuscenes   --nusc-version v1.0-trainval   --train-info-pkl data/nuscenes/nuscenes_infos_temporal_train.pkl   --val-info-pkl   data/nuscenes/nuscenes_infos_temporal_val.pkl   --planning-steps 6   --batch-size 4   --epochs 50   --lr 2e-4   --save-interval 5   --amp   --train-fraction 1.0   --beam-dir outputs/beam_features_tiny   --work-dir work_dirs/planner_tiny_B
```

#### C. +Robust Map

```bash
python tools/train_planner.py   --nusc-dataroot data/nuscenes   --nusc-version v1.0-trainval   --train-info-pkl data/nuscenes/nuscenes_infos_temporal_train.pkl   --val-info-pkl   data/nuscenes/nuscenes_infos_temporal_val.pkl   --planning-steps 6   --batch-size 4   --epochs 50   --lr 2e-4   --save-interval 5   --fuse-map-robust   --amp   --train-fraction 1.0   --beam-dir outputs/beam_features_tiny_remove_cosmos   --robust-dir outputs/robustness_results_remove_cosmos   --work-dir work_dirs/planner_tiny_c
```

#### D. Full NeoAD

```bash
python tools/train_planner.py   --nusc-dataroot data/nuscenes   --nusc-version v1.0-trainval   --train-info-pkl data/nuscenes/nuscenes_infos_temporal_train.pkl   --val-info-pkl   data/nuscenes/nuscenes_infos_temporal_val.pkl   --planning-steps 6   --batch-size 4   --epochs 50   --lr 2e-4   --save-interval 5   --fuse-map-robust   --amp   --train-fraction 1.0   --beam-dir outputs/beam_features_tiny   --robust-dir outputs/robustness_results   --work-dir work_dirs/planner_tiny
```

