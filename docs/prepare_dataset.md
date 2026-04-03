

# NuScenes
Download nuScenes V1.0 full dataset data and CAN bus expansion data from nuScenes org website.


**Download CAN bus expansion**
```
# download 'can_bus.zip'
unzip can_bus.zip 
# move can_bus to data dir
```

**Prepare nuScenes data**

*We genetate custom annotation files which are different from mmdet3d's*
```
python tools/create_data.py nuscenes --root-path ./data/nuscenes --out-dir ./data/nuscenes --extra-tag nuscenes --version v1.0 --canbus ./data
```

Using the above code will generate `nuscenes_infos_temporal_{train,val}.pkl`.
Or, directly download:
```
cd UniAD/data/nuscenes
wget nuscenes_infos_temporal_train.pkl # train_infos
wget nuscenes_infos_temporal_val.pkl # val_infos find link in uniad github
```


**Prepare checkpoints**

```
cd neoad
mkdir ckpts
cd ckpts & wget r101_dcn_fcos3d_pretrain.pth / bevformer_tiny_epoch_24.pth / bevformer_r101_dcn_24ep.pth # find link in bevformer github
```



**Folder structure**
```
neoad
├── projects/
├── tools/
├── ckpts/
│   ├── r101_dcn_fcos3d_pretrain.pth
│   ├── bevformer_tiny_epoch_24.pth
│   ├── bevformer_r101_dcn_24ep.pth
├── data/
│   ├── can_bus/
│   ├── nuscenes/
│   │   ├── maps/
│   │   ├── samples/
│   │   ├── sweeps/
|   |   ├── v1.0-trainval/
|   |   ├── nuscenes_infos_temporal_train.pkl
|   |   ├── nuscenes_infos_temporal_val.pkl
```
