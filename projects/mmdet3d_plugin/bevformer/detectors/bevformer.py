
import torch
from mmcv.runner import force_fp32, auto_fp16, get_dist_info
from mmdet.models import DETECTORS
from mmdet3d.core import bbox3d2result
from mmdet3d.models.detectors.mvx_two_stage import MVXTwoStageDetector
from projects.mmdet3d_plugin.models.utils.grid_mask import GridMask
import time
import copy
import numpy as np
import os
import re  # For timestamp parsing from filenames
import mmdet3d
import uuid
import json
from PIL import Image
from pyquaternion import Quaternion
from nuscenes.nuscenes import NuScenes
from nuscenes.map_expansion.map_api import NuScenesMap
from projects.mmdet3d_plugin.models.utils.bricks import run_time



@DETECTORS.register_module()
class BEVFormer(MVXTwoStageDetector):
    """BEVFormer.
    Args:
        video_test_mode (bool): Decide whether to use temporal information during inference.
    """

    def __init__(self,
                 use_grid_mask=False,
                 pts_voxel_layer=None,
                 pts_voxel_encoder=None,
                 pts_middle_encoder=None,
                 pts_fusion_layer=None,
                 img_backbone=None,
                 pts_backbone=None,
                 img_neck=None,
                 pts_neck=None,
                 pts_bbox_head=None,
                 img_roi_head=None,
                 img_rpn_head=None,
                 train_cfg=None,
                 test_cfg=None,
                 pretrained=None,
                 video_test_mode=False,
                 # BEAM export flags
                 export_beam=False,
                 beam_out_dir='./beam_features',
                 beam_agents_k=60,
                 beam_map_layers=(
                     'drivable_area',
                     'lane',
                     'road_segment',
                     'road_divider',
                     'pedestrian_crossing',
                     'stop_line',
                     'carpark_area',
                 ),
                 beam_backward_compat_bev_npy=True,
                 # NuScenes map access (optional, for map raster export)
                 nusc_dataroot='data/nuscenes',
                 nusc_version='v1.0-trainval',
                 # UniAD heads
                 motion_head=None,
                 occ_head=None,
                 planning_head=None,
                 beam_export_cam_front_npy=False,
                 ):

        super(BEVFormer,
              self).__init__(pts_voxel_layer, pts_voxel_encoder,
                             pts_middle_encoder, pts_fusion_layer,
                             img_backbone, pts_backbone, img_neck, pts_neck,
                             pts_bbox_head, img_roi_head, img_rpn_head,
                             train_cfg, test_cfg, pretrained)
        self.grid_mask = GridMask(
            True, True, rotate=1, offset=False, ratio=0.5, mode=1, prob=0.7)
        self.use_grid_mask = use_grid_mask
        self.fp16_enabled = False

        # BEAM export configuration
        self.export_beam = export_beam
        self.beam_out_dir = beam_out_dir
        self.beam_agents_k = beam_agents_k
        # ensure tuple/list for layers
        self.beam_map_layers = list(beam_map_layers) if beam_map_layers is not None else []
        self.beam_backward_compat_bev_npy = beam_backward_compat_bev_npy
        # nuscenes handles
        self.nusc_dataroot = nusc_dataroot
        self.nusc_version = nusc_version
        self._nusc = None
        self._nusc_maps = {}
        # One-time basename → timestamp index for sample_data filenames
        self._sd_basename_to_ts = None

        # temporal
        self.video_test_mode = video_test_mode
        self.prev_frame_info = {
            'prev_bev': None,
            'scene_token': None,
            'prev_pos': 0,
            'prev_angle': 0,
            'prev_timestamp': None,
            'prev_speed_xy': 0.0,
            'prev_heading_rad': None,
        }
        
        # BEAM export cam front flag
        self.beam_export_cam_front_npy = beam_export_cam_front_npy
        
        # UniAD heads initialization
        if motion_head is not None:
            from mmdet.models import build_head
            self.motion_head = build_head(motion_head)
        else:
            self.motion_head = None

        if occ_head is not None:
            from mmdet.models import build_head
            self.occ_head = build_head(occ_head)
        else:
            self.occ_head = None

        if planning_head is not None:
            from mmdet.models import build_head
            self.planning_head = build_head(planning_head)
        else:
            self.planning_head = None

    def _get_global_center_and_yaw(self, meta0):
        """
        Returns (cx, cy, yaw_deg) in NuScenes GLOBAL frame for the current frame.
        Will raise RuntimeError if pose can't be resolved.
        """
        def _yaw_deg(q):
            # q can be (w,x,y,z) or (x,y,z,w)
            q = np.array(q, dtype=np.float64).ravel()
            if q.size != 4:
                return 0.0
            try:
                quat = Quaternion(q[0], q[1], q[2], q[3])
            except Exception:
                quat = Quaternion(q[3], q[0], q[1], q[2])
            # Yaw extraction assuming +x forward, +y left, +z up (nuScenes)
            # Convert quaternion to yaw (rotation around z)
            # yaw = atan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))
            w, x, y, z = quat.w, quat.x, quat.y, quat.z
            yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
            return float(np.degrees(yaw))

        # 1) Prefer lidar2global
        lt = meta0.get('lidar2global_translation', None)
        lr = meta0.get('lidar2global_rotation', None)
        if lt is not None and lr is not None:
            return float(lt[0]), float(lt[1]), _yaw_deg(lr)

        # 2) Fallback ego2global
        et = meta0.get('ego2global_translation', None)
        er = meta0.get('ego2global_rotation', None)
        if et is not None and er is not None:
            return float(et[0]), float(et[1]), _yaw_deg(er)

        # 3) nuScenes API by sample token
        if self._nusc is None:
            try:
                self._nusc = NuScenes(version=self.nusc_version, dataroot=self.nusc_dataroot, verbose=False)
            except Exception:
                pass
        if self._nusc is not None:
            samp_tok = meta0.get('token', None) or meta0.get('sample_token', None)
            if isinstance(samp_tok, str):
                try:
                    sample = self._nusc.get('sample', samp_tok)
                    sd = self._nusc.get('sample_data', sample['data']['LIDAR_TOP'])
                    ego = self._nusc.get('ego_pose', sd['ego_pose_token'])
                    t, r = ego['translation'], ego['rotation']
                    return float(t[0]), float(t[1]), _yaw_deg(r)
                except Exception:
                    pass

            # 4) scene_token + frame_idx fallback
            sc_tok = meta0.get('scene_token', None)
            frame_idx = int(meta0.get('frame_idx', 0)) if meta0.get('frame_idx', None) is not None else 0
            if isinstance(sc_tok, str):
                try:
                    scene = self._nusc.get('scene', sc_tok)
                    cur = scene['first_sample_token']
                    for _ in range(frame_idx):
                        nxt = self._nusc.get('sample', cur)['next']
                        if nxt == '':
                            break
                        cur = nxt
                    sample = self._nusc.get('sample', cur)
                    sd = self._nusc.get('sample_data', sample['data']['LIDAR_TOP'])
                    ego = self._nusc.get('ego_pose', sd['ego_pose_token'])
                    t, r = ego['translation'], ego['rotation']
                    return float(t[0]), float(t[1]), _yaw_deg(r)
                except Exception:
                    pass

        # 5) Never silently default to (0,0)
        raise RuntimeError("Could not resolve global center/yaw from img_metas; ensure dataset fills "
                           "lidar2global_* or provide sample/scene tokens.")

    # ----------------------------- Utilities (timestamps & poses) -----------------------------

    def _ensure_nusc(self):
        """Ensure NuScenes instance is initialized."""
        if self._nusc is None:
            try:
                self._nusc = NuScenes(version=self.nusc_version, dataroot=self.nusc_dataroot, verbose=False)
            except Exception:
                self._nusc = None
        return self._nusc is not None

    def _build_sd_basename_index(self):
        """Build a dictionary mapping CAM image basenames to sample_data timestamps (µs)."""
        if self._sd_basename_to_ts is not None:
            return
        if not self._ensure_nusc():
            self._sd_basename_to_ts = {}
            return
        idx = {}
        try:
            # Iterate over all sample_data entries
            for sd in self._nusc.sample_data:
                fn = sd.get('filename', '')
                if not fn:
                    continue
                base = os.path.basename(fn)
                ts = sd.get('timestamp', None)
                if ts is not None:
                    idx[base] = int(ts)
        except Exception:
            idx = {}
        self._sd_basename_to_ts = idx

    def _resolve_timestamp(self, meta0):
        """
        Return timestamp in microseconds (int) or None.
        Tries, in order:
          1) meta0['timestamp']
          2) NuScenes sample['timestamp'] via sample_token
          3) NuScenes sample_data['timestamp'] via sample['data'][CAM_FRONT or any]
          4) Parse µs from any CAM filename (13–16 digits)
          5) Lookup sample_data by filename basename (prebuilt index)
        """
        # 1) Already present
        ts = meta0.get('timestamp', None)
        if ts is not None:
            try:
                return int(ts)
            except Exception:
                pass

        # 2) NuScenes sample
        if self._ensure_nusc():
            samp_tok = meta0.get('token', None) or meta0.get('sample_token', None)
            if isinstance(samp_tok, str):
                try:
                    sample = self._nusc.get('sample', samp_tok)
                    ts = sample.get('timestamp', None)
                    if ts is not None:
                        return int(ts)
                except Exception:
                    pass
                # 3) Try sample_data via CAM_FRONT (preferred) or any camera
                try:
                    sample = self._nusc.get('sample', samp_tok)
                    data_dict = sample.get('data', {})
                    cam_key = 'CAM_FRONT' if 'CAM_FRONT' in data_dict else None
                    if cam_key is None:
                        # pick any CAM_* key
                        for k in data_dict.keys():
                            if k.startswith('CAM_'):
                                cam_key = k
                                break
                    if cam_key is not None:
                        sd_tok = data_dict[cam_key]
                        sd = self._nusc.get('sample_data', sd_tok)
                        ts = sd.get('timestamp', None)
                        if ts is not None:
                            return int(ts)
                except Exception:
                    pass

        # 4) Parse from filename(s)
        cand = meta0.get('img_filename') or meta0.get('img_filenames') or meta0.get('filename')
        candidates = []
        if isinstance(cand, (list, tuple)):
            candidates = [p for p in cand if isinstance(p, str)]
        elif isinstance(cand, str):
            candidates = [cand]

        for p in candidates:
            m = re.search(r'(\d{13,16})', p)
            if m:
                try:
                    return int(m.group(1))
                except Exception:
                    continue

        # 5) Lookup by basename in sample_data index
        if candidates:
            self._build_sd_basename_index()
            for p in candidates:
                base = os.path.basename(p)
                ts = self._sd_basename_to_ts.get(base, None)
                if ts is not None:
                    return int(ts)

        return None


    def extract_img_feat(self, img, img_metas, len_queue=None):
        """Extract features of images."""
        B = img.size(0)
        if img is not None:
            
            # input_shape = img.shape[-2:]
            # # update real input shape of each single img
            # for img_meta in img_metas:
            #     img_meta.update(input_shape=input_shape)

            if img.dim() == 5 and img.size(0) == 1:
                img.squeeze_()
            elif img.dim() == 5 and img.size(0) > 1:
                B, N, C, H, W = img.size()
                img = img.reshape(B * N, C, H, W)
            if self.use_grid_mask:
                img = self.grid_mask(img)

            img_feats = self.img_backbone(img)
            if isinstance(img_feats, dict):
                img_feats = list(img_feats.values())
        else:
            return None
        if self.with_img_neck:
            img_feats = self.img_neck(img_feats)

        img_feats_reshaped = []
        for img_feat in img_feats:
            BN, C, H, W = img_feat.size()
            if len_queue is not None:
                img_feats_reshaped.append(img_feat.view(int(B/len_queue), len_queue, int(BN / B), C, H, W))
            else:
                img_feats_reshaped.append(img_feat.view(B, int(BN / B), C, H, W))
        return img_feats_reshaped

    @auto_fp16(apply_to=('img'))
    def extract_feat(self, img, img_metas=None, len_queue=None):
        """Extract features from images and points."""

        img_feats = self.extract_img_feat(img, img_metas, len_queue=len_queue)
        
        return img_feats


    def forward_pts_train(self,
                          pts_feats,
                          gt_bboxes_3d,
                          gt_labels_3d,
                          img_metas,
                          gt_bboxes_ignore=None,
                          prev_bev=None):
        """Forward function'
        Args:
            pts_feats (list[torch.Tensor]): Features of point cloud branch
            gt_bboxes_3d (list[:obj:`BaseInstance3DBoxes`]): Ground truth
                boxes for each sample.
            gt_labels_3d (list[torch.Tensor]): Ground truth labels for
                boxes of each sampole
            img_metas (list[dict]): Meta information of samples.
            gt_bboxes_ignore (list[torch.Tensor], optional): Ground truth
                boxes to be ignored. Defaults to None.
            prev_bev (torch.Tensor, optional): BEV features of previous frame.
        Returns:
            dict: Losses of each branch.
        """

        outs = self.pts_bbox_head(
            pts_feats, img_metas, prev_bev)
        loss_inputs = [gt_bboxes_3d, gt_labels_3d, outs]
        losses = self.pts_bbox_head.loss(*loss_inputs, img_metas=img_metas)
        return losses

    def forward_dummy(self, img):
        dummy_metas = None
        return self.forward_test(img=img, img_metas=[[dummy_metas]])

    def forward(self, return_loss=True, **kwargs):
        """Calls either forward_train or forward_test depending on whether
        return_loss=True.
        Note this setting will change the expected inputs. When
        `return_loss=True`, img and img_metas are single-nested (i.e.
        torch.Tensor and list[dict]), and when `resturn_loss=False`, img and
        img_metas should be double nested (i.e.  list[torch.Tensor],
        list[list[dict]]), with the outer list indicating test time
        augmentations.
        """
        if return_loss:
            return self.forward_train(**kwargs)
        else:
            return self.forward_test(**kwargs)
    
    def obtain_history_bev(self, imgs_queue, img_metas_list):
        """Obtain history BEV features iteratively. To save GPU memory, gradients are not calculated.
        """
        self.eval()

        with torch.no_grad():
            prev_bev = None
            bs, len_queue, num_cams, C, H, W = imgs_queue.shape
            imgs_queue = imgs_queue.reshape(bs*len_queue, num_cams, C, H, W)
            img_feats_list = self.extract_feat(img=imgs_queue, len_queue=len_queue)
            for i in range(len_queue):
                img_metas = [each[i] for each in img_metas_list]
                if not img_metas[0]['prev_bev_exists']:
                    prev_bev = None
                # img_feats = self.extract_feat(img=img, img_metas=img_metas)
                img_feats = [each_scale[:, i] for each_scale in img_feats_list]
                prev_bev = self.pts_bbox_head(
                    img_feats, img_metas, prev_bev, only_bev=True)
            self.train()
            return prev_bev

    @auto_fp16(apply_to=('img', 'points'))
    def forward_train(self,
                      points=None,
                      img_metas=None,
                      gt_bboxes_3d=None,
                      gt_labels_3d=None,
                      gt_labels=None,
                      gt_bboxes=None,
                      img=None,
                      proposals=None,
                      gt_bboxes_ignore=None,
                      img_depth=None,
                      img_mask=None,
                      ):
        """Forward training function.
        Args:
            points (list[torch.Tensor], optional): Points of each sample.
                Defaults to None.
            img_metas (list[dict], optional): Meta information of each sample.
                Defaults to None.
            gt_bboxes_3d (list[:obj:`BaseInstance3DBoxes`], optional):
                Ground truth 3D boxes. Defaults to None.
            gt_labels_3d (list[torch.Tensor], optional): Ground truth labels
                of 3D boxes. Defaults to None.
            gt_labels (list[torch.Tensor], optional): Ground truth labels
                of 2D boxes in images. Defaults to None.
            gt_bboxes (list[torch.Tensor], optional): Ground truth 2D boxes in
                images. Defaults to None.
            img (torch.Tensor optional): Images of each sample with shape
                (N, C, H, W). Defaults to None.
            proposals ([list[torch.Tensor], optional): Predicted proposals
                used for training Fast RCNN. Defaults to None.
            gt_bboxes_ignore (list[torch.Tensor], optional): Ground truth
                2D boxes in images to be ignored. Defaults to None.
        Returns:
            dict: Losses of different branches.
        """
        
        len_queue = img.size(1)
        prev_img = img[:, :-1, ...]
        img = img[:, -1, ...]

        prev_img_metas = copy.deepcopy(img_metas)
        prev_bev = self.obtain_history_bev(prev_img, prev_img_metas)

        img_metas = [each[len_queue-1] for each in img_metas]
        if not img_metas[0]['prev_bev_exists']:
            prev_bev = None
        img_feats = self.extract_feat(img=img, img_metas=img_metas)
        losses = dict()
        losses_pts = self.forward_pts_train(img_feats, gt_bboxes_3d,
                                            gt_labels_3d, img_metas,
                                            gt_bboxes_ignore, prev_bev)

        losses.update(losses_pts)
        return losses

    def forward_test(self, img_metas, img=None, **kwargs):
        for var, name in [(img_metas, 'img_metas')]:
            if not isinstance(var, list):
                raise TypeError('{} must be a list, but got {}'.format(
                    name, type(var)))
        img = [img] if img is None else img

        # Scene switch handling (reset prev_bev; keep timestamps per-scene)
        if img_metas[0][0]['scene_token'] != self.prev_frame_info['scene_token']:
            # the first sample of each scene is truncated
            self.prev_frame_info['prev_bev'] = None
            self.prev_frame_info['prev_timestamp'] = None
            self.prev_frame_info['prev_speed_xy'] = 0.0
            self.prev_frame_info['prev_heading_rad'] = None
        # update idx
        self.prev_frame_info['scene_token'] = img_metas[0][0]['scene_token']

        # do not use temporal information
        if not self.video_test_mode:
            self.prev_frame_info['prev_bev'] = None

        # Ensure timestamp is populated before BEV head/kinematics
        ts = self._resolve_timestamp(img_metas[0][0])
        if ts is None:
            if not hasattr(self, '_warned_no_ts'):
                print("[WARN] Could not resolve timestamp for sample; kinematics may be zero. (Warn once)")
                self._warned_no_ts = True
        else:
            img_metas[0][0]['timestamp'] = int(ts)
            if not hasattr(self, '_debug_ts_once'):
                print(f"[DEBUG] Resolved timestamp (µs) = {ts} (scene={img_metas[0][0].get('scene_token','?')[:12]}...)")
                self._debug_ts_once = True

        # Get the delta of ego position and angle between two timestamps.
        tmp_pos = copy.deepcopy(img_metas[0][0]['can_bus'][:3])
        tmp_angle = copy.deepcopy(img_metas[0][0]['can_bus'][-1])
        # Preserve raw CAN bus before delta modification for export
        img_metas[0][0]['can_bus_raw'] = copy.deepcopy(img_metas[0][0]['can_bus'])
        if self.prev_frame_info['prev_bev'] is not None:
            img_metas[0][0]['can_bus'][:3] -= self.prev_frame_info['prev_pos']
            img_metas[0][0]['can_bus'][-1] -= self.prev_frame_info['prev_angle']
        else:
            img_metas[0][0]['can_bus'][-1] = 0
            img_metas[0][0]['can_bus'][:3] = 0

        new_prev_bev, bbox_results = self.simple_test(
            img_metas[0], img[0], prev_bev=self.prev_frame_info['prev_bev'], **kwargs)
        # During inference, we save the BEV features and ego motion of each timestamp.
        self.prev_frame_info['prev_pos'] = tmp_pos
        self.prev_frame_info['prev_angle'] = tmp_angle
        self.prev_frame_info['prev_bev'] = new_prev_bev
        return bbox_results

    def _load_gt_annotations_for_sample(self, sample_token):
        """Load ground truth annotations for a given sample token."""
        try:
            if not self._ensure_nusc():
                return []
            sample = self._nusc.get('sample', sample_token)
            sample_annotation_tokens = sample['anns']
            
            gt_annotations = []
            for ann_token in sample_annotation_tokens:
                ann = self._nusc.get('sample_annotation', ann_token)
                # Filter out annotations that are not in the detection classes
                if self._is_valid_detection_class(ann['category_name']):
                    gt_annotations.append(ann)
            
            return gt_annotations
        except Exception as e:
            if not hasattr(self, '_gt_annotations_warned'):
                print(f"[BEAM][GT] Error loading GT annotations: {e}")
                self._gt_annotations_warned = True
            return []
    
    def _is_valid_detection_class(self, category_name):
        """Check if category is valid for detection."""
        valid_classes = {
            'vehicle.car', 'vehicle.truck', 'vehicle.bus', 'vehicle.trailer',
            'vehicle.construction_vehicle', 'vehicle.motorcycle', 'vehicle.bicycle',
            'human.pedestrian.adult', 'human.pedestrian.child', 'human.pedestrian.police_officer',
            'human.pedestrian.construction_worker', 'movable_object.trafficcone',
            'movable_object.barrier', 'static_object.bicycle_rack'
        }
        return category_name in valid_classes
    
    def _quat_to_yaw(self, quat):
        """Convert quaternion to yaw angle."""
        from pyquaternion import Quaternion
        q = Quaternion(quat)
        return q.yaw_pitch_roll[0]
    
    def _category_to_class_id(self, category_name):
        """Convert NuScenes category to class ID."""
        category_map = {
            'vehicle.car': 0,
            'vehicle.truck': 1,
            'vehicle.bus': 2,
            'vehicle.trailer': 3,
            'vehicle.construction_vehicle': 4,
            'vehicle.motorcycle': 5,
            'vehicle.bicycle': 6,
            'human.pedestrian.adult': 7,
            'human.pedestrian.child': 8,
            'human.pedestrian.police_officer': 9,
            'human.pedestrian.construction_worker': 10,
            'movable_object.trafficcone': 11,
            'movable_object.barrier': 12,
            'static_object.bicycle_rack': 13
        }
        return category_map.get(category_name, 0)  # Default to car class

    def _match_cosmos_to_gt_agents(self, agents, agents_mask, filtered_anns, gt_annotations):
        """Match Cosmos attention objects to ground truth agents by token."""
        # Create a mapping from GT annotation tokens to agent indices
        gt_token_to_agent_idx = {}
        for i, gt_ann in enumerate(gt_annotations):
            gt_token_to_agent_idx[gt_ann['token']] = i
        
        # Convert agents_mask to int8
        agents_mask_int = agents_mask.astype(np.int8)
        
        # Match each Cosmos attention object to its corresponding GT agent
        matched_count = 0
        for cosmos_ann in filtered_anns:
            cosmos_token = cosmos_ann['token']
            if cosmos_token in gt_token_to_agent_idx:
                agent_idx = gt_token_to_agent_idx[cosmos_token]
                if agent_idx < len(agents_mask_int):
                    agents_mask_int[agent_idx] = 2  # Mark as attention
                    matched_count += 1
                    print(f"[BEAM][COSMOS] Matched Cosmos token {cosmos_token[:8]}... to GT agent {agent_idx}")
                else:
                    print(f"[BEAM][COSMOS] Warning: GT agent index {agent_idx} out of range")
            else:
                print(f"[BEAM][COSMOS] Warning: Cosmos token {cosmos_token[:8]}... not found in GT annotations")
        
        print(f"[BEAM][COSMOS] Successfully matched {matched_count}/{len(filtered_anns)} Cosmos objects to GT agents")
        return agents_mask_int

    def simple_test_pts(self, x, img_metas, prev_bev=None, rescale=False):
        """Test function"""
        outs = self.pts_bbox_head(x, img_metas, prev_bev=prev_bev)

        rank, _ = get_dist_info()
        export_beam = getattr(self, 'export_beam', False)
        if 'bev_embed' in outs:
            # outs['bev_embed'] shape: (B, H*W, C)
            bev_feat = outs['bev_embed'].detach().cpu().numpy()  # (B, 2500, 256)

            # Reshape to (B, H, W, C)
            H = self.pts_bbox_head.bev_h
            W = self.pts_bbox_head.bev_w
            bev_feat = bev_feat.reshape(1, H, W, bev_feat.shape[2])

            if rank == 0:
                # Remember current bev for export later after bboxes are formed
                self._last_bev_export = {
                    'bev': bev_feat[0],
                    'H': H,
                    'W': W,
                }
                # Prepare sample index now
                if not hasattr(self, '_sample_idx_init'):
                    self.sample_idx = 0
                    self._sample_idx_init = True
                    if export_beam:
                        print(f"[BEAM][DEBUG] Initialized sample_idx, export_beam={export_beam}")
        else:
            if not hasattr(self, '_bev_embed_warned'):
                print(f"[BEAM][WARN] 'bev_embed' not in outs. Keys: {list(outs.keys())}")
                self._bev_embed_warned = True

        bbox_list = self.pts_bbox_head.get_bboxes(
            outs, img_metas, rescale=rescale)
        bbox_results = [
            bbox3d2result(bboxes, scores, labels)
            for bboxes, scores, labels in bbox_list
        ]
        # After bboxes are available, perform BEAM export if requested
        rank, world_size = get_dist_info()
        export_beam = getattr(self, 'export_beam', False)
        has_bev_export = hasattr(self, '_last_bev_export')
        
        # Always print debug info (not just once)
        print(f"[BEAM][DEBUG] export_beam={export_beam}, rank={rank}, has_bev_export={has_bev_export}, sample_idx={getattr(self, 'sample_idx', 'NOT_SET')}")
        
        if not export_beam:
            if not hasattr(self, '_export_beam_false_warned'):
                print(f"[BEAM][ERROR] export_beam is False! Check config. model.export_beam should be True.")
                print(f"[BEAM][ERROR] Current export_beam value: {export_beam}")
                print(f"[BEAM][ERROR] model.export_beam attribute exists: {hasattr(self, 'export_beam')}")
                self._export_beam_false_warned = True
        if not has_bev_export:
            if not hasattr(self, '_bev_export_warned'):
                print(f"[BEAM][ERROR] has_bev_export is False! 'bev_embed' may not be in outs.")
                print(f"[BEAM][ERROR] outs keys: {list(outs.keys())}")
                self._bev_export_warned = True
        
        if export_beam and has_bev_export:
            print(f"[BEAM][DEBUG] ✅ Export condition met! Entering export block...", flush=True)
            try:
                print(f"[BEAM][DEBUG] Inside try block, starting export...", flush=True)
                if not hasattr(self, '_beam_export_started'):
                    print(f"[BEAM][DEBUG] Starting BEAM export...")
                    print(f"[BEAM][DEBUG] beam_out_dir={self.beam_out_dir}")
                    self._beam_export_started = True
                print(f"[BEAM][DEBUG] Step 1: Getting BEV features...")
                bev_feat = self._last_bev_export['bev']
                H = int(self._last_bev_export['H'])
                W = int(self._last_bev_export['W'])
                print(f"[BEAM][DEBUG] Step 2: BEV shape={bev_feat.shape}, H={H}, W={W}")
                global_idx = getattr(self, 'sample_idx', 0)
                print(f"[BEAM][DEBUG] Step 3: global_idx={global_idx}")
                out_dir = os.path.join(self.beam_out_dir, f"rank{rank:02d}")
                print(f"[BEAM][DEBUG] Step 4: Creating directory {out_dir}...")
                os.makedirs(out_dir, exist_ok=True)
                print(f"[BEAM][DEBUG] Step 5: Directory created, getting meta0...")
                meta0 = img_metas[0]
                print(f"[BEAM][DEBUG] Step 6: Got meta0, extracting cam_front_stem...")
                # Determine CAM_FRONT image filename stem for naming
                cam_front_stem = None
                export_cam_npy = getattr(self, 'beam_export_cam_front_npy', False)
                #print(f"[BEAM][DEBUG] beam_export_cam_front_npy = {export_cam_npy}")
                try:
                    img_list = meta0.get('img_filename') or meta0.get('img_filenames') or meta0.get('filename')
                    # print(f"[BEAM][DEBUG] img_list type: {type(img_list)}, content: {img_list}")
                    candidates = []
                    if isinstance(img_list, (list, tuple)):
                        candidates = [p for p in img_list if isinstance(p, str)]
                    elif isinstance(img_list, str):
                        candidates = [img_list]
                    # print(f"[BEAM][DEBUG] candidates: {candidates}")
                    for p in candidates:
                        if '/CAM_FRONT/' in p or 'CAM_FRONT' in p:
                            import os as _os
                            cam_front_stem = _os.path.splitext(_os.path.basename(p))[0]
                            # print(f"[BEAM][DEBUG] Found CAM_FRONT stem: {cam_front_stem}")
                            break
                except Exception as e:
                    # print(f"[BEAM][DEBUG] Exception in CAM_FRONT extraction: {e}")
                    cam_front_stem = None
                
                sample_token = meta0.get('sample_token') or meta0.get('token') or None
                timestamp = meta0.get('timestamp', None)
                if sample_token is not None:
                    base = str(sample_token)
                elif cam_front_stem is not None:
                    base = cam_front_stem
                elif timestamp is not None:
                    base = str(int(timestamp))
                else:
                    local_idx = getattr(self, '_local_export_idx', 0)
                    base = f"rank{rank:02d}_{local_idx:06d}"
                    self._local_export_idx = local_idx + 1
                beam_path_final = os.path.join(out_dir, f"{base}.npz")
                meta = {
                    'scene_token': meta0.get('scene_token', None),
                    'sample_token': meta0.get('token', meta0.get('sample_token', meta0.get('sample_idx', None))),
                    'timestamp': meta0.get('timestamp', None),
                    'frame_idx': meta0.get('frame_idx', None),
                    'bev_size': [H, W],
                    'frame': 'ego_vehicle',
                    'axis_convention': {'x': 'forward', 'y': 'left', 'z': 'up'},
                    'bev_layout': 'CHW',
                    'image_row_is_pos_y_down': True,
                }
                # Carry through absolute ego pose if present for reproducibility
                if meta0.get('ego2global_translation', None) is not None:
                    meta['ego2global_translation'] = list(meta0['ego2global_translation'])
                if meta0.get('ego2global_rotation', None) is not None:
                    meta['ego2global_rotation'] = list(meta0['ego2global_rotation'])
                if meta0.get('lidar2global_translation', None) is not None:
                    meta['lidar2global_translation'] = list(meta0['lidar2global_translation'])
                if meta0.get('lidar2global_rotation', None) is not None:
                    meta['lidar2global_rotation'] = list(meta0['lidar2global_rotation'])
                # Ensure pc_range is available in meta
                try:
                    pc_range = getattr(self.pts_bbox_head.bbox_coder, 'pc_range', None)
                    if pc_range is not None:
                        meta['pc_range'] = list(pc_range)
                except Exception:
                    pass
                try:
                    pc_range = getattr(self.pts_bbox_head.bbox_coder, 'pc_range', None)
                    if pc_range is not None:
                        meta['pc_range'] = list(pc_range)
                except Exception:
                    pass
                # Ego raw and embed prepared earlier in forward_test; recompute here similarly
                ego_raw = None
                if isinstance(meta0.get('can_bus_raw', None), (list, np.ndarray)):
                    ego_raw = np.asarray(meta0['can_bus_raw'], dtype=np.float32)
                elif isinstance(meta0.get('can_bus', None), (list, np.ndarray)):
                    ego_raw = np.asarray(meta0['can_bus'], dtype=np.float32)
                ego_embed = None
                try:
                    if ego_raw is not None:
                        transformer = getattr(self.pts_bbox_head, 'transformer', None)
                        if transformer is not None and hasattr(transformer, 'can_bus_mlp'):
                            # Match device and dtype to module parameters
                            p = next(transformer.can_bus_mlp.parameters())
                            dev = p.device
                            dtype = p.dtype
                            can_vec = torch.from_numpy(np.nan_to_num(ego_raw)).to(device=dev, dtype=dtype).unsqueeze(0)
                            with torch.no_grad():
                                ego_embed_t = transformer.can_bus_mlp(can_vec)
                            ego_embed = ego_embed_t.squeeze(0).detach().to(dtype=torch.float32).cpu().numpy()
                except Exception:
                    ego_embed = None
                if ego_raw is None:
                    ego_raw = np.zeros((18,), dtype=np.float32)
                if ego_embed is None:
                    ego_embed = np.zeros((256,), dtype=np.float32)
                # -------- Derived ego kinematics (µs → s) --------
                ego_kinematics = np.zeros((8,), dtype=np.float32)
                try:
                    can_delta = meta0.get('can_bus', None)  # delta x,y,yaw (and others) after our deltaing above
                    timestamp = meta0.get('timestamp', None)  # µs, ensured in forward_test

                    dtx = 0.0
                    dty = 0.0
                    dyaw = 0.0
                    speed_xy = 0.0
                    accel_xy = 0.0
                    yaw_rate = 0.0
                    dt = None

                    if isinstance(can_delta, (list, np.ndarray)):
                        can_delta = np.asarray(can_delta, dtype=np.float32)
                        dtx = float(can_delta[0]) if can_delta.shape[0] > 0 else 0.0
                        dty = float(can_delta[1]) if can_delta.shape[0] > 1 else 0.0
                        dyaw = float(can_delta[-1])

                        if (self.prev_frame_info['prev_timestamp'] is not None) and (timestamp is not None):
                            dt_us = float(timestamp - self.prev_frame_info['prev_timestamp'])
                            dt = dt_us / 1e6  # Convert microseconds to seconds
                            if dt > 1e-6:
                                dist = np.hypot(dtx, dty)
                                speed_xy = dist / dt
                                prev_speed = float(self.prev_frame_info.get('prev_speed_xy', 0.0))
                                accel_xy = (speed_xy - prev_speed) / dt
                                yaw_rate = dyaw / dt

                    # heading
                    heading_rad = None
                    if isinstance(meta0.get('can_bus_raw', None), (list, np.ndarray)):
                        raw = np.asarray(meta0['can_bus_raw'], dtype=np.float32)
                        if raw.shape[0] >= 2:
                            heading_rad = float(raw[-2])
                    if heading_rad is None and isinstance(meta0.get('can_bus', None), (list, np.ndarray)):
                        raw2 = np.asarray(meta0['can_bus'], dtype=np.float32)
                        if raw2.shape[0] >= 2:
                            heading_rad = float(raw2[-2])

                    sin_yaw = float(np.sin(heading_rad)) if heading_rad is not None else 0.0
                    cos_yaw = float(np.cos(heading_rad)) if heading_rad is not None else 1.0

                    ego_kinematics[:] = [dtx, dty, dyaw, speed_xy, accel_xy, yaw_rate, sin_yaw, cos_yaw]
                    if dt is not None:
                        meta['dt_s'] = dt
                    if heading_rad is not None:
                        meta['ego_yaw_rad'] = heading_rad

                    # Always update prev timestamp & speed for next frame (per scene)
                    if timestamp is not None:
                        self.prev_frame_info['prev_timestamp'] = int(timestamp)
                    self.prev_frame_info['prev_speed_xy'] = float(ego_kinematics[3])
                    self.prev_frame_info['prev_heading_rad'] = float(ego_kinematics[6])

                except Exception as e:
                    import traceback
                    print(f"[BEAM][WARN] Exception in ego kinematics computation: {e}")
                    print(traceback.format_exc())
                    # best effort update
                    if meta0.get('timestamp', None) is not None:
                        self.prev_frame_info['prev_timestamp'] = int(meta0['timestamp'])
                # Load ground truth annotations instead of BEVFormer predictions
                print(f"[BEAM][DEBUG] Step 7: Starting agents/GT section...")
                K = int(self.beam_agents_k) if hasattr(self, 'beam_agents_k') else 60
                F = 16
                agents = np.zeros((K, F), dtype=np.float32)
                agents_mask = np.zeros((K,), dtype=np.int32)  # Changed to int32 to support {0,1,2}
                print(f"[BEAM][DEBUG] Step 8: Initialized agents array shape={agents.shape}")
                
                # Try to import cosmos_beam helper once at the beginning
                # Use the same import method as the Cosmos integration section below
                ann_center_yaw_size_in_ego = None
                if not hasattr(self, '_cosmos_beam_imported'):
                    try:
                        from tools.cosmos_beam import ann_center_yaw_size_in_ego
                        self._cosmos_beam_ann_helper = ann_center_yaw_size_in_ego
                        print(f"[BEAM][DEBUG] Successfully imported ann_center_yaw_size_in_ego from tools.cosmos_beam")
                        self._cosmos_beam_imported = True
                    except ImportError as e:
                        print(f"[BEAM][WARN] Failed to import ann_center_yaw_size_in_ego: {e}")
                        print(f"[BEAM][WARN] Will use fallback transformation (may be less accurate)")
                        self._cosmos_beam_ann_helper = None
                        self._cosmos_beam_imported = True
                else:
                    ann_center_yaw_size_in_ego = getattr(self, '_cosmos_beam_ann_helper', None)
                
                # Get sample token from img_metas
                # Note: meta0 was already set earlier, but we need to handle nested structure
                if not isinstance(meta0, dict):
                    meta0 = img_metas[0].data[0] if hasattr(img_metas[0], 'data') else img_metas[0]
                
                # Try different ways to get sample token
                sample_token = meta0.get('sample_token')
                if sample_token is None:
                    sample_token = meta0.get('token')
                if sample_token is None:
                    sample_token = meta0.get('sample_idx')
                print(f"[BEAM][DEBUG] Step 9: sample_token={sample_token[:20] if sample_token else 'None'}...")
                
                gt_annotations = []  # Initialize outside the if block
                
                if sample_token:
                    # Load NuScenes instance to get ground truth annotations
                    if self._nusc is None:
                        self._nusc = NuScenes(version=self.nusc_version, dataroot=self.nusc_dataroot, verbose=False)
                    
                    # Get ground truth annotations for this sample
                    print(f"[BEAM][DEBUG] Step 10: Loading GT annotations...", flush=True)
                    gt_annotations = self._load_gt_annotations_for_sample(sample_token)
                    print(f"[BEAM][GT] Loaded {len(gt_annotations)} ground truth annotations for sample {sample_token[:8]}...", flush=True)
                    print(f"[BEAM][DEBUG] Step 11: GT annotations loaded, filling agents...", flush=True)
                    
                    # Fill agents with ground truth annotations
                    # First, get ego pose to transform GT annotations from global to ego frame
                    ego_pose_for_transform = None
                    if meta0.get('ego2global_translation') is not None and meta0.get('ego2global_rotation') is not None:
                        ego_pose_for_transform = {
                            'translation': meta0['ego2global_translation'],
                            'rotation': meta0['ego2global_rotation']
                        }
                    elif self._nusc is not None:
                        try:
                            sample = self._nusc.get('sample', sample_token)
                            sd_token = sample.get('data', {}).get('LIDAR_TOP')
                            if sd_token:
                                sd = self._nusc.get('sample_data', sd_token)
                                ego_pose_token = sd.get('ego_pose_token')
                                if ego_pose_token:
                                    ego_pose = self._nusc.get('ego_pose', ego_pose_token)
                                    ego_pose_for_transform = {
                                        'translation': ego_pose['translation'],
                                        'rotation': ego_pose['rotation']
                                    }
                        except Exception:
                            pass
                    
                    N = len(gt_annotations)
                    for i in range(min(K, N)):
                        ann = gt_annotations[i]
                        # GT annotations are in global coordinates, need to transform to ego frame
                        if ego_pose_for_transform is not None and ann_center_yaw_size_in_ego is not None:
                            # Transform from global to ego frame using cosmos_beam helper
                            try:
                                cx, cy, cz, yaw, w, l, h = ann_center_yaw_size_in_ego(ann, ego_pose_for_transform)
                            except Exception as e:
                                print(f"[BEAM][WARN] Transformation failed for agent {i}, using fallback: {e}")
                                # Fallback: use global coordinates
                                cx, cy, cz = ann['translation']
                                w, l, h = ann['size']
                                yaw = self._quat_to_yaw(ann['rotation'])
                        else:
                            # Fallback: use global coordinates (may cause matching issues)
                            cx, cy, cz = ann['translation']
                            w, l, h = ann['size']
                            yaw = self._quat_to_yaw(ann['rotation'])
                        
                        sin_yaw = np.sin(yaw)
                        cos_yaw = np.cos(yaw)
                        cls_id = self._category_to_class_id(ann['category_name'])
                        score = 1.0  # Ground truth has perfect confidence
                        vx, vy = 0.0, 0.0  # Ground truth doesn't have velocity
                        
                        agents[i] = [cx, cy, cz, w, l, h, yaw, sin_yaw, cos_yaw, vx, vy, score, cls_id, 0.0, 0.0, 0.0]
                        agents_mask[i] = 1  # Changed from True to 1 for int32 dtype
                    
                    print(f"[BEAM][GT] Filled {min(K, N)} agents from ground truth annotations", flush=True)
                else:
                    print(f"[BEAM][GT] No sample_token found, using empty agents", flush=True)

                print(f"[BEAM][DEBUG] Step 12: Starting Cosmos integration...", flush=True)
                # --- Cosmos attention integration with ground truth annotations ---
                try:
                    from tools.cosmos_beam import load_cosmos_filtered_for_meta, add_cosmos_attention_to_beam, build_ego_pose_from_ego_raw
                    cosmos_beam_available = True
                except ImportError:
                    print("[BEAM][DEBUG] tools.cosmos_beam not available, skipping Cosmos integration")
                    cosmos_beam_available = False

                # Cosmos integration (only if available)
                if cosmos_beam_available and sample_token:
                    # Load Cosmos filtered annotations for this sample
                    cosmos_filtered_dir = getattr(self, 'cosmos_filtered_dir', None) or os.environ.get('COSMOS_FILTERED_DIR')
                    if not cosmos_filtered_dir:
                        # Default to outputs/filtered_anns if not specified
                        cosmos_filtered_dir = 'outputs/filtered_anns'
                    
                    filtered_anns = []
                    if cosmos_filtered_dir and os.path.isdir(cosmos_filtered_dir):
                        # Try to use cam_front_stem first (most reliable)
                        if cam_front_stem is not None:
                            # Create a mock meta with the filename for cosmos_beam
                            mock_meta = {
                                'img_filename': f'samples/CAM_FRONT/{cam_front_stem}.jpg',
                                'filename': f'samples/CAM_FRONT/{cam_front_stem}.jpg',
                            }
                            filtered_anns = load_cosmos_filtered_for_meta(cosmos_filtered_dir, mock_meta)
                        else:
                            # Fallback to extracting from img_metas
                            meta0_for_cosmos = img_metas[0].data[0] if hasattr(img_metas[0], 'data') else img_metas[0]
                            filtered_anns = load_cosmos_filtered_for_meta(cosmos_filtered_dir, meta0_for_cosmos)
                    else:
                        if not hasattr(self, '_cosmos_dir_warned'):
                            print(f"[BEAM][COSMOS] Directory not found or not set: {cosmos_filtered_dir}")
                            self._cosmos_dir_warned = True
                    
                    if filtered_anns:
                        print(f"[BEAM][COSMOS] loaded {len(filtered_anns)} Cosmos attention objects")
                        
                        # Build ego_pose_row from metadata or ego_raw
                        ego_pose_row = None
                        # Try to get ego pose from metadata first
                        if meta0.get('ego2global_translation') is not None and meta0.get('ego2global_rotation') is not None:
                            ego_pose_row = {
                                'translation': list(meta0['ego2global_translation']),
                                'rotation': list(meta0['ego2global_rotation'])
                            }
                        elif ego_raw is not None:
                            # Build from ego_raw using cosmos_beam helper
                            ego_pose_row = build_ego_pose_from_ego_raw(ego_raw)
                        
                        if ego_pose_row is None:
                            print("[BEAM][COSMOS] Warning: Could not build ego_pose_row, skipping Cosmos matching")
                            agents_mask = agents_mask.astype(np.int32)
                        else:
                            # Use add_cosmos_attention_to_beam for spatial matching
                            agents_mask_bool = (agents_mask > 0).astype(bool)
                            agents_updated, agents_mask_updated, attn_mapping = add_cosmos_attention_to_beam(
                                agents=agents,
                                agents_mask_bool=agents_mask_bool,
                                ego_pose_row=ego_pose_row,
                                filtered_anns=filtered_anns,
                                pos_thresh_m=2.0  # 2m spatial threshold
                            )
                            agents = agents_updated
                            agents_mask = agents_mask_updated.astype(np.int32)  # Convert int8 to int32
                            attention_count = np.sum(agents_mask == 2)
                            print(f"[BEAM][COSMOS] Matched {attention_count} attention objects to agents (agents_mask=2)")
                    else:
                        agents_mask = agents_mask.astype(np.int32)  # Ensure int32 dtype for {0,1,2} support
                else:
                    agents_mask = agents_mask.astype(np.int32)  # Ensure int32 dtype for {0,1,2} support

                print(f"[BEAM][DEBUG] Step 13: Cosmos integration complete, starting map rasterization...", flush=True)
                # Map rasterization
                map_raster = None
                try:
                    # 0) Init NuScenes handles once
                    maps_dir = os.path.join(self.nusc_dataroot, 'maps')
                    if not os.path.isdir(maps_dir) and not hasattr(self, '_map_warned_missing_dir'):
                        print(f"[BEAM][map] maps dir missing: {maps_dir}")
                        self._map_warned_missing_dir = True
                    if self._nusc is None:
                        self._nusc = NuScenes(version=self.nusc_version, dataroot=self.nusc_dataroot, verbose=False)
                    # 1) Determine map name for this scene; fallback via sample_token; else zero-channels
                    scene_token = meta.get('scene_token')
                    if scene_token is None:
                        st = meta.get('sample_token')
                        if st is not None:
                            try:
                                scene_token = self._nusc.get('sample', st)['scene_token']
                            except Exception:
                                scene_token = None
                    requested = list(self.beam_map_layers) if hasattr(self, 'beam_map_layers') and self.beam_map_layers else []
                    if not requested:
                        requested = ['drivable_area','road_segment','road_divider','lane','ped_crossing','stop_line','carpark_area']
                    name_map = {
                        'pedestrian_crossing': 'ped_crossing',
                        'lane_divider': 'lane_divider',
                        'road_block': 'road_block',
                    }
                    layers_to_try = [name_map.get(ln, ln) for ln in requested]
                    # Filter to known valid layers for this devkit
                    VALID_LAYERS = {
                        'drivable_area','road_segment','road_block','lane','ped_crossing','walkway',
                        'stop_line','carpark_area','traffic_light','lane_divider','road_divider'
                    }
                    layers_to_try = [ln for ln in layers_to_try if ln in VALID_LAYERS]
                    if scene_token is not None:
                        scene = self._nusc.get('scene', scene_token)
                        log = self._nusc.get('log', scene['log_token'])
                        map_name = log['location']
                        if map_name not in self._nusc_maps:
                            self._nusc_maps[map_name] = NuScenesMap(dataroot=self.nusc_dataroot, map_name=map_name)
                        nusc_map = self._nusc_maps[map_name]
                        # 2) Global center + yaw in degrees
                        cx, cy, yaw_deg = self._get_global_center_and_yaw(meta0)
                        # 3) Extent & canvas resolution (width,height)
                        pc_range = meta.get('pc_range', None)
                        if pc_range is None:
                            pc_range = getattr(self.pts_bbox_head.bbox_coder, 'pc_range', None)
                        if pc_range is not None:
                            x_min, y_min, _, x_max, y_max, _ = pc_range
                            width_m = (x_max - x_min)
                            height_m = (y_max - y_min)
                            # integer canvas size used for all calls (define early for fallbacks)
                            W_i, H_i = int(W), int(H)
                            # 5) Query all layers in one call; normalize to (H, W, C)
                            try:
                                mask_all = nusc_map.get_map_mask(
                                    patch_box=(cx, cy, width_m, height_m),
                                    patch_angle=float(yaw_deg),
                                    layer_names=list(layers_to_try),
                                    canvas_size=(W_i, H_i),  # (width, height)
                                )
                            except Exception:
                                mask_all = None
                            arr = np.asarray(mask_all) if mask_all is not None else None
                            if arr is not None and arr.ndim == 3:
                                if arr.shape == (H_i, W_i, len(layers_to_try)):
                                    pass
                                elif arr.shape == (len(layers_to_try), H_i, W_i):
                                    arr = arr.transpose(1, 2, 0)
                                elif arr.shape == (H_i, W_i):
                                    arr = arr[..., None]
                                else:
                                    arr = None
                            if arr is None:
                                map_raster = np.zeros((H_i, W_i, len(layers_to_try)), dtype=np.uint8)
                            else:
                                map_raster = (arr > 0).astype(np.uint8)
                            # Fallbacks if everything is zero
                            if map_raster.sum() == 0:
                                try:
                                    mask_all = nusc_map.get_map_mask(
                                        patch_box=(cx, cy, width_m, height_m),
                                        patch_angle=0.0,
                                        layer_names=list(layers_to_try),
                                        canvas_size=(W_i, H_i),
                                    )
                                    arr = np.asarray(mask_all)
                                    if arr.ndim == 3 and arr.shape[0] == H_i and arr.shape[1] == W_i:
                                        if arr.shape[2] == len(layers_to_try):
                                            map_raster = (arr > 0).astype(np.uint8)
                                        elif arr.shape[0:3] == (len(layers_to_try), H_i, W_i):
                                            map_raster = (arr.transpose(1, 2, 0) > 0).astype(np.uint8)
                                except Exception:
                                    pass
                                if map_raster.sum() == 0:
                                    try:
                                        mask_all = nusc_map.get_map_mask(
                                            patch_box=(cx, cy, width_m, height_m),
                                            patch_angle=float(-yaw_deg),
                                            layer_names=list(layers_to_try),
                                            canvas_size=(W_i, H_i),
                                        )
                                        arr = np.asarray(mask_all)
                                        if arr.ndim == 3 and arr.shape[0] == H_i and arr.shape[1] == W_i:
                                            if arr.shape[2] == len(layers_to_try):
                                                map_raster = (arr > 0).astype(np.uint8)
                                            elif arr.shape[0:3] == (len(layers_to_try), H_i, W_i):
                                                map_raster = (arr.transpose(1, 2, 0) > 0).astype(np.uint8)
                                    except Exception:
                                        pass
                                if map_raster.sum() == 0:
                                    meta['map_fallback'] = 'zero_or_neg_angle'
                            # 4) If still zero across all channels, try expanded extent on drivable_area only
                            if map_raster.sum() == 0:
                                try:
                                    width_e = width_m * 2.0
                                    height_e = height_m * 2.0
                                    drv = None
                                    try:
                                        mask_e = nusc_map.get_map_mask(
                                            patch_box=(cx, cy, width_e, height_e),
                                            patch_angle=0.0,
                                            layer_names=['drivable_area'],
                                            canvas_size=(W_i, H_i),
                                        )
                                        arr_e = np.asarray(mask_e)
                                        if arr_e.ndim == 3:
                                            if arr_e.shape[0] == H_i and arr_e.shape[1] == W_i:
                                                drv = (arr_e[..., 0] > 0).astype(np.uint8)
                                            elif arr_e.shape[0] == 1 and arr_e.shape[1] == H_i and arr_e.shape[2] == W_i:
                                                drv = (arr_e[0].transpose(0, 1) > 0).astype(np.uint8)
                                    except Exception:
                                        drv = None
                                    if drv is not None and drv.sum() > 0:
                                        # Place drivable_area into first channel, keep others zero
                                        map_raster = np.zeros((H_i, W_i, len(layers_to_try)), dtype=np.uint8)
                                        # try to find index of drivable_area channel
                                        try:
                                            idx = layers_to_try.index('drivable_area')
                                        except Exception:
                                            idx = 0
                                        map_raster[..., idx] = drv
                                        meta['map_fallback'] = 'expanded_extent_drivable_only'
                                except Exception:
                                    pass
                            meta['map_layers'] = layers_to_try
                            meta['map_binary'] = True
                            # One-time debug print for map extraction
                            if not hasattr(self, '_map_debug_printed'):
                                if isinstance(map_raster, np.ndarray) and map_raster.ndim == 3 and map_raster.shape[2] == len(layers_to_try):
                                    nz = [int(map_raster[..., i].sum()) for i in range(map_raster.shape[-1])]
                                else:
                                    nz = []
                                print(f"[BEAM][map] scene={scene_token} map={map_name} center=({cx:.2f},{cy:.2f}) yaw_deg={yaw_deg:.1f} size=({width_m:.1f}m,{height_m:.1f}m)")
                                print(f"[BEAM][map] layers={layers_to_try} nonzero={nz}")
                                self._map_debug_printed = True
                        else:
                            # pc_range not available: emit zeros with correct L and metadata
                            map_raster = np.zeros((H, W, len(layers_to_try)), dtype=np.uint8)
                            meta['map_layers'] = layers_to_try
                            meta['map_binary'] = True
                    else:
                        # scene_token not found: emit zeros with correct L and metadata
                        map_raster = np.zeros((H, W, len(layers_to_try)), dtype=np.uint8)
                        meta['map_layers'] = layers_to_try
                        meta['map_binary'] = True
                except Exception as e:
                    if not hasattr(self, '_map_warned'):
                        try:
                            print(f"[BEAM][warn] map rasterization failed: {e}")
                            import traceback as _tb
                            _tb.print_exc()
                            print(f"[BEAM][map] scene_token={meta.get('scene_token', None)} dataroot={self.nusc_dataroot}")
                        except Exception:
                            pass
                        self._map_warned = True
                    map_raster = None
                # pc_range-derived cell size and origin
                if 'pc_range' in meta:
                    x_min, y_min, _, x_max, y_max, _ = meta['pc_range']
                    meta['cell_size_m'] = [(x_max - x_min) / float(W), (y_max - y_min) / float(H)]
                    meta['grid_origin_m'] = [x_min, y_min]
                # Map metadata
                meta['map_layers'] = layers_to_try if 'layers_to_try' in locals() else (self.beam_map_layers if hasattr(self, 'beam_map_layers') else [])
                meta['map_binary'] = True
                # Agents metadata
                meta['agents_policy'] = 'ground_truth_annotations'
                meta['agents_K'] = int(K)
                meta['agents_includes_GT'] = True
                print(f"[BEAM][DEBUG] Step 14: Map rasterization complete, preparing to save...", flush=True)
                # Save NPZ
                # Sanity checks
                try:
                    # bev
                    if not (isinstance(bev_feat, np.ndarray) and bev_feat.shape[0] == H and bev_feat.shape[1] == W):
                        print('[BEAM][warn] Unexpected BEV shape:', type(bev_feat), getattr(bev_feat, 'shape', None))
                    # ego shapes
                    if not (isinstance(ego_raw, np.ndarray) and ego_raw.shape == (18,)):
                        print('[BEAM][warn] Unexpected ego_raw shape:', getattr(ego_raw, 'shape', None))
                    if not (isinstance(ego_embed, np.ndarray) and ego_embed.shape[-1] == 256):
                        print('[BEAM][warn] Unexpected ego_embed shape:', getattr(ego_embed, 'shape', None))
                    if not (isinstance(ego_kinematics, np.ndarray) and ego_kinematics.shape == (8,)):
                        print('[BEAM][warn] Unexpected ego_kinematics shape:', getattr(ego_kinematics, 'shape', None))
                    # agents
                    if not (isinstance(agents, np.ndarray) and agents.ndim == 2 and agents.shape[1] == 16):
                        print('[BEAM][warn] Unexpected agents shape:', getattr(agents, 'shape', None))
                    if not (isinstance(agents_mask, np.ndarray) and agents_mask.shape[0] == agents.shape[0]):
                        print('[BEAM][warn] Unexpected agents_mask shape:', getattr(agents_mask, 'shape', None))
                    # map raster
                    if map_raster is not None and not (map_raster.shape[0] == H and map_raster.shape[1] == W):
                        print('[BEAM][warn] Unexpected map_raster shape:', getattr(map_raster, 'shape', None))
                    # coordinate range check for agents
                    if 'pc_range' in meta and agents_mask.any():
                        x_min, y_min, _, x_max, y_max, _ = meta['pc_range']
                        valid = agents_mask
                        cx = agents[valid, 0]
                        cy = agents[valid, 1]
                        out_x = ((cx < x_min) | (cx > x_max)).sum()
                        out_y = ((cy < y_min) | (cy > y_max)).sum()
                        if int(out_x + out_y) > 0:
                            print(f"[BEAM][warn] {int(out_x + out_y)} agent centers out of pc_range")
                except Exception:
                    pass
                # Persist BEV as CHW
                print(f"[BEAM][DEBUG] Step FINAL-1: Transposing BEV to CHW...")
                bev_chw = np.transpose(bev_feat, (2, 0, 1)).astype(np.float32)
                print(f"[BEAM][DEBUG] Step FINAL-2: BEV transposed, shape={bev_chw.shape}")
                
                # Always save full BEAM features as .npz files
                print(f"[BEAM][DEBUG] Step FINAL-3: Determining final path...")
                
                # Verify directory exists
                if not os.path.exists(out_dir):
                    print(f"[BEAM][ERROR] Directory does not exist: {out_dir}")
                    os.makedirs(out_dir, exist_ok=True)
                    print(f"[BEAM][DEBUG] Created directory: {out_dir}")
                
                print(f"[BEAM][DEBUG] Saving to: {beam_path_final}")
                print(f"[BEAM][DEBUG] Directory exists: {os.path.exists(os.path.dirname(beam_path_final))}")
                
                # Save full BEAM features as .npz with all components
                print(f"[BEAM][DEBUG] About to save to: {beam_path_final}")
                print(f"[BEAM][DEBUG] Absolute path: {os.path.abspath(beam_path_final)}")
                np.savez_compressed(
                    beam_path_final,
                    bev=bev_chw,
                    ego_raw=ego_raw,
                    ego_embed=ego_embed,
                    ego_kinematics=ego_kinematics,
                    agents=agents,
                    agents_mask=agents_mask,
                    map_raster=map_raster if map_raster is not None else np.zeros((H, W, 0), dtype=np.uint8),
                    meta_json=json.dumps(meta),
                )
                # Verify file was created
                if os.path.exists(beam_path_final):
                    file_size = os.path.getsize(beam_path_final)
                    print(f"[BEAM][DEBUG] ✅ File saved successfully! Size: {file_size} bytes")
                else:
                    print(f"[BEAM][ERROR] ❌ File was NOT created! Path: {beam_path_final}")
                # Backward-compatible BEV npy export if enabled
                if getattr(self, 'beam_backward_compat_bev_npy', True):
                    os.makedirs('./bev_features', exist_ok=True)
                    bev_path = f'./bev_features/bev_{global_idx:05d}.npy'
                    np.save(bev_path, bev_feat)
                # advance index
                self.sample_idx = global_idx + 1
                # cleanup
                del self._last_bev_export
                print(f"[BEAM][DEBUG] Successfully saved BEAM features to {beam_path_final}")
            except Exception as e:
                # Always log errors with full traceback
                print(f"[BEAM][ERROR] ❌❌❌ FAILED to export BEAM features! ❌❌❌")
                print(f"[BEAM][ERROR] Exception: {type(e).__name__}: {e}")
                import traceback
                print("[BEAM][ERROR] Full traceback:")
                traceback.print_exc()
                print(f"[BEAM][ERROR] ❌❌❌ END ERROR ❌❌❌")
        return outs['bev_embed'], bbox_results

    def simple_test(self, img_metas, img=None, prev_bev=None, rescale=False):
        """Test function without augmentaiton."""
        img_feats = self.extract_feat(img=img, img_metas=img_metas)

        bbox_list = [dict() for i in range(len(img_metas))]
        new_prev_bev, bbox_pts = self.simple_test_pts(
            img_feats, img_metas, prev_bev, rescale=rescale)
        for result_dict, pts_bbox in zip(bbox_list, bbox_pts):
            result_dict['pts_bbox'] = pts_bbox
        return new_prev_bev, bbox_list
