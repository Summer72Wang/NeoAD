
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from skimage.draw import polygon

# ---- Optional Lightning dependency (shim if missing) ----------------------------
try:
    from pytorch_lightning.metrics.metric import Metric  # PL <=1.5
except Exception:
    try:
        from torchmetrics import Metric  # newer torchmetrics
    except Exception:
        # minimal shim: stores states as tensors; no distributed reduction
        class Metric(nn.Module):
            def __init__(self, compute_on_step: bool = False):
                super().__init__()
                self._states = {}

            def add_state(self, name, default, dist_reduce_fx=None):
                self.register_buffer(name, default.clone() if isinstance(default, torch.Tensor) else torch.tensor(default))
                self._states[name] = getattr(self, name)

            def update(self, *args, **kwargs):
                raise NotImplementedError

            def compute(self, *args, **kwargs):
                raise NotImplementedError
# --------------------------------------------------------------------------------


# ==== Minimal replacements for occ_head_plugin helpers ===========================
def gen_dx_bx(xbound, ybound, zbound):
    """
    Produce voxel sizes (dx) and offsets (bx) for BEV grid given bounds.
    Bounds format: [min, max, step]
    """
    def _one(b):
        bmin, bmax, bstep = b
        dx = torch.tensor([bstep], dtype=torch.float32)
        bx = torch.tensor([(bmin + bmax) / 2.0], dtype=torch.float32)
        nx = int(np.round((bmax - bmin) / bstep))
        return dx, bx, nx

    dx_x, bx_x, nx = _one(xbound)
    dx_y, bx_y, ny = _one(ybound)
    dx_z, bx_z, nz = _one(zbound)
    dx = torch.stack([dx_y, dx_x, dx_z]).squeeze(-1)  # (3,)
    bx = torch.stack([bx_y, bx_x, bx_z]).squeeze(-1)  # (3,)
    nxny = (ny, nx, nz)
    return dx, bx, nxny

def calculate_birds_eye_view_parameters(xbound, ybound, zbound):
    """
    Returns: dx (3,), bx (3,), bev_dimension (H, W, Z)
    """
    dx, bx, dims = gen_dx_bx(xbound, ybound, zbound)
    # bev_dimension = (H, W) in pixels for y/x plane
    bev_dimension = torch.tensor(dims[:2], dtype=torch.long)  # (H, W)
    return dx, bx, bev_dimension
# ================================================================================


class PlanningMetric(Metric):
    def __init__(
        self,
        n_future: int = 6,
        compute_on_step: bool = False,
        # metric grid & car size follow UniAD defaults
        xbound = [-50.0, 50.0, 0.5],
        ybound = [-50.0, 50.0, 0.5],
        zbound = [-10.0, 10.0, 20.0],
        car_width_m: float = 1.85,
        car_length_m: float = 4.084,
    ):
        super().__init__(compute_on_step=compute_on_step)

        # Grid params (dx in meters per pixel, bx center offsets)
        dx, bx, _ = gen_dx_bx(xbound, ybound, zbound)
        dx, bx = dx[:2], bx[:2]  # only y/x for BEV
        self.dx = nn.Parameter(dx, requires_grad=False)  # (2,)
        self.bx = nn.Parameter(bx, requires_grad=False)  # (2,)

        _, _, bev_dimension = calculate_birds_eye_view_parameters(xbound, ybound, zbound)
        # bev_dimension expected as numpy for indexing
        self.bev_dimension = bev_dimension.numpy()  # (H, W)

        # Ego box dims (meters)
        self.W = car_width_m
        self.H = car_length_m

        self.n_future = n_future

        self.add_state("obj_col", default=torch.zeros(self.n_future), dist_reduce_fx="sum")
        self.add_state("obj_box_col", default=torch.zeros(self.n_future), dist_reduce_fx="sum")
        self.add_state("L2", default=torch.zeros(self.n_future), dist_reduce_fx="sum")
        self.add_state("total", default=torch.tensor(0), dist_reduce_fx="sum")

    # -- helpers -----------------------------------------------------------------
    def _ensure_segmentation_grid(self, segmentation: torch.Tensor) -> torch.Tensor:
        """
        Ensure segmentation has shape [B, T, H=200, W=200] using nearest upsampling if needed.
        Accepts e.g. [B, T, 50, 50] and resizes to [B, T, 200, 200].
        """
        B, T, H, W = segmentation.shape
        target_h, target_w = int(self.bev_dimension[0]), int(self.bev_dimension[1])
        if H == target_h and W == target_w:
            return segmentation
        # use nearest-neighbor to preserve discrete occupancy labels
        seg = segmentation.float().unsqueeze(2)  # [B,T,1,H,W]
        seg_up = F.interpolate(seg, size=(target_h, target_w), mode="nearest").squeeze(2)
        return seg_up

    # ----------------------------------------------------------------------------

    def evaluate_single_coll(self, traj, segmentation):
        '''
        traj: torch.Tensor (n_future, 2)  (ego-local meters)
        segmentation: torch.Tensor (n_future, H=200, W=200)  (occupancy mask)
        '''
        pts = np.array([
            [-self.H / 2. + 0.5, self.W / 2.],
            [ self.H / 2. + 0.5, self.W / 2.],
            [ self.H / 2. + 0.5,-self.W / 2.],
            [-self.H / 2. + 0.5,-self.W / 2.],
        ])
        # convert to BEV pixel coords (y,x order)
        pts = (pts - self.bx.cpu().numpy()) / (self.dx.cpu().numpy())
        pts[:, [0, 1]] = pts[:, [1, 0]]
        rr, cc = polygon(pts[:, 1], pts[:, 0])
        rc = np.concatenate([rr[:, None], cc[:, None]], axis=-1)

        n_future, _ = traj.shape
        trajs = traj.view(n_future, 1, 2).clone()
        trajs[:, :, [0, 1]] = trajs[:, :, [1, 0]]  # swap to (y, x)
        trajs = trajs / self.dx  # scale to pixels
        trajs = trajs.cpu().numpy() + rc  # (n_future, K, 2) K ~ polygon fill count

        r = trajs[:, :, 0].astype(np.int32)
        r = np.clip(r, 0, self.bev_dimension[0] - 1)

        c = trajs[:, :, 1].astype(np.int32)
        c = np.clip(c, 0, self.bev_dimension[1] - 1)

        collision = np.full(n_future, False)
        for t in range(n_future):
            rr = r[t]; cc = c[t]
            I = np.logical_and(
                np.logical_and(rr >= 0, rr < self.bev_dimension[0]),
                np.logical_and(cc >= 0, cc < self.bev_dimension[1]),
            )
            if I.any():
                collision[t] = np.any(segmentation[t, rr[I], cc[I]].cpu().numpy())
            else:
                collision[t] = False

        return torch.from_numpy(collision).to(device=traj.device)

    def evaluate_coll(self, trajs, gt_trajs, segmentation):
        '''
        trajs: torch.Tensor (B, n_future, 2) in meters (ego-local)
        gt_trajs: torch.Tensor (B, n_future, 2)
        segmentation: torch.Tensor (B, n_future, H, W)  (any H,W; will be resized)
        '''
        segmentation = self._ensure_segmentation_grid(segmentation)

        B, n_future, _ = trajs.shape
        # Flip x like UniAD convention
        trajs   = trajs   * torch.tensor([-1, 1], device=trajs.device)
        gt_trajs= gt_trajs* torch.tensor([-1, 1], device=gt_trajs.device)

        obj_coll_sum = torch.zeros(n_future, device=segmentation.device)
        obj_box_coll_sum = torch.zeros(n_future, device=segmentation.device)

        for i in range(B):
            gt_box_coll = self.evaluate_single_coll(gt_trajs[i], segmentation[i])

            xx, yy = trajs[i, :, 0], trajs[i, :, 1]
            yi = ((yy - self.bx[0]) / self.dx[0]).long()
            xi = ((xx - self.bx[1]) / self.dx[1]).long()

            m1 = torch.logical_and(
                torch.logical_and(yi >= 0, yi < self.bev_dimension[0]),
                torch.logical_and(xi >= 0, xi < self.bev_dimension[1]),
            )
            m1 = torch.logical_and(m1, torch.logical_not(gt_box_coll))

            ti = torch.arange(n_future, device=trajs.device)
            obj_coll_sum[ti[m1]] += segmentation[i, ti[m1], yi[m1], xi[m1]].long()

            m2 = torch.logical_not(gt_box_coll)
            box_coll = self.evaluate_single_coll(trajs[i], segmentation[i])
            obj_box_coll_sum[ti[m2]] += (box_coll[ti[m2]]).long()

        return obj_coll_sum, obj_box_coll_sum

    def compute_L2(self, trajs, gt_trajs, gt_trajs_mask):
        '''
        trajs: torch.Tensor (B, n_future, 3)  (x,y[,theta] with mask on last dim)
        gt_trajs: torch.Tensor (B, n_future, 3)
        gt_trajs_mask: torch.Tensor (B, n_future, 3) or (B, n_future, 1) -> broadcast
        '''
        if gt_trajs_mask.shape[-1] == 1:
            gt_trajs_mask = gt_trajs_mask.expand_as(trajs)
        return torch.sqrt((((trajs[:, :, :2] - gt_trajs[:, :, :2]) ** 2) * gt_trajs_mask[:, :, :2]).sum(dim=-1))

    def update(self, trajs, gt_trajs, gt_trajs_mask, segmentation):
        '''
        trajs: torch.Tensor (B, n_future, 3)
        gt_trajs: torch.Tensor (B, n_future, 3)
        segmentation: torch.Tensor (B, n_future, H, W) in {0,1}; any H,W allowed
        '''
        assert trajs.shape == gt_trajs.shape, f"shape mismatch: {trajs.shape} vs {gt_trajs.shape}"

        # UniAD convention: flip x for metrics
        trajs    = trajs.clone()
        gt_trajs = gt_trajs.clone()
        trajs[..., 0]    = -trajs[..., 0]
        gt_trajs[..., 0] = -gt_trajs[..., 0]

        L2 = self.compute_L2(trajs, gt_trajs, gt_trajs_mask)  # [B, T]
        obj_coll_sum, obj_box_coll_sum = self.evaluate_coll(trajs[:, :, :2], gt_trajs[:, :, :2], segmentation)

        self.obj_col += obj_coll_sum
        self.obj_box_col += obj_box_coll_sum
        self.L2 += L2.sum(dim=0)
        self.total += len(trajs)

    def compute(self):
        total = max(int(self.total.item()) if isinstance(self.total, torch.Tensor) else int(self.total), 1)
        return {
            'obj_col': self.obj_col / total,
            'obj_box_col': self.obj_box_col / total,
            'L2': self.L2 / total
        }
