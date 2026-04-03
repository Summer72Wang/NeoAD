from .bevformer_head import BEVFormerHead, BEVFormerHead_GroupDETR
from .bev_head import BEVHead
from .motion_head import MotionHead
from .motion_head_plugin import TrajectoryLoss  # Register TrajectoryLoss
from .occ_head import OccHead
from .planning_head import PlanningHeadSingleMode
from .planning_head_plugin import PlanningLoss  # Register PlanningLoss
from .planner_wrapper import SimplePlannerWrapper
from .uniad_adapters import BEVChannelFuse, TokenProj
