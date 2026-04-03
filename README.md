<div align="center">   
  
# Drive Like Humans, Plan Like Machines: An Explicit Sense and Safety Aware Autonomous Driving Framework
</div>



# Abstract
Humans master driving after only a few trials by blending two complementary faculties: physical common sense, the intuitive grasp of which objects and motions matter in a glance; and safety, comfort awareness, the embodied sense of speed, curvature, and smoothness that guides continuous control. Modern end-to-end (E2E) planners learn such priors only implicitly from data, leaving them fragile under distribution shifts and long-tail events. We introduce NeoAD, an explicit-sense autonomous driving framework that internalizes human-like intuition and safety awareness as first-class, auditable planning tokens. At the same time, autonomous systems possess representational advantages that humans do not, most notably the Bird’s-Eye-View (BEV) representation, which provides a global, top-down spatial context ideal for planning. NeoAD leverages both human-like sense components and machine-level computational advantages by injecting common-sense knowledge, distilled from a large-model reasoning module, highlighting salient agents as attention-object tokens, capturing a human-style focus of attention. Building on the enriched representations, NeoAD then constructs a robustness map that draws dynamic cues of comfort, risk, and environmental uncertainty into a scalar robustness token, which in turn modulates trajectory decoding. These explicit sense and safety representations are fused through lightweight transformer modules to generate final waypoint trajectories in open-loop evaluation on nuScenes. NeoAD exhibits excellent scaling efficiency with low-resolution BEV inputs, achieving an L2 error of 0.12, a 5–6× improvement over baselines. It matches baseline collision rates and surpasses recent large model enhanced autonomous driving planners.



# Concept
![concept](docs/figs/concept.pdf "concept")

# Method
![method](docs/figs/system_overview.pdf "system overview")


# Getting Started
- [Installation](docs/install.md) 
- [Prepare Dataset](docs/prepare_dataset.md)
- [Run and Eval](docs/getting_started.md)