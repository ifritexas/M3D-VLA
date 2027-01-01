# M3D-VLA

This source distribution retains the BridgeVLA module hierarchy and the
original two-stage policy. The public entry point is m3d_vla.py. The source
tree includes the PaliGemma integration, learned convex heatmap upsampling,
3D waypoint search, rotation, gripper and collision heads, both action
loss paths, augmentation, operation traces and recurrent state handling.

## Environment

Use Linux with a CUDA toolkit matching PyTorch. The development environment
used torch 2.5.1+cu121, xformers 0.0.29.post1 and PyTorch3D 0.7.8.
Install those first. From this directory run

    python -m pip install -r requirements.txt
    (cd bridgevla/libs/point-renderer && python setup.py build_ext --inplace)
    python test_core.py

Set PALIGEMMA_PROCESSOR_PATH to a local PaliGemma 3B 224 processor directory.
Provide the original BridgeVLA pretraining directory with config, sharded
safetensors and up0 weights. Weights, demonstrations and simulators are external.
Optional LoRA requires peft. Use a clean shell since legacy BRIDGEVLA_*
environment variables can override model defaults.

## Training and inference

Implement the Benchmark protocol in bridgevla/inputs.py. Example usage with
an adapter instance named bench and camera identifiers matching its keys

    from m3d_vla import build_agent, train_epoch, rollout
    agent = build_agent(arms=2, cameras=bench.cameras, pretrain=weights)
    for metrics in train_epoch(agent, bench.batches()):
        print(metrics["total_loss"])
    success = rollout(agent, bench, limit=100)

Set arms=1 for the single-arm path. For inference from a saved policy pass
training=False and checkpoint=path to build_agent. Use trusted checkpoints.
The wrapper inherits the original loader's compatibility fallbacks. Check
load warnings when using weights from other configurations.

Each training batch is a dictionary. Provide one sample per active episode
in increasing keyframe order, starting at zero. Keep each episode in one
process. The training loop caches and detaches state by task and episode.

* Each camera key holds rgb and pcd tensors [B,3,H,W] in RGB 0..255 and world
  meters. Pass cameras in a consistent order. Use trace_reference_<camera>
  with the same schema if explicitly enabling EE_TRACE_REFERENCE_FRAME0.
* tasks and lang_goal are lists of strings. episode_idx, sample_frame,
  episode_num_keyframes and ignore_collisions are [B] tensors.
* gripper_pose is [B,8] with xyz, quaternion xyzw and grip. For two arms
  supply left_gripper_pose and right_gripper_pose plus the corresponding
  left_current_gripper_pose and right_current_gripper_pose.
* ee_trace_world_points_seq and gripper_open_seq hold per-episode TCP
  trajectories [T,A,3] and open fractions [T,A] in left-to-right order.
  Provide lists of arrays for variable lengths. Align them to sample_frame.
* reset returns one observation with batched camera tensors on the agent
  device, language_goal, ee_trace_world_points and ee_trace_gripper_open.
  step receives the concatenated actions in arm order (xyz, xyzw, grip,
  collision per arm) and returns observation, done and success. The adapter
  owns robot conventions, simulator stepping, task limits and scoring.

## Method settings

The wrapper selects four 256-dimensional recurrent tokens, stride one,
EMA 0.5, disabled anchors and bidirectional memory/trace masking. Stage 1
writes memory. Stage 2 consumes it with per-arm crops and reference views.
The original update_gembench method name is retained for both input paths.
Benchmark-specific file readers and the PerAct wrapper have been removed.
Optional CoTracker training accepts externally supplied overlays.

The default trace length changed from 10 to 20 projected pixels. For 50
RMBench blocks_ranking_try demonstrations the largest observed left-arm
press path was 19.0547 px under the original segmentation at 224 resolution,
0.9 m span and 1 px minimum motion. This is a per-view rendering filter.
Short segments can still take slots before drawing. Recalibrate min_length
for different resolutions, workspaces or robot motion scales.

## Scope and licenses

test_core.py checks RGB and point-cloud input layouts, upsampling gradients,
projected length and recurrent cache handling. Full policy training and
rollout require CUDA, external weights and an adapter.
The root LICENSE comes from BridgeVLA. The bundled point renderer carries
its own NVIDIA license in bridgevla/libs/point-renderer/LICENSE. Preserve
the original notices. Section 3.3 of the [renderer license](bridgevla/libs/point-renderer/LICENSE)
restricts the renderer and its derivatives to non-commercial use, with the
exception stated there for NVIDIA and its affiliates.
