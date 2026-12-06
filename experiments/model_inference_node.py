#!/bin/env python3
"""
Usage:
ros2 topic pub /model_inference_command std_msgs/msg/String "{data: 'stop'}"

This node is data-driven from the inference config yaml (see
experiments/cfgs/inference_config_*.yaml). The config declares:
  - camera_topics / camera_names   : the camera streams to subscribe to
  - observations                   : model obs key -> ros topic to read it from
  - actions                        : model action key -> {topic} (hardware destination)
Keys containing "arm" are treated as a 7-dim arm pose (PoseStamped:
position + quaternion); keys containing "hand" as a Float32MultiArray of
joint angles. Single- vs dual-arm is just how many entries the dicts have,
so the same node handles both unimanual and bimanual policies.

[PATCH] Optional runtime settings, read from the `runtime_patches` section of
the inference config yaml (all keys optional, defaults shown):

  runtime_patches:
    renormalize_quat: true        # q / |q| after aggregation, if |q| is within quat_renorm_tol of 1
    quat_renorm_tol: 0.05         # farther than this from 1 -> still discarded (real bug, not rounding)
    log_timing: true              # step_i/timing/* in the hdf5 log + periodic latency summary
    max_observation_age: 0.2      # s; 0.35 lets a 170 ms forward through without resetting the policy
    recheck_age_after_forward: true  # false: check observation age only before the forward
    hand_joint_offsets_deg: {}    # e.g. {0: 30.0}: hand calibration changed since the demos;
                                  # subtracted from observed joints, added to commanded joints
    arm_stall_warning: true       # warn if the arm does not follow the commands (reflex, controller off)
    hand_latch:
      enabled: false              # keep the hand closed through short "reopen" blips of the policy
      joints: [6, 9, 12, 15]      # joints whose mean decides closed/open (ORCA v2: index/middle/ring/pinky MCP)
      close_deg: 50.0             # mean above this -> hand counts as closed, latch engages
      open_deg: 30.0              # mean below this for release_steps steps -> latch released
      release_steps: 5            # 5 steps = 0.5 s at 10 Hz

[PATCH v9] (06/12) policy switch by cube colour (fallback for subtask 2)
    policy_switch:
      enabled: false
      policies:                   # one single-colour policy per colour; a missing colour keeps the base policy
        red: /path/to/red_ft_cmdarm_v1/checkpoints/checkpoint_40.pth
        blue: /path/to/blue_ft_cmdarm_v1/checkpoints/checkpoint_40.pth
        yellow: /path/to/act_crop_rec_cont_3_cmdarm/checkpoints/checkpoint_120.pth
      camera: side_view_images    # camera NAME (from camera_names) used for the colour detection (front view)
      consecutive: 4              # same colour in this many consecutive new frames -> decided
      window_s: 4.0               # no decision within this time after 'start' -> base policy keeps running
      preload: true               # load all colour policies at startup (false: load on first use, blocks ~s)
      select: detector            # detector: colour from the camera (subtask 2, single cube)
                                  # command: colour from command_topic (bonus: target colour is given);
                                  #   the colour policy runs from 'start' on, no detection; 'start' is
                                  #   refused until a colour with a configured policy has been received
      command_topic: /task_command/color   # std_msgs/String red|blue|yellow (select: command only)
    select: detector -> On 'start' the BASE policy (policy_ckpt_path, e.g. the all-colours policy) runs, while every new frame
    of `camera` goes through a colour detector (HSV thresholds, cube = compact blob on the wooden table;
    no learned parts). Once one colour is seen in `consecutive` consecutive frames, the node switches to
    that colour's policy (reset, fresh aggregation buffer) until 'stop'. 'start' / 'reset' go back to the
    base policy and a new detection. The decision is logged ("[PATCH v9] ...").
    Offline (312 recorded single-cube demos, first 4 s, 4 consecutive frames): 294 correct, 0 wrong,
    18 undecided (cube hidden under the hand) -> undecided keeps the base policy.

[PATCH v8] (05/12) hand weighting in temporal aggregation
    hand_aggr_k: null             # only with policy_aggregator_cfg type temporal_aggr (run config.yaml).
                                  # null = hand averaged like the arm (same k). A larger k weights the
                                  # newest plan more for HAND keys only; the arm keeps the run's k.
                                  # Reason: on retries after a miss, older plans still said "close" while
                                  # the newest one re-aimed -> averaged hand closed 0.2-1 s early (05/12 logs).
                                  # Weights per plan (newest first): exp(-k*age), age in plans, normalised.
                                  # k 1.0: newest 0.63, previous 0.23, older 0.14 in total; k 2.0: 0.87 newest.

[PATCH v6] (05/12) retry after missed grasps
    grasp_retry:
      enabled: false              # live mode only
      max_failures: 3             # consecutive missed grasps -> nudge
      close_deg: 50.0             # commanded mean MCP (6, 9, 12, 15) above this = hand closing
      open_deg: 30.0
      settle_steps: 4             # hand lag: gaps evaluated from the 5th closed step
      min_closed_steps: 4         # shorter closures (blips) are not attempts
      empty_gap_deg: 8.0          # mean MCP command-measure gap below this for 2 steps = closed on nothing
      held_gap_deg: 10.0          # ... above this = something in the hand
      lift_m: 0.03                # held and lifted this much above the closing height = success
      block_deg: 15.0             # one finger stopped this much before its command ...
      block_margin_deg: 10.0      # ... and this much more than the median of the others = blocked by the cube
      up_m: 0.03                  # nudge: up first ...
      shift_m: 0.025              # ... then sideways
      speed_m_s: 0.25
      max_duration_s: 2.5
      pinky_dir: null             # [x, y] in the arm base frame, hand in the arm_init_pose orientation:
      fingertip_dir: null         # where the pinky side / the fingertips point. null -> no finger cue
      finger_dirs:                # nudge direction per blocked finger, as (pinky, fingertip) coefficients
        thumb: [0.0, -1.0]
        index: [-0.5, 1.0]
        middle: [0.0, 1.0]
        ring: [0.5, 1.0]
        pinky: [1.0, 0.5]
    No blocked finger (closed on nothing, the usual miss) or no axes set -> search: each nudge
    turns ~90 deg (+-30) from the previous one, so the same wrong spot is not tried twice.
    After the nudge the policy is reset and predicts again from the new pose.

[PATCH v5] (04/12) distractor eraser (bonus with a policy trained only on single-cube demos)
    distractor_eraser:
      enabled: false
      apply: true                 # false = dry run: masks computed and logged, policy sees raw images
      module_path: ~/rwr_gui/distractor_eraser.py
      params_file: ""             # thresholds tuned with distractor_eraser.py (--dump_params), optional
      target_topic: /task_command/color   # String red|blue|yellow from task_command_node.py
      cameras: [side_view_images, wrist_view_images]
      require_target: true        # no target received -> policy paused ("task_target missing")
      publish_debug: true         # /eraser/<camera> (rgb8 224x224): exactly what the policy sees
      log_masks: true             # step_i/eraser/mask_<camera> in the inference log
    Cubes of the non-target colours are painted over with the table (distractor_eraser.py), so the
    policy sees a single cube; an all-colours policy then places it on the right ramp.

[PATCH v4] (04/12)
    Observation keys that are neither arm nor hand (e.g. task_color: /task_command/onehot for the
    bonus subtask) are read as Float32MultiArray WITHOUT padding to hand_qpos_dim; hand offsets and
    latch apply only to keys containing "hand".

[PATCH v3] (30/11)
    max_future_obs_age: 0.05      # s; a stamp up to 50 ms "in the future" (clock jitter) is accepted.
                                  # Before: age -0.000 s -> "Policy output paused" + policy reset.
    arm_safety:                   # filter on the arm command, applied before publishing
      enabled: true
      max_lead_m: 0.08            # command at most this far from the measured position (chunk jumps)
      max_push_down_m: 0.04       # command at most this far below the measured z (table / cube)
      max_rot_lead_deg: 30.0      # command orientation at most this far from the measured one
      box_min: null               # e.g. [0.20, -0.35, 0.12]: x, y, z limits in the arm frame
      box_max: null               # e.g. [0.65, 0.35, 0.50]
    auto_home:                    # needs allow_arm_init:=true and arm_init_pose (the ready pose)
      enabled: false              # ASK THE TAs if it is allowed in the evaluation
      after_release: true         # cube lifted with a closed hand, then hand opened -> back to ready pose
      timeout_s: 20.0             # no lifted grasp for this long -> back to ready pose and retry
      settle_s: 0.5               # wait after the release before going home
      lift_m: 0.04                # hand closed and z this much above the closing height = "carrying"
      close_deg: 50.0             # mean MCP (joints 6, 9, 12, 15) above this = closed
      open_deg: 30.0              # mean MCP below this = open
      release_steps: 3
      speed_m_s: 0.15             # speed of the virtual target towards the ready pose
      rot_speed_deg_s: 45.0
      max_lead_m: 0.06
      lift_first_m: 0.03          # if below the ready z by more than this, go up first
      reach_m: 0.015
      reach_deg: 6.0
      max_duration_s: 12.0        # give up homing after this and resume the policy
"""
import time
from collections import deque
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from std_msgs.msg import Float32MultiArray
from std_msgs.msg import String as ROSString
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import Image
from copy import deepcopy
from cv_bridge import CvBridge
from threading import Lock
from functools import partial
import cv2
from scipy.spatial.transform import Rotation

import torch
import yaml

from faive_system.src.common.ros_utils import numpy_to_float32_multiarray, float32_multiarray_to_numpy
from srl_il.export.policy import get_policy_from_ckpt
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy, HistoryPolicy

import h5py
import os


class HandLatch:
    """[PATCH] Hysteresis on hand closure.

    While the policy commands a closed hand, its command passes through and is
    remembered. If the command then drops below the closed threshold, the last
    closed command is held, until the policy has asked for an open hand
    (mean below open_deg) for release_steps consecutive steps.
    Short reopen blips (e.g. at a chunk change) are filtered; a real release
    (placing the cube) is delayed by release_steps / control_freq seconds.
    """

    def __init__(self, joints=(6, 9, 12, 15), close_deg=50.0, open_deg=30.0, release_steps=5):
        self.joints = list(joints)
        self.close_rad = np.deg2rad(close_deg)
        self.open_rad = np.deg2rad(open_deg)
        self.release_steps = int(release_steps)
        self.reset()

    def reset(self):
        self.hold = None
        self.open_count = 0

    @property
    def latched(self):
        return self.hold is not None

    def __call__(self, hand):
        closure = float(np.mean(hand[self.joints]))
        if closure >= self.close_rad:
            self.hold = hand.copy()
            self.open_count = 0
            return hand
        if self.hold is None:
            return hand
        self.open_count = self.open_count + 1 if closure < self.open_rad else 0
        if self.open_count >= self.release_steps:
            self.reset()
            return hand
        return self.hold.copy()


def _quat_same_hemisphere(q, ref):
    """Return q or -q, whichever is closer to ref (same rotation, continuous sign)."""
    return -q if float(np.dot(q, ref)) < 0.0 else q


class ArmSafetyFilter:
    """[PATCH v3] Limits on the arm command relative to the measured pose.

    The Franka Cartesian controller stops (reflex) when the hand is pushed into the
    table or an arena wall, or when the target jumps by many cm. While stopped it
    ignores every command until an error recovery, which in the logs of 30/11 looks
    like a flat measured pose for 5-30 s while the commands keep changing.
    """

    def __init__(self, max_lead_m=0.08, max_push_down_m=0.04, max_rot_lead_deg=30.0,
                 box_min=None, box_max=None, quat_tol=0.05):
        self.max_lead = None if max_lead_m is None else float(max_lead_m)
        self.max_push_down = None if max_push_down_m is None else float(max_push_down_m)
        self.max_rot = None if max_rot_lead_deg is None else np.deg2rad(float(max_rot_lead_deg))
        self.box_min = None if box_min is None else np.asarray(box_min, dtype=np.float64)
        self.box_max = None if box_max is None else np.asarray(box_max, dtype=np.float64)
        self.quat_tol = float(quat_tol)

    def __call__(self, cmd, meas):
        """cmd, meas: [x, y, z, qx, qy, qz, qw]. Returns (filtered cmd, list of applied limits)."""
        cmd = np.asarray(cmd, dtype=np.float64)
        meas = np.asarray(meas, dtype=np.float64)
        out = cmd.copy()
        applied = []
        p = out[:3]
        m = meas[:3]
        if self.box_min is not None and self.box_max is not None:
            clipped = np.clip(p, self.box_min, self.box_max)
            if not np.allclose(clipped, p):
                applied.append("box")
                p = clipped
        if self.max_push_down is not None and p[2] < m[2] - self.max_push_down:
            p = p.copy()
            p[2] = m[2] - self.max_push_down
            applied.append("push_down")
        if self.max_lead is not None:
            d = p - m
            n = float(np.linalg.norm(d))
            if n > self.max_lead:
                p = m + d * (self.max_lead / n)
                applied.append("lead")
        out[:3] = p
        q_cmd = cmd[3:7]
        n_cmd = float(np.linalg.norm(q_cmd))
        n_meas = float(np.linalg.norm(meas[3:7]))
        # An invalid quaternion is left alone: publish() still discards it.
        if (self.max_rot is not None and abs(n_cmd - 1.0) <= self.quat_tol
                and abs(n_meas - 1.0) <= self.quat_tol):
            r_meas = Rotation.from_quat(meas[3:7] / n_meas)
            rel = (Rotation.from_quat(q_cmd / n_cmd) * r_meas.inv()).as_rotvec()
            angle = float(np.linalg.norm(rel))
            if angle > self.max_rot:
                q_new = (Rotation.from_rotvec(rel * (self.max_rot / angle)) * r_meas).as_quat()
                out[3:7] = _quat_same_hemisphere(q_new, q_cmd)
                applied.append("rot")
        return out.astype(np.float32), applied


class AutoHomeDetector:
    """[PATCH v3] Decides when to send the arm back to the ready pose.

    'release': the hand was closed, the cube was lifted by lift_m, then the hand
               opened for release_steps steps and settle_s passed (cube placed or dropped).
    'timeout': no lifted grasp for timeout_s (hovering, repeated missed grasps).
    Works on the commanded hand closure (policy intent) and the measured EE z.
    """

    def __init__(self, joints=(6, 9, 12, 15), close_deg=50.0, open_deg=30.0, lift_m=0.04,
                 release_steps=3, settle_s=0.5, timeout_s=20.0, after_release=True):
        self.joints = list(joints)
        self.close_rad = np.deg2rad(close_deg)
        self.open_rad = np.deg2rad(open_deg)
        self.lift_m = float(lift_m)
        self.release_steps = int(release_steps)
        self.settle_s = float(settle_s)
        self.timeout_s = None if timeout_s is None or timeout_s <= 0 else float(timeout_s)
        self.after_release = bool(after_release)
        self.reset(0.0)

    def reset(self, now):
        self.t_progress = now           # start, or last time a lifted grasp was seen
        self.z_close = None             # measured z when the hand closed
        self.carrying = False
        self.open_count = 0
        self.t_release = None

    def update(self, hand_cmd, meas_z, now):
        closure = float(np.mean(np.asarray(hand_cmd)[self.joints]))
        if closure >= self.close_rad:
            self.open_count = 0
            if self.z_close is None:
                self.z_close = float(meas_z)
            if not self.carrying and meas_z - self.z_close >= self.lift_m:
                self.carrying = True
            if self.carrying:
                self.t_progress = now
        elif closure < self.open_rad:
            self.z_close = None
            if self.carrying:
                self.open_count += 1
                if self.open_count >= self.release_steps:
                    self.carrying = False
                    self.open_count = 0
                    self.t_release = now
                    self.t_progress = now
        if self.t_release is not None and now - self.t_release >= self.settle_s:
            self.t_release = None
            if self.after_release:
                return "release"
        if self.timeout_s is not None and not self.carrying and now - self.t_progress >= self.timeout_s:
            return "timeout"
        return None


class HomeMotion:
    """[PATCH v3] Straight-line motion of a virtual target to the ready pose.

    The virtual target moves at speed_m_s regardless of the (lagging) measured pose,
    but never more than max_lead_m ahead of it. If the hand is low it first goes up.
    """

    def __init__(self, target, hz=10.0, speed_m_s=0.15, rot_speed_deg_s=45.0, max_lead_m=0.06,
                 lift_first_m=0.03, reach_m=0.015, reach_deg=6.0, max_duration_s=12.0):
        self.target = np.asarray(target, dtype=np.float64)
        self.step = float(speed_m_s) / hz
        self.rot_step = np.deg2rad(float(rot_speed_deg_s)) / hz
        self.max_lead = float(max_lead_m)
        self.lift_first = float(lift_first_m)
        self.reach = float(reach_m)
        self.reach_rad = np.deg2rad(float(reach_deg))
        self.max_duration = float(max_duration_s)
        self.active = False

    def start(self, meas, now):
        meas = np.asarray(meas, dtype=np.float64)
        self.pos = meas[:3].copy()
        self.rot = Rotation.from_quat(meas[3:7])
        self.t_start = now
        self.t_settled = None
        self.active = True

    def step_cmd(self, meas, now):
        """Returns (command pose, status) with status in {'moving', 'done', 'timeout'}."""
        meas = np.asarray(meas, dtype=np.float64)
        tgt_p = self.target[:3]
        tgt_r = Rotation.from_quat(self.target[3:7])
        # waypoint: straight up first if the hand is well below the ready height
        goal = tgt_p.copy()
        if self.pos[2] < tgt_p[2] - self.lift_first:
            goal = np.array([self.pos[0], self.pos[1], tgt_p[2]])
        d = goal - self.pos
        n = float(np.linalg.norm(d))
        self.pos = goal if n <= self.step else self.pos + d * (self.step / n)
        rel = (tgt_r * self.rot.inv()).as_rotvec()
        a = float(np.linalg.norm(rel))
        self.rot = tgt_r if a <= self.rot_step else Rotation.from_rotvec(rel * (self.rot_step / a)) * self.rot
        # never more than max_lead ahead of the measured position
        lead = self.pos - meas[:3]
        nl = float(np.linalg.norm(lead))
        cmd_p = self.pos if nl <= self.max_lead else meas[:3] + lead * (self.max_lead / nl)
        q = _quat_same_hemisphere(self.rot.as_quat(), self.target[3:7])
        cmd = np.concatenate([cmd_p, q]).astype(np.float32)
        # reached?
        dist = float(np.linalg.norm(tgt_p - meas[:3]))
        ang = float(np.linalg.norm((tgt_r * Rotation.from_quat(meas[3:7]).inv()).as_rotvec()))
        if dist <= self.reach and ang <= self.reach_rad:
            if self.t_settled is None:
                self.t_settled = now
            elif now - self.t_settled >= 0.3:
                self.active = False
                return cmd, "done"
        else:
            self.t_settled = None
        if now - self.t_start >= self.max_duration:
            self.active = False
            return cmd, "timeout"
        return cmd, "moving"


FINGER_JOINTS = {"thumb": [3, 4], "index": [6, 7], "middle": [9, 10], "ring": [12, 13], "pinky": [15, 16]}
MCP4 = [6, 9, 12, 15]


class GraspRetryDetector:
    """[PATCH v6] Classifies each grasp attempt and counts consecutive failures.

    Attempt = commanded mean MCP above close_deg for at least min_closed_steps.
      success     : something in the hand (mean MCP gap >= held_gap) and z >= closing z + lift_m
      fail_empty  : after the hand lag, mean MCP gap < empty_gap for 2 steps (closed on nothing)
      fail_reopen : hand reopened before a success (slipped, gave up)
    Per-finger gaps (command - measure, degrees) of the first settled steps are kept: a finger
    stopped much earlier than the others is probably resting on the cube.
    """

    def __init__(self, close_deg=50.0, open_deg=30.0, settle_steps=4, min_closed_steps=4,
                 empty_gap_deg=8.0, empty_steps=2, held_gap_deg=10.0, lift_m=0.03,
                 block_deg=15.0, block_margin_deg=10.0, score_steps=4):
        self.close_deg = float(close_deg)
        self.open_deg = float(open_deg)
        self.settle_steps = int(settle_steps)
        self.min_closed_steps = int(min_closed_steps)
        self.empty_gap = float(empty_gap_deg)
        self.empty_steps = int(empty_steps)
        self.held_gap = float(held_gap_deg)
        self.lift = float(lift_m)
        self.block_deg = float(block_deg)
        self.block_margin = float(block_margin_deg)
        self.score_steps = int(score_steps)
        self.reset()

    def reset(self):
        self.fails = 0
        self.last_scores = None
        self._new_attempt()

    def _new_attempt(self):
        self.closed_steps = 0
        self.z0 = None
        self.done = False
        self.empty_count = 0
        self.scores = []

    @staticmethod
    def finger_scores(gap_deg):
        s = {}
        for name, js in FINGER_JOINTS.items():
            g = gap_deg[js]
            s[name] = float(np.abs(g).mean() if name == "thumb" else g.mean())
        return s

    def blocked_finger(self):
        """(name, scores) of the finger stopped by the cube in the last failed attempt, or (None, scores)."""
        if not self.last_scores:
            return None, {}
        names = list(FINGER_JOINTS)
        avg = {n: float(np.mean([s[n] for s in self.last_scores])) for n in names}
        best = max(names, key=lambda n: avg[n])
        others = float(np.median([avg[n] for n in names if n != best]))
        if avg[best] >= self.block_deg and avg[best] - others >= self.block_margin:
            return best, avg
        return None, avg

    def _fail(self, kind):
        self.done = True
        self.fails += 1
        self.last_scores = list(self.scores)
        return kind

    def update(self, hand_cmd, hand_meas, z):
        """hand_cmd, hand_meas in radians (same coordinates); z measured EE height [m].
        Returns None, 'success', 'fail_empty' or 'fail_reopen'."""
        cmd = np.asarray(hand_cmd, dtype=np.float64).reshape(-1)
        meas = np.asarray(hand_meas, dtype=np.float64).reshape(-1)[:len(cmd)]
        if len(cmd) < 17 or len(meas) < 17:
            return None
        closure = float(np.rad2deg(cmd[MCP4].mean()))
        if closure >= self.close_deg:
            if self.z0 is None:
                self.z0 = float(z)
            self.closed_steps += 1
            if self.done or self.closed_steps <= self.settle_steps:
                return None
            gap = np.rad2deg(cmd - meas)
            if len(self.scores) < self.score_steps:
                self.scores.append(self.finger_scores(gap))
            mean_gap = float(gap[MCP4].mean())
            self.empty_count = self.empty_count + 1 if mean_gap < self.empty_gap else 0
            if self.empty_count >= self.empty_steps:
                return self._fail("fail_empty")
            if mean_gap >= self.held_gap and float(z) - self.z0 >= self.lift:
                self.done = True
                self.fails = 0
                return "success"
            return None
        if closure < self.open_deg:
            ev = None
            if self.z0 is not None and not self.done and self.closed_steps >= self.min_closed_steps:
                ev = self._fail("fail_reopen")
            self._new_attempt()
            return ev
        return None


class NudgePlanner:
    """[PATCH v6] Direction of the nudge after repeated missed grasps (unit vector in base xy)."""

    def __init__(self, pinky_dir=None, fingertip_dir=None, finger_dirs=None, seed=None):
        def unit(v):
            if v is None:
                return None
            v = np.asarray(v, dtype=np.float64).reshape(-1)[:2]
            n = float(np.linalg.norm(v))
            return v / n if n > 1e-6 else None
        self.p_ref = unit(pinky_dir)
        self.f_ref = unit(fingertip_dir)
        self.finger_dirs = {k: np.asarray(v, dtype=np.float64)
                            for k, v in (finger_dirs or {}).items()}
        self.rng = np.random.default_rng(seed)
        self.ref_rot = None
        self.last_angle = None

    @property
    def has_axes(self):
        return self.p_ref is not None and self.f_ref is not None

    def _axis_now(self, v_ref, quat_now):
        """Horizontal direction of a hand-fixed axis that pointed along v_ref at the reference pose."""
        if self.ref_rot is None or quat_now is None:
            return v_ref
        try:
            r_now = Rotation.from_quat(np.asarray(quat_now, dtype=np.float64))
        except ValueError:
            return v_ref
        v_ee = self.ref_rot.inv().apply(np.r_[v_ref, 0.0])
        v = r_now.apply(v_ee)[:2]
        n = float(np.linalg.norm(v))
        return v / n if n > 0.3 else v_ref

    def choose(self, finger, quat_now):
        """Returns (unit xy direction, source string)."""
        if finger is not None and self.has_axes and finger in self.finger_dirs:
            cp, cf = self.finger_dirs[finger]
            d = cp * self._axis_now(self.p_ref, quat_now) + cf * self._axis_now(self.f_ref, quat_now)
            n = float(np.linalg.norm(d))
            if n > 1e-6:
                d = d / n
                self.last_angle = float(np.arctan2(d[1], d[0]))
                return d, f"finger:{finger}"
        if self.last_angle is None:
            a = float(self.rng.uniform(-np.pi, np.pi))
        else:
            a = self.last_angle + np.pi / 2 + float(self.rng.uniform(-np.pi / 6, np.pi / 6))
        self.last_angle = a
        return np.array([np.cos(a), np.sin(a)]), "search"


class NudgeMotion:
    """[PATCH v6] Fast move: straight up by up_m, then sideways by shift_m; orientation held."""

    def __init__(self, hz=10.0, speed_m_s=0.25, max_lead_m=0.06, reach_m=0.01, max_duration_s=2.5):
        self.step = float(speed_m_s) / hz
        self.max_lead = float(max_lead_m)
        self.reach = float(reach_m)
        self.max_duration = float(max_duration_s)
        self.active = False

    def start(self, meas, d_xy, up_m, shift_m, now):
        meas = np.asarray(meas, dtype=np.float64)
        p0 = meas[:3].copy()
        up = p0 + np.array([0.0, 0.0, float(up_m)])
        side = up + float(shift_m) * np.array([d_xy[0], d_xy[1], 0.0])
        self.waypoints = [up, side]
        self.k = 0
        self.pos = p0
        self.quat = meas[3:7] / np.linalg.norm(meas[3:7])
        self.t_start = now
        self.active = True

    def step_cmd(self, meas, now):
        """Returns (command pose, status) with status in {'moving', 'done', 'timeout'}."""
        meas = np.asarray(meas, dtype=np.float64)
        budget = self.step
        while budget > 1e-9 and self.k < len(self.waypoints):
            d = self.waypoints[self.k] - self.pos
            n = float(np.linalg.norm(d))
            if n <= budget:
                self.pos = self.waypoints[self.k].copy()
                budget -= n
                self.k += 1
            else:
                self.pos = self.pos + d * (budget / n)
                budget = 0.0
        lead = self.pos - meas[:3]
        nl = float(np.linalg.norm(lead))
        cmd_p = self.pos if nl <= self.max_lead else meas[:3] + lead * (self.max_lead / nl)
        cmd = np.concatenate([cmd_p, self.quat]).astype(np.float32)
        if self.k >= len(self.waypoints) and float(np.linalg.norm(self.waypoints[-1] - meas[:3])) <= self.reach:
            self.active = False
            return cmd, "done"
        if now - self.t_start >= self.max_duration:
            self.active = False
            return cmd, "timeout"
        return cmd, "moving"


# >>> [PATCH v9] cube colour detector and switch (no ROS dependencies)

# OpenCV HSV: H in [0,180), S,V in [0,255]
HSV_RANGES = {
    "red": [((0, 120, 60), (8, 255, 255)), ((170, 120, 60), (180, 255, 255))],
    "blue": [((88, 110, 40), (112, 255, 255))],
    "yellow": [((21, 140, 150), (34, 255, 255))],
}
WOOD = ((11, 110, 60), (20, 255, 215))  # table surface
TABLE_ERODE = 4  # px at WORK_W; negative = grow the table area
WORK_W = 480  # images are resized to this width (keeps aspect)


def table_mask(hsv):
    """Convex hull of the largest wood-coloured region, slightly eroded (None if no table found)."""
    wood = cv2.inRange(hsv, np.array(WOOD[0], np.uint8), np.array(WOOD[1], np.uint8))
    wood = cv2.morphologyEx(wood, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(wood, 8)
    if n < 2:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[i, cv2.CC_STAT_AREA] < 0.08 * wood.size:
        return None
    pts = np.column_stack(np.nonzero(lab == i))[:, ::-1].astype(np.int32)
    hull = cv2.convexHull(pts)
    m = np.zeros_like(wood)
    cv2.fillConvexPoly(m, hull, 255)
    k = np.ones((2 * abs(TABLE_ERODE) + 1,) * 2, np.uint8)
    return cv2.erode(m, k) if TABLE_ERODE >= 0 else cv2.dilate(m, k)


def _blobs(mask, img_area, min_frac, max_frac, border):
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask, 8)
    h, w = mask.shape
    out = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if not (min_frac * img_area <= area <= max_frac * img_area):
            continue
        fill = area / float(bw * bh)
        aspect = max(bw, bh) / max(1, min(bw, bh))
        if fill < 0.45 or aspect > 2.5:
            continue  # not compact
        out.append({"area": int(area), "center": (float(cent[i][0]), float(cent[i][1])), "fill": round(fill, 2)})
    return out


def detect_cube_color(img_rgb, min_frac=0.0008, max_frac=0.02, border=2, ratio=2.0):
    h0, w0 = img_rgb.shape[:2]
    s = WORK_W / float(w0)
    img = cv2.resize(img_rgb, (WORK_W, int(round(h0 * s))), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    kernel = np.ones((3, 3), np.uint8)
    area = img.shape[0] * img.shape[1]
    table = table_mask(hsv)
    if table is None:
        return None, {"reason": "no table found"}
    found = {}
    for c, ranges in HSV_RANGES.items():
        m = np.zeros(img.shape[:2], np.uint8)
        for lo, hi in ranges:
            m |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
        m = cv2.morphologyEx(m & table, cv2.MORPH_OPEN, kernel)  # only on the table
        b = _blobs(m, area, min_frac, max_frac, border)
        if b:
            found[c] = max(b, key=lambda x: x["area"])
    info = {"candidates": {c: v["area"] for c, v in found.items()}}
    if not found:
        return None, info
    ranked = sorted(found.items(), key=lambda kv: -kv[1]["area"])
    if len(ranked) > 1 and ranked[0][1]["area"] < ratio * ranked[1][1]["area"]:
        info["reason"] = "ambiguous"
        return None, info
    info["blob"] = ranked[0][1]
    return ranked[0][0], info


class CubeColourSwitch:
    """[PATCH v9] Decides the cube colour from consecutive frames after 'start' (pure python, testable offline)."""
    def __init__(self, consecutive=4, window_s=4.0):
        self.consecutive = int(consecutive)
        self.window_s = float(window_s)
        self.reset()

    def reset(self):
        self.t0 = None
        self.colour = None        # decided colour
        self.done = False         # decided, or window over
        self.streak_colour = None
        self.streak = 0
        self.n_frames = 0
        self.last_key = None

    def update(self, img_rgb, now, frame_key=None):
        """Feed one frame. Returns the colour once, when it is decided; None otherwise."""
        if self.done:
            return None
        if self.t0 is None:
            self.t0 = now
        if now - self.t0 > self.window_s:
            self.done = True
            return None
        if frame_key is not None and frame_key == self.last_key:
            return None           # same camera frame as last step
        self.last_key = frame_key
        self.n_frames += 1
        colour, _ = detect_cube_color(img_rgb)
        if colour is None:
            self.streak_colour, self.streak = None, 0
            return None
        self.streak = self.streak + 1 if colour == self.streak_colour else 1
        self.streak_colour = colour
        if self.streak >= self.consecutive:
            self.colour, self.done = colour, True
            return colour
        return None
# <<< [PATCH v9]


class CameraListener(Node):
    def __init__(self, camera_topic, name, node):
        self.camera_topic = camera_topic
        self.lock = Lock()
        self.image = None
        self.image_stamp = None
        self.name = name
        self.im_subscriber = node.create_subscription(
            Image, self.camera_topic, self.recv_im,
            QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, durability=DurabilityPolicy.VOLATILE),
            callback_group=node.observation_callbacks,
        )

    def recv_im(self, msg: Image):
        with self.lock:
            self.image = msg
            self.image_stamp = msg.header.stamp

    def get_im(self):
        with self.lock:
            return deepcopy(self.image), self.image_stamp


class PolicyPlayerAgent(Node):
    @staticmethod
    def _is_arm_key(key):
        """Arm keys carry a 7-dim PoseStamped; hand keys a Float32MultiArray."""
        return "arm" in key

    @staticmethod
    def _is_hand_key(key):
        """[PATCH v4] hand joint keys (padded to hand_qpos_dim, offsets applied)."""
        return "hand" in key

    def __init__(self):
        super().__init__("policy_publisher")

        # --- Declare and get parameters ---
        self.declare_parameter("policy_ckpt_path", "")   # assume the policy ckpt is saved with its config
        self.declare_parameter("hand_qpos_dim", 17)
        self.declare_parameter("preview", False)
        self.declare_parameter("allow_arm_init", False)
        self.declare_parameter("arm_init_pose", "")
        self.preview = self.get_parameter("preview").value
        self.allow_arm_init = self.get_parameter("allow_arm_init").value and not self.preview
        arm_init_pose = self.get_parameter("arm_init_pose").value
        self.arm_init_target = None
        if self.allow_arm_init and arm_init_pose:
            target = np.asarray(yaml.safe_load(arm_init_pose), dtype=np.float64)
            if target.shape != (7,) or not np.isfinite(target).all() or not np.isclose(
                np.linalg.norm(target[3:]), 1.0, atol=0.001
            ):
                raise ValueError("arm_init_pose must be [x, y, z, qx, qy, qz, qw] with a unit quaternion")
            self.arm_init_target = target
        self.declare_parameter("logfile_root", "")      # root directory for logging

        self.declare_parameter("inference_cfg_file", "")
        self.policy_ckpt_path = self.get_parameter("policy_ckpt_path").value
        self.hand_qpos_dim = self.get_parameter("hand_qpos_dim").value
        self.logfile_root = self.get_parameter("logfile_root").value

        self.control_freq_hz = 10
        self.max_observation_age = 2.0 / self.control_freq_hz

        # --- Load the inference config (cameras / observation / action mapping) ---
        self.inference_cfg_file = self.get_parameter("inference_cfg_file").value
        if self.inference_cfg_file == "":
            raise RuntimeError("inference_cfg_file parameter is required")
        with open(self.inference_cfg_file, "r") as f:
            inference_config = yaml.safe_load(f)
        self.rgb_process_dict = inference_config.get("rgb_process_dict", {}) or {}
        self.resize_image_size = tuple(inference_config.get("rgb_resize_size", [224, 224]))
        self.hand_qpos_dim = inference_config.get("hand_qpos_dim", self.hand_qpos_dim)
        camera_topics = inference_config["camera_topics"]
        camera_names = inference_config["camera_names"]
        self.observations_cfg = inference_config["observations"]  # obs_key -> ros topic
        self.actions_cfg = inference_config["actions"]
        self.arm_command_frame = inference_config.get("arm_command_frame")

        # [PATCH] optional runtime settings (see module docstring)
        patches = inference_config.get("runtime_patches", {}) or {}
        self.renormalize_quat = bool(patches.get("renormalize_quat", True))
        self.quat_renorm_tol = float(patches.get("quat_renorm_tol", 0.05))
        self.log_timing = bool(patches.get("log_timing", True))
        self.arm_stall_warning = bool(patches.get("arm_stall_warning", True))
        # Diffusion + DINOv2 can take 150-170 ms per prediction on the robot laptop: with the
        # default 0.2 s limit, the age re-check after the forward discards the output and resets
        # the policy (aggregation buffer and history included).
        self.max_observation_age = float(patches.get("max_observation_age", self.max_observation_age))
        self.recheck_age_after_forward = bool(patches.get("recheck_age_after_forward", True))
        # Calibration offset of single hand joints between data collection and today, in degrees.
        # The policy keeps working in the coordinates of the demos: offset subtracted from the
        # observed hand joints and added to the commanded ones.
        self.hand_joint_offsets = {int(j): float(np.deg2rad(v))
                                   for j, v in (patches.get("hand_joint_offsets_deg", {}) or {}).items()}
        latch_cfg = patches.get("hand_latch", {}) or {}
        self.hand_latch = None
        if latch_cfg.get("enabled", False):
            self.hand_latch = HandLatch(
                joints=latch_cfg.get("joints", [6, 9, 12, 15]),
                close_deg=latch_cfg.get("close_deg", 50.0),
                open_deg=latch_cfg.get("open_deg", 30.0),
                release_steps=latch_cfg.get("release_steps", 5),
            )
        self.n_discards = 0                 # discards since the last logged step
        self.last_discard_reason = ""
        self.n_quat_renorm = 0              # renormalizations since the last logged step
        self.max_quat_dev = 0.0             # largest |q|-1 seen since the last logged step
        self.timing_hist = deque(maxlen=50)
        self.stall_start = None             # (t, measured position) when the arm started lagging

        # [PATCH v3] future stamps, arm safety filter, auto-home
        self.max_future_obs_age = float(patches.get("max_future_obs_age", 0.05))
        safety_cfg = patches.get("arm_safety", {}) or {}
        self.arm_safety = None
        if safety_cfg.get("enabled", True):
            self.arm_safety = ArmSafetyFilter(
                max_lead_m=safety_cfg.get("max_lead_m", 0.08),
                max_push_down_m=safety_cfg.get("max_push_down_m", 0.04),
                max_rot_lead_deg=safety_cfg.get("max_rot_lead_deg", 30.0),
                box_min=safety_cfg.get("box_min"),
                box_max=safety_cfg.get("box_max"),
                quat_tol=self.quat_renorm_tol,
            )
        self.safety_counts = {}             # limit name -> count since the last logged step
        home_cfg = patches.get("auto_home", {}) or {}
        self.auto_home = None
        self.home_motion = None
        self.home_hand_cmd = None           # first hand command of the run (open hand at the ready pose)
        self.n_auto_home = 0
        self.last_home_reason = ""
        if home_cfg.get("enabled", False):
            if self.arm_init_target is None or self.preview:
                self.get_logger().error(
                    "[PATCH v3] auto_home needs live mode, allow_arm_init:=true and arm_init_pose: disabled.")
            else:
                self.auto_home = AutoHomeDetector(
                    close_deg=home_cfg.get("close_deg", 50.0),
                    open_deg=home_cfg.get("open_deg", 30.0),
                    lift_m=home_cfg.get("lift_m", 0.04),
                    release_steps=home_cfg.get("release_steps", 3),
                    settle_s=home_cfg.get("settle_s", 0.5),
                    timeout_s=home_cfg.get("timeout_s", 20.0),
                    after_release=home_cfg.get("after_release", True),
                )
                self.home_motion = HomeMotion(
                    self.arm_init_target, hz=self.control_freq_hz,
                    speed_m_s=home_cfg.get("speed_m_s", 0.15),
                    rot_speed_deg_s=home_cfg.get("rot_speed_deg_s", 45.0),
                    max_lead_m=home_cfg.get("max_lead_m", 0.06),
                    lift_first_m=home_cfg.get("lift_first_m", 0.03),
                    reach_m=home_cfg.get("reach_m", 0.015),
                    reach_deg=home_cfg.get("reach_deg", 6.0),
                    max_duration_s=home_cfg.get("max_duration_s", 12.0),
                )
        # [PATCH v8] hand weighting in temporal aggregation (see module docstring)
        _hk = patches.get("hand_aggr_k", None)
        self.hand_aggr_k = None if _hk is None else float(_hk)
        # [PATCH v6] retry after repeated missed grasps
        retry_cfg = patches.get("grasp_retry", {}) or {}
        self.grasp_retry = None
        self.nudge_planner = None
        self.nudge_motion = None
        self.open_hand_cmd = None
        self.n_nudges = 0
        self.last_nudge_info = ""
        if retry_cfg.get("enabled", False):
            if self.preview:
                self.get_logger().error("[PATCH v6] grasp_retry needs live mode: disabled.")
            else:
                self.retry_max_failures = int(retry_cfg.get("max_failures", 3))
                self.retry_up = float(retry_cfg.get("up_m", 0.03))
                self.retry_shift = float(retry_cfg.get("shift_m", 0.025))
                self.grasp_retry = GraspRetryDetector(
                    close_deg=retry_cfg.get("close_deg", 50.0),
                    open_deg=retry_cfg.get("open_deg", 30.0),
                    settle_steps=retry_cfg.get("settle_steps", 4),
                    min_closed_steps=retry_cfg.get("min_closed_steps", 4),
                    empty_gap_deg=retry_cfg.get("empty_gap_deg", 8.0),
                    held_gap_deg=retry_cfg.get("held_gap_deg", 10.0),
                    lift_m=retry_cfg.get("lift_m", 0.03),
                    block_deg=retry_cfg.get("block_deg", 15.0),
                    block_margin_deg=retry_cfg.get("block_margin_deg", 10.0),
                )
                default_dirs = {"thumb": [0.0, -1.0], "index": [-0.5, 1.0], "middle": [0.0, 1.0],
                                "ring": [0.5, 1.0], "pinky": [1.0, 0.5]}
                self.nudge_planner = NudgePlanner(
                    pinky_dir=retry_cfg.get("pinky_dir"),
                    fingertip_dir=retry_cfg.get("fingertip_dir"),
                    finger_dirs={**default_dirs, **(retry_cfg.get("finger_dirs") or {})},
                    seed=retry_cfg.get("seed"),
                )
                if self.arm_init_target is not None:
                    self.nudge_planner.ref_rot = Rotation.from_quat(self.arm_init_target[3:7])
                self.nudge_motion = NudgeMotion(
                    hz=self.control_freq_hz,
                    speed_m_s=retry_cfg.get("speed_m_s", 0.25),
                    max_lead_m=retry_cfg.get("max_lead_m", 0.06),
                    reach_m=retry_cfg.get("reach_m", 0.01),
                    max_duration_s=retry_cfg.get("max_duration_s", 2.5),
                )
        self.get_logger().info(
            f"[PATCH v6] grasp_retry={'off' if self.grasp_retry is None else f'after {self.retry_max_failures} misses, up {self.retry_up:.3f} m, shift {self.retry_shift:.3f} m, finger cue ' + ('on' if self.nudge_planner.has_axes else 'off (pinky_dir/fingertip_dir not set)')}"
        )
        extra_obs = [k for k in self.observations_cfg if not self._is_arm_key(k) and not self._is_hand_key(k)]
        if extra_obs:
            self.get_logger().info(f"[PATCH v4] extra low-dim observations (not padded): {extra_obs}")
        self.get_logger().info(
            f"[PATCH v3] max_future_obs_age={self.max_future_obs_age:.2f} "
            f"arm_safety={'on' if self.arm_safety else 'off'}"
            + (f" (lead {self.arm_safety.max_lead}, push_down {self.arm_safety.max_push_down}, "
               f"box {safety_cfg.get('box_min')}..{safety_cfg.get('box_max')})" if self.arm_safety else "")
            + f" auto_home={'on' if self.auto_home else 'off'}"
        )
        self.get_logger().info(
            f"[PATCH] renormalize_quat={self.renormalize_quat} log_timing={self.log_timing} "
            f"arm_stall_warning={self.arm_stall_warning} hand_latch={'on' if self.hand_latch else 'off'} "
            f"max_observation_age={self.max_observation_age:.2f} recheck_age_after_forward={self.recheck_age_after_forward} "
            f"hand_joint_offsets_deg={ {j: round(float(np.rad2deg(v)), 1) for j, v in self.hand_joint_offsets.items()} }"
        )

        self.lock = Lock()
        self.observation_callbacks = MutuallyExclusiveCallbackGroup()

        # Relay only messages generated by this node. External messages sent
        # to the observable policy topics cannot pass through to the robot.
        self.action_pubs = {}
        self.control_pubs = {}
        for key, spec in self.actions_cfg.items():
            msg_type = PoseStamped if self._is_arm_key(key) else Float32MultiArray
            self.action_pubs[key] = self.create_publisher(msg_type, f"/policy_inference/{key}", 10)
            if not self.preview:
                self.control_pubs[key] = self.create_publisher(msg_type, spec["topic"], 1)

        # --- Observation subscribers + latest-value buffers (one per obs key) ---
        self.obs_values = {key: None for key in self.observations_cfg}
        self.obs_stamps = {key: None for key in self.observations_cfg}
        self.arm_observation_frames = {}
        self.obs_subs = {}
        for key, topic in self.observations_cfg.items():
            if self._is_arm_key(key):
                self.obs_subs[key] = self.create_subscription(
                    PoseStamped, topic, partial(self.arm_obs_callback, key=key), 10,
                    callback_group=self.observation_callbacks,
                )
            else:
                self.obs_subs[key] = self.create_subscription(
                    Float32MultiArray, topic, partial(self.hand_obs_callback, key=key), 10,
                    callback_group=self.observation_callbacks,
                )

        # --- Camera listeners ---
        self.camera_listeners = [
            CameraListener(camera_topic, camera_name, self)
            for camera_topic, camera_name in zip(camera_topics, camera_names)
        ]

        # --- Utils ---
        self.bridge = CvBridge()

        # [PATCH v5] distractor eraser
        er_cfg = patches.get("distractor_eraser", {}) or {}
        self.eraser = None
        self.eraser_target = None
        self.eraser_info = {}
        self.eraser_last_pub = 0.0
        if er_cfg.get("enabled", False):
            import importlib.util
            mod_path = os.path.expanduser(er_cfg.get("module_path", "~/rwr_gui/distractor_eraser.py"))
            spec = importlib.util.spec_from_file_location("distractor_eraser", mod_path)
            er_mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(er_mod)
            self.eraser_colors = er_mod.COLORS
            self.eraser = er_mod.DistractorEraser(er_mod.load_params(er_cfg.get("params_file") or None))
            self.eraser_apply = bool(er_cfg.get("apply", True))
            self.eraser_cams = list(er_cfg.get("cameras", ["side_view_images", "wrist_view_images"]))
            self.eraser_require_target = bool(er_cfg.get("require_target", True))
            self.eraser_log_masks = bool(er_cfg.get("log_masks", True))
            self.create_subscription(ROSString, er_cfg.get("target_topic", "/task_command/color"),
                                     self.eraser_target_callback, 10)
            self.eraser_pubs = {}
            if er_cfg.get("publish_debug", True):
                for cam in self.eraser_cams:
                    self.eraser_pubs[cam] = self.create_publisher(Image, f"/eraser/{cam}", 1)
            self.get_logger().info(
                f"[PATCH v5] distractor eraser ON ({'apply' if self.eraser_apply else 'DRY RUN'}) on "
                f"{self.eraser_cams}, module {mod_path}, params {er_cfg.get('params_file') or 'defaults'}")

        # --- Load policy ---
        print(f"About to load policy")
        self.policy = get_policy_from_ckpt(self.policy_ckpt_path)
        self.policy.reset_policy()
        self.apply_hand_aggr_k(self.hand_aggr_k)  # [PATCH v8]

        # [PATCH v9] policy switch by cube colour
        self.base_policy = self.policy
        self.colour_policies = {}
        self.colour_switch = None
        sw_cfg = patches.get("policy_switch", {}) or {}
        if sw_cfg.get("enabled", False):
            self.switch_paths = {str(c).lower(): os.path.expanduser(str(p))
                                 for c, p in (sw_cfg.get("policies") or {}).items() if p}
            unknown = set(self.switch_paths) - set(HSV_RANGES)
            if unknown:
                raise ValueError(f"[PATCH v9] unknown colours in policy_switch.policies: {sorted(unknown)}")
            for c, path in self.switch_paths.items():
                if not os.path.exists(path):
                    raise FileNotFoundError(f"[PATCH v9] {c} policy not found: {path}")
            self.switch_camera = sw_cfg.get("camera", "side_view_images")
            cams = {cam.name: cam for cam in self.camera_listeners}
            if self.switch_camera not in cams:
                raise ValueError(f"[PATCH v9] camera {self.switch_camera!r} not in camera_names {list(cams)}")
            self.switch_listener = cams[self.switch_camera]
            self.colour_switch = CubeColourSwitch(sw_cfg.get("consecutive", 4), sw_cfg.get("window_s", 4.0))
            self.switch_select = str(sw_cfg.get("select", "detector")).lower()
            if self.switch_select not in ("detector", "command"):
                raise ValueError(f"[PATCH v9] policy_switch.select must be detector or command, not {self.switch_select!r}")
            self.commanded_colour = None
            if self.switch_select == "command":
                self.switch_command_topic = sw_cfg.get("command_topic", "/task_command/color")
                self.switch_command_sub = self.create_subscription(
                    ROSString, self.switch_command_topic, self.switch_command_callback, 10)
            if sw_cfg.get("preload", True):
                for c in self.switch_paths:
                    self.load_colour_policy(c)
            self.get_logger().info(
                f"[PATCH v9] policy switch ON ({self.switch_select}): base {self.policy_ckpt_path}, colour policies "
                f"{self.switch_paths}, camera {self.switch_camera}, {self.colour_switch.consecutive} frames, "
                f"window {self.colour_switch.window_s} s")

        # --- State variables ---
        self.running_policy = False
        self.log_file = None
        self.log_filename = None
        self.step_idx = 0
        self.policy_stamp = None
        self.arm_init_deadline = None
        self.arm_init_settled_at = None
        self.arm_init_failed = False

        # --- Command Subscriber ---
        self.command_sub = self.create_subscription(
            ROSString, "/model_inference_command", self.command_callback, 10
        )

        # --- Timer for policy execution ---
        self.policy_timer = self.create_timer(1 / self.control_freq_hz, self.run_policy_cb)
        # Maintain a step counter to name groups incrementally

    def command_callback(self, msg: ROSString):
        """Handle commands received via /model_inference_command."""
        command = msg.data.strip().lower()
        if command == "start":
            if self.arm_init_deadline is not None or self.arm_init_failed:
                self.get_logger().warn("Arm initialization is pending or failed. Finish it, retry init_arm, or reset.")
                return
            if not self.running_policy:
                if not self.policy_switch_ready():  # [PATCH v9]
                    return
                self.reset_policy_switch()  # [PATCH v9]
                self.start_logging()
                self.policy.reset_policy()
                self.policy_stamp = None
                self.reset_patch_state()  # [PATCH]
                self.running_policy = True
                self.get_logger().info("Policy started.")
        elif command == "stop":
            if self.arm_init_deadline is not None:
                self.abort_arm_init("stopped by operator")
            if self.running_policy:
                self.running_policy = False
                self.stop_logging()
                self.get_logger().info("Policy stopped.")
        elif command == "reset":
            if self.running_policy or self.arm_init_deadline is not None:
                self.get_logger().warn("Stop policy execution or arm initialization before resetting.")
                return
            self.reset_policy_switch()  # [PATCH v9]
            self.policy.reset_policy()
            self.policy_stamp = None
            self.arm_init_failed = False
            self.reset_patch_state()  # [PATCH]
            self.get_logger().info("Policy state reset.")
        elif command == "init_arm":
            self.start_arm_init()
        elif command == "quit":
            self.get_logger().info("Exiting.")
            rclpy.try_shutdown()
        else:
            self.get_logger().warn(f"Unknown command: {command}")

    def load_colour_policy(self, colour):
        """[PATCH v9] Load (once) the single-colour policy for `colour`."""
        if colour not in self.colour_policies:
            self.get_logger().info(f"[PATCH v9] loading {colour} policy {self.switch_paths[colour]}")
            pol = get_policy_from_ckpt(self.switch_paths[colour])
            pol.reset_policy()
            base, self.policy = self.policy, pol
            try:
                self.apply_hand_aggr_k(self.hand_aggr_k)  # [PATCH v8] same hand weighting as the base policy
            finally:
                self.policy = base
            self.colour_policies[colour] = pol
        return self.colour_policies[colour]

    def switch_command_callback(self, msg):
        """[PATCH v9] select: command -> remember the commanded target colour (used at the next 'start')."""
        colour = msg.data.strip().lower()
        if colour not in self.switch_paths:
            self.get_logger().error(f"[PATCH v9] commanded colour {colour!r} has no policy; configured: {list(self.switch_paths)}")
            return
        if colour != self.commanded_colour:
            self.commanded_colour = colour
            note = " (applies at the next 'start')" if self.running_policy else ""
            self.get_logger().info(f"[PATCH v9] target colour set to {colour.upper()}{note}")

    def policy_switch_ready(self):
        """[PATCH v9] select: command -> 'start' needs a commanded colour first."""
        if self.colour_switch is None or self.switch_select != "command":
            return True
        if self.commanded_colour is None:
            self.get_logger().warn(
                f"[PATCH v9] not starting: no target colour yet. Publish red|blue|yellow on {self.switch_command_topic}")
            return False
        return True

    def reset_policy_switch(self):
        """[PATCH v9] Back to the base policy and a fresh colour detection (detector), or straight to the
        commanded colour's policy (command)."""
        if self.colour_switch is None:
            return
        self.colour_switch.reset()
        if self.switch_select == "command" and self.commanded_colour is not None:
            pol = self.load_colour_policy(self.commanded_colour)
            pol.reset_policy()
            self.policy = pol
            self.colour_switch.colour, self.colour_switch.done = self.commanded_colour, True
            self.get_logger().info(f"[PATCH v9] running the {self.commanded_colour} policy (commanded colour)")
            return
        self.policy = self.base_policy

    def update_policy_switch(self):
        """[PATCH v9] Feed the newest frame to the detector; switch policy once the colour is decided."""
        sw = self.colour_switch
        if sw is None or sw.done:
            return
        msg, stamp = self.switch_listener.get_im()
        if msg is None:
            return
        key = (stamp.sec, stamp.nanosec) if stamp is not None else None
        colour = sw.update(self.bridge.imgmsg_to_cv2(msg, "rgb8"), time.monotonic(), key)
        if colour is None:
            if sw.done:
                self.get_logger().warn(
                    f"[PATCH v9] no cube colour decided within {sw.window_s} s ({sw.n_frames} frames): "
                    f"base policy keeps running")
            return
        if colour not in self.switch_paths:
            self.get_logger().warn(
                f"[PATCH v9] detected {colour}, no {colour} policy configured: base policy keeps running")
            return
        pol = self.load_colour_policy(colour)
        pol.reset_policy()
        self.policy = pol
        self.policy_stamp = None
        self.get_logger().info(
            f"[PATCH v9] cube colour {colour.upper()} after {sw.n_frames} frames "
            f"({time.monotonic() - sw.t0:.1f} s): switched to the {colour} policy")

    def reset_patch_state(self):
        """[PATCH] Clear the latch, counters and stall detector."""
        if self.hand_latch is not None:
            self.hand_latch.reset()
        self.n_discards = 0
        self.last_discard_reason = ""
        self.n_quat_renorm = 0
        self.max_quat_dev = 0.0
        self.timing_hist.clear()
        self.stall_start = None
        # [PATCH v3]
        self.safety_counts = {}
        self.n_auto_home = 0
        self.last_home_reason = ""
        self.home_hand_cmd = None
        if self.auto_home is not None:
            self.auto_home.reset(time.monotonic())
            self.home_motion.active = False
        # [PATCH v6]
        self.open_hand_cmd = None
        self.n_nudges = 0
        self.last_nudge_info = ""
        if self.grasp_retry is not None:
            self.grasp_retry.reset()
            self.nudge_motion.active = False
            self.nudge_planner.last_angle = None

    def hand_meas_in_cmd_coords(self, qpos_hand):
        """[PATCH v6] measured hand joints in the coordinates of the published command."""
        meas = np.array(qpos_hand, dtype=np.float64).reshape(-1)
        for j, off in self.hand_joint_offsets.items():
            if j < len(meas):
                meas[j] += off
        return meas

    def start_nudge(self, finger, scores):
        """[PATCH v6] Leave the policy for a quick up-and-sideways move, then predict again."""
        with self.lock:
            current = self.obs_values["qpos_arm"]
        if current is None:
            return
        current = np.asarray(current, dtype=np.float64)
        if self.nudge_planner.ref_rot is None:
            self.nudge_planner.ref_rot = Rotation.from_quat(current[3:7] / np.linalg.norm(current[3:7]))
        d, source = self.nudge_planner.choose(finger, current[3:7])
        self.nudge_motion.start(current, d, self.retry_up, self.retry_shift, time.monotonic())
        self.n_nudges += 1
        sc = " ".join(f"{k}={v:.0f}" for k, v in scores.items())
        self.last_nudge_info = f"{source} dir=({d[0]:+.2f},{d[1]:+.2f})"
        self.get_logger().info(
            f"[grasp_retry] {self.retry_max_failures} missed grasps in a row -> nudge #{self.n_nudges}: "
            f"{self.last_nudge_info}, up {100 * self.retry_up:.1f} cm, shift {100 * self.retry_shift:.1f} cm "
            f"(finger gaps deg: {sc})")

    def run_nudge(self):
        """[PATCH v6] One 10 Hz step of the nudge; the hand is kept open."""
        now = time.monotonic()
        with self.lock:
            current = self.obs_values["qpos_arm"]
            stamp = self.obs_stamps["qpos_arm"]
        if current is None or self.observation_problems({"qpos_arm": stamp}):
            return
        cmd, status = self.nudge_motion.step_cmd(current, now)
        if self.arm_safety is not None:
            cmd, _ = self.arm_safety(cmd, current)
        stamp_msg = self.get_clock().now().to_msg()
        arm_msg = self.pose_message(np.asarray(cmd, dtype=np.float32), stamp_msg)
        self.action_pubs["actions_arm"].publish(arm_msg)
        if "actions_arm" in self.control_pubs:
            self.control_pubs["actions_arm"].publish(arm_msg)
        hand = self.open_hand_cmd if self.open_hand_cmd is not None else self.home_hand_cmd
        if hand is not None and "actions_hand" in self.action_pubs:
            hand_msg = numpy_to_float32_multiarray(hand)
            self.action_pubs["actions_hand"].publish(hand_msg)
            if "actions_hand" in self.control_pubs:
                self.control_pubs["actions_hand"].publish(hand_msg)
        if status != "moving":
            if status == "timeout":
                self.get_logger().warn("[grasp_retry] nudge target not reached in time: policy restarted anyway.")
            self.policy.reset_policy()
            self.policy_stamp = None
            if self.hand_latch is not None:
                self.hand_latch.reset()
            self.stall_start = None
            self.grasp_retry.fails = 0
            self.grasp_retry._new_attempt()
            if self.auto_home is not None:
                self.auto_home.reset(time.monotonic())

    def start_auto_home(self, reason):
        """[PATCH v3] Leave the policy and drive the arm back to the ready pose."""
        with self.lock:
            current = self.obs_values["qpos_arm"]
        if current is None:
            return
        self.home_motion.start(current, time.monotonic())
        self.n_auto_home += 1
        self.last_home_reason = reason
        self.get_logger().info(f"[auto_home] {reason}: going back to the ready pose.")

    def run_auto_home(self):
        """[PATCH v3] One 10 Hz step of the motion to the ready pose; the hand is kept open."""
        now = time.monotonic()
        with self.lock:
            current = self.obs_values["qpos_arm"]
            stamp = self.obs_stamps["qpos_arm"]
        if current is None or self.observation_problems({"qpos_arm": stamp}):
            return
        cmd, status = self.home_motion.step_cmd(current, now)
        stamp_msg = self.get_clock().now().to_msg()
        arm_msg = self.pose_message(cmd, stamp_msg)
        self.action_pubs["actions_arm"].publish(arm_msg)
        if "actions_arm" in self.control_pubs:
            self.control_pubs["actions_arm"].publish(arm_msg)
        if self.home_hand_cmd is not None and "actions_hand" in self.action_pubs:
            hand_msg = numpy_to_float32_multiarray(self.home_hand_cmd)
            self.action_pubs["actions_hand"].publish(hand_msg)
            if "actions_hand" in self.control_pubs:
                self.control_pubs["actions_hand"].publish(hand_msg)
        if status != "moving":
            if status == "timeout":
                self.get_logger().warn("[auto_home] ready pose not reached in time: resuming the policy anyway.")
            else:
                self.get_logger().info("[auto_home] ready pose reached: policy restarted.")
            # fresh start, exactly like after 'start' at the ready pose
            self.policy.reset_policy()
            self.policy_stamp = None
            if self.hand_latch is not None:
                self.hand_latch.reset()
            self.stall_start = None
            self.auto_home.reset(time.monotonic())
            if self.grasp_retry is not None:
                self.grasp_retry._new_attempt()

    def start_logging(self):
        """Start a new log file for the policy."""
        if self.log_file is not None:
            self.log_file.close()
            self.get_logger().info(f"Closed previous log file: {self.log_filename}")

        parent_dir = os.path.dirname(self.policy_ckpt_path)         # -> /.../20250117-231131_egocentric/checkpoints
        parent_parent_dir = os.path.dirname(parent_dir)             # -> /.../20250117-231131_egocentric
        experiment_name = os.path.basename(parent_parent_dir)       # -> 20250117-231131_egocentric

        ckpt_filename = os.path.basename(self.policy_ckpt_path)     # -> checkpoint_2150.pth
        ckpt_name_no_ext = os.path.splitext(ckpt_filename)[0]       # -> checkpoint_2150

        # 2) Use current time as the experiment timestamp
        current_time = time.strftime("%Y%m%d-%H%M%S")

        # 3) Construct the log filename
        self.logfile_folder = f"{experiment_name}-{ckpt_name_no_ext}"
        self.logfile_name = f"{current_time}.hdf5"
        os.makedirs(os.path.join(self.logfile_root, self.logfile_folder), exist_ok=True)
        # 4) Now open your HDF5 log file
        self.log_filename = os.path.join(self.logfile_root, self.logfile_folder, self.logfile_name)
        self.log_file = h5py.File(self.log_filename, "w")
        self.get_logger().info(f"Started new log file: {self.log_filename}")
        self.step_idx = 0  # Reset step index for the new log file

    def stop_logging(self):
        """Stop logging and close the log file."""
        if self.log_file is not None:
            self.log_file.close()
            self.get_logger().info(f"Closed log file: {self.log_filename}")
            self.log_file = None
            self.log_filename = None

    def rosimg_to_numpy_resized(self, img, crop,  K=None, D=None, rot90_k=0):
        """
        crop: top, bottom, left, right
        rot90_k, calles np.rot90, counterclockwise
        """
        img = self.bridge.imgmsg_to_cv2(img, "rgb8")
        h, w = img.shape[:2]
        DIM = (w, h)

        if K is not None and D is not None:
            K = np.array(K).reshape(3, 3)
            D = np.array(D).reshape(4, 1)

            new_K = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
            K, D, DIM, np.eye(3), balance=0.1
            )
            map1, map2 = cv2.fisheye.initUndistortRectifyMap(
                K, D, np.eye(3), new_K, DIM, cv2.CV_16SC2
            )
            undistorted_img = cv2.remap(img, map1, map2, interpolation=cv2.INTER_LINEAR)
            img = undistorted_img

        img = img[crop[0]:crop[1], crop[2]:crop[3]]

        resized = cv2.resize(img, self.resize_image_size).transpose(2, 0, 1) / 255.0
        if rot90_k != 0:
            resized = np.ascontiguousarray(np.rot90(resized, k=rot90_k, axes=(1, 2)))
        return resized

    def __del__(self):
        """Close the log file in destructor to handle Ctrl+C shutdown."""
        if hasattr(self, 'log_file') and self.log_file is not None:
            self.log_file.close()
            print(f"HDF5 file {self.log_filename} closed.")

    def start_arm_init(self):
        if not self.allow_arm_init or self.running_policy or self.arm_init_deadline is not None:
            self.get_logger().warn("init_arm requires live mode, allow_arm_init, and an idle policy.")
            return
        output = self.control_pubs.get("actions_arm")
        if (
            self.arm_init_target is None
            or not self.arm_command_frame
            or self.actions_cfg.get("actions_arm", {}).get("topic") != "/right/arm/end_effector_pose_cmd"
            or self.observations_cfg.get("qpos_arm") != "/right/arm/end_effector_pose"
            or output is None
            or output.get_subscription_count() == 0
        ):
            self.abort_arm_init("set a verified arm_init_pose and frame and check the right-arm controller connection")
            return
        self.arm_init_failed = False
        self.arm_init_settled_at = None
        self.arm_init_deadline = time.monotonic() + 90.0
        self.get_logger().info("Arm initialization started.")

    def abort_arm_init(self, reason):
        self.arm_init_deadline = None
        self.arm_init_failed = True
        self.get_logger().error(f"Arm initialization stopped: {reason}.")

    def run_arm_init(self):
        now = time.monotonic()
        if now >= self.arm_init_deadline:
            self.abort_arm_init("target not reached within 90 s")
            return
        with self.lock:
            current = self.obs_values["qpos_arm"]
            stamp = self.obs_stamps["qpos_arm"]
            frame = self.arm_observation_frames.get("qpos_arm")
        if (
            current is None or not np.isfinite(current).all()
            or not np.isclose(np.linalg.norm(current[3:]), 1.0, atol=0.001)
            or self.observation_problems({"qpos_arm": stamp})
            or frame != self.arm_command_frame
        ):
            self.abort_arm_init("right-arm feedback is missing, stale, or in a different frame")
            return

        target = self.arm_init_target
        offset = target[:3] - current[:3]
        distance = np.linalg.norm(offset)
        rotation = Rotation.from_quat(current[3:])
        correction = (Rotation.from_quat(target[3:]) * rotation.inv()).as_rotvec()
        angle = np.linalg.norm(correction)
        if distance <= 0.005 and angle <= np.deg2rad(3.0):
            if self.arm_init_settled_at is None:
                self.arm_init_settled_at = now
            elif now - self.arm_init_settled_at >= 0.3:
                self.arm_init_deadline = None
                self.get_logger().info("Arm reached init pose. Ready for start.")
            return

        self.arm_init_settled_at = None
        # Limit each requested displacement relative to the measured pose.
        # A stalled arm cannot accumulate commands further along the path.
        if distance > 0.002:
            offset *= 0.002 / distance
        if angle > 0.015:
            correction *= 0.015 / angle
        quaternion = (Rotation.from_rotvec(correction) * rotation).as_quat()
        next_pose = np.concatenate([current[:3] + offset, quaternion])
        self.control_pubs["actions_arm"].publish(
            self.pose_message(next_pose, self.get_clock().now().to_msg())
        )

    def pose_message(self, action, stamp):
        msg = PoseStamped()
        msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = action[:3].astype(np.float64)
        (
            msg.pose.orientation.x,
            msg.pose.orientation.y,
            msg.pose.orientation.z,
            msg.pose.orientation.w,
        ) = action[3:7].astype(np.float64)
        msg.header.stamp = stamp
        msg.header.frame_id = self.arm_command_frame or "panda_link0"
        return msg

    def publish(self, action_dict: dict):
        """Publish each generated action and, in live mode, relay it to the controller."""
        stamp = self.get_clock().now().to_msg()
        messages = {}
        for key, action in action_dict.items():
            if not np.isfinite(action).all():
                self.discard_actions(f"invalid {key} action")
                return False
            if self._is_arm_key(key):
                # [PATCH] temporal aggregation averages quaternions element-wise, which
                # shrinks |q|; renormalize small deviations instead of discarding them.
                if action.shape == (7,):
                    norm = float(np.linalg.norm(action[3:]))
                    self.max_quat_dev = max(self.max_quat_dev, abs(norm - 1.0))
                    if self.renormalize_quat and 1e-9 < abs(norm - 1.0) <= self.quat_renorm_tol:
                        action = action.copy()
                        action[3:] = action[3:] / norm
                        action_dict[key] = action
                        self.n_quat_renorm += 1
                if action.shape != (7,) or not np.isclose(np.linalg.norm(action[3:]), 1.0, atol=0.001):
                    self.discard_actions(f"invalid {key} pose")
                    return False
                messages[key] = self.pose_message(action, stamp)
            else:
                messages[key] = numpy_to_float32_multiarray(action)

        self.policy_stamp = stamp
        for key, msg in messages.items():
            self.action_pubs[key].publish(msg)
            if key in self.control_pubs:
                self.control_pubs[key].publish(msg)
        return True

    def arm_obs_callback(self, msg: PoseStamped, key: str):
        """Callback to record the current pose for an arm observation key."""
        pose = msg.pose
        position = [pose.position.x, pose.position.y, pose.position.z]
        quaternion = [
            pose.orientation.x,
            pose.orientation.y,
            pose.orientation.z,
            pose.orientation.w,
        ]
        frame = msg.header.frame_id
        if self.arm_command_frame and frame != self.arm_command_frame:
            with self.lock:
                self.obs_values[key] = None
                self.obs_stamps[key] = None
            self.get_logger().warn(
                f"{key} frame {frame!r} differs from {self.arm_command_frame!r}",
                throttle_duration_sec=2.0,
            )
            return
        with self.lock:
            self.obs_values[key] = np.concatenate([position, quaternion])
            self.obs_stamps[key] = msg.header.stamp
            self.arm_observation_frames[key] = frame

    def hand_obs_callback(self, msg: Float32MultiArray, key: str):
        """Callback to record the current joint state for a hand observation key."""
        state = float32_multiarray_to_numpy(msg)
        if self._is_hand_key(key):
            value = np.zeros(self.hand_qpos_dim)
            value[:len(state)] = state
        else:
            # [PATCH v4] other low-dim observations (e.g. task_color one-hot) keep their own size
            value = np.asarray(state, dtype=float).reshape(-1)
        with self.lock:
            self.obs_values[key] = value
            self.obs_stamps[key] = self.get_clock().now().to_msg()

    def eraser_target_callback(self, msg: ROSString):
        """[PATCH v5] target colour for the eraser (red|blue|yellow, anything else = none)."""
        t = msg.data.strip().lower()
        t = t if t in self.eraser_colors else None
        if t != self.eraser_target:
            self.get_logger().info(f"[eraser] target: {t}")
        self.eraser_target = t

    def apply_eraser(self, cam, chw):
        """[PATCH v5] chw float [0,1] image -> same format with the distractor cubes erased."""
        img = np.clip(np.round(np.asarray(chw).transpose(1, 2, 0) * 255.0), 0, 255).astype(np.uint8)
        out, info = self.eraser(np.ascontiguousarray(img), self.eraser_target, cam)
        self.eraser_info[cam] = info
        shown = out if self.eraser_apply else img
        if cam in self.eraser_pubs and time.monotonic() - self.eraser_last_pub > 0.15:
            msg = self.bridge.cv2_to_imgmsg(np.ascontiguousarray(shown), "rgb8")
            msg.header.stamp = self.get_clock().now().to_msg()
            self.eraser_pubs[cam].publish(msg)
            if cam == self.eraser_cams[-1]:
                self.eraser_last_pub = time.monotonic()
        if not self.eraser_apply:
            return chw
        return out.transpose(2, 0, 1).astype(np.float64) / 255.0

    def get_current_observations(self):
        """Gather current observations from cameras, arm(s), and hand(s)."""
        images_and_stamps = {cam.name: cam.get_im() for cam in self.camera_listeners}
        with self.lock:
            state_obs = dict(self.obs_values)
            stamp_dict = dict(self.obs_stamps)
        images = {key: value[0] for key, value in images_and_stamps.items()}
        stamp_dict.update({key: value[1] for key, value in images_and_stamps.items()})
        if self.eraser is not None:  # [PATCH v5]
            self.eraser_info = {}
            if self.eraser_require_target:
                stamp_dict["task_target"] = self.get_clock().now().to_msg() if self.eraser_target else None
        observations = {**images, **state_obs}
        missing = [key for key, value in observations.items() if value is None]
        if missing or self.observation_problems(stamp_dict):
            return None, stamp_dict

        # Convert ROS images to numpy arrays only after all inputs are available.
        if missing_keys:=(set(self.rgb_process_dict.keys()) - set(images.keys())):
            self.get_logger().warning(f"image keys {missing_keys} are defined in rgb_process_dict but not used. \nCheck if the match {images.keys()}" )
        for k,v in images.items():
            crop = (None,None,None,None)
            rot90_k = 0
            K, D = None, None
            if k in self.rgb_process_dict:
                for operations in self.rgb_process_dict[k]:
                    if operations["type"] == "crop":
                        # Crop the image
                        crop = (operations["top"], operations["bottom"],
                                operations["left"], operations["right"])
                    if operations["type"] == "rotate90":
                        # Rotate the image
                        rot90_k = operations["k"]
                    if operations["type"] == "undistort":
                        # Resize the image
                        K, D = operations["K"], operations["D"]
            images[k] = self.rosimg_to_numpy_resized(v, crop, K, D, rot90_k)
            if self.eraser is not None and self.eraser_target and k in self.eraser_cams:  # [PATCH v5]
                images[k] = self.apply_eraser(k, images[k])

        return {**images, **state_obs}, stamp_dict

    def observation_ages(self, stamp_dict):
        """[PATCH] Age in seconds of every observation (None if missing)."""
        now = self.get_clock().now()
        return {
            key: None if stamp is None else (now - rclpy.time.Time.from_msg(stamp)).nanoseconds / 1e9
            for key, stamp in stamp_dict.items()
        }

    def observation_problems(self, stamp_dict):
        now = self.get_clock().now()
        problems = []
        for key, stamp in stamp_dict.items():
            if stamp is None:
                problems.append(f"{key} missing")
                continue
            age = (now - rclpy.time.Time.from_msg(stamp)).nanoseconds / 1e9
            # [PATCH v3] tolerate stamps slightly in the future (was: 0.0 <= age)
            if not -self.max_future_obs_age <= age <= self.max_observation_age:
                problems.append(f"{key} age {age:.3f} s")
        return problems

    def discard_actions(self, reason):
        self.policy.reset_policy()
        self.policy_stamp = None
        self.n_discards += 1                # [PATCH] counted and written in the next logged step
        self.last_discard_reason = reason
        self.get_logger().warn(f"Policy output paused: {reason}", throttle_duration_sec=2.0)

    def apply_hand_aggr_k(self, hand_k):
        """[PATCH v8] Temporal aggregation with a separate k for the hand keys (arm keeps the run's k).
        Same weighting formula as srl_il PolicyAggregatorTemporalAggr.get: weights exp(-k * age),
        age counted in pushed plans (newest = 1), masked to the valid ones, normalised."""
        if hand_k is None:
            return
        from srl_il.algo.base_algo import PolicyAggregatorTemporalAggr
        agg = getattr(self.policy, "_policy_aggregator", None)
        if not isinstance(agg, PolicyAggregatorTemporalAggr):
            self.get_logger().warn(
                f"[PATCH v8] hand_aggr_k={hand_k} ignored: the run does not use temporal_aggr "
                f"({type(agg).__name__})")
            return
        arm_k = float(agg._k)

        def weighted(actions, mask, k):
            bs, n_preds = mask.shape[:2]
            if k > 0:    # newest plan weighted most
                w = torch.exp(-k * torch.arange(n_preds, 0, -1, device=actions.device, dtype=actions.dtype))
            elif k < 0:  # oldest plan weighted most
                w = torch.exp(k * torch.arange(n_preds, device=actions.device, dtype=actions.dtype))
            else:        # uniform (the srl_il version has no k == 0 case)
                w = torch.ones(n_preds, device=actions.device, dtype=actions.dtype)
            w = w.unsqueeze(0).repeat(bs, 1) * mask
            w = (w / w.sum(dim=1, keepdim=True)).unsqueeze(2)
            return (actions * w).sum(dim=1)

        def get():
            out = {}
            for key, buf in agg._buffer.items():
                actions, mask = buf.get_top()
                out[key] = weighted(actions, mask, hand_k if self._is_hand_key(key) else arm_k)
            return out

        agg.get = get   # step() calls self.get(), so the override is used every step
        self.get_logger().info(
            f"[PATCH v8] hand_aggr_k={hand_k}: hand weighted toward the newest plan, arm k={arm_k}, "
            f"update_every={self.policy._policy_update_every}")

    def check_arm_stall(self, action_dict, obs_dict):
        """[PATCH] Warn when the commanded pose is far from the measured one and the arm does not move."""
        if not self.arm_stall_warning or self.preview:
            return
        if "actions_arm" not in action_dict or obs_dict.get("qpos_arm") is None:
            return
        now = time.monotonic()
        meas = np.asarray(obs_dict["qpos_arm"][:3], dtype=np.float64)
        dist = float(np.linalg.norm(action_dict["actions_arm"][:3] - meas))
        if dist <= 0.03:
            self.stall_start = None
            return
        if self.stall_start is None or np.linalg.norm(meas - self.stall_start[1]) > 0.002:
            self.stall_start = (now, meas)
            return
        if now - self.stall_start[0] > 2.0:
            self.get_logger().error(
                f"Arm is not following the policy: command {100 * dist:.1f} cm away and no motion for "
                f"{now - self.stall_start[0]:.1f} s. Check the Franka controller (reflex? not active?).",
                throttle_duration_sec=5.0,
            )

    def run_policy_cb(self):
        """Compute an action only when every observation is fresh."""
        if self.arm_init_deadline is not None:
            self.run_arm_init()
            return
        if not self.running_policy:
            return
        if self.home_motion is not None and self.home_motion.active:  # [PATCH v3]
            self.run_auto_home()
            return
        if self.nudge_motion is not None and self.nudge_motion.active:  # [PATCH v6]
            self.run_nudge()
            return

        self.update_policy_switch()  # [PATCH v9]
        t_start = time.monotonic()  # [PATCH] timing
        obs_dict, stamp_dict = self.get_current_observations()
        t_obs = time.monotonic()
        obs_ages = self.observation_ages(stamp_dict) if self.log_timing else {}
        problems = self.observation_problems(stamp_dict)
        if obs_dict is None or problems:
            self.discard_actions(", ".join(problems) or "missing observation")
            return

        # [PATCH] hand calibration offset: today's joint values -> coordinates of the demos
        if self.hand_joint_offsets:
            for key in self.observations_cfg:
                if self._is_hand_key(key) and key in obs_dict:  # [PATCH v4] only hand keys
                    obs_dict[key] = np.array(obs_dict[key], dtype=float)
                    for j, off in self.hand_joint_offsets.items():
                        obs_dict[key][j] -= off

        dbg_info = {} if self.logfile_root != "" else None
        # Convert to torch tensors, run policy
        with torch.inference_mode():
            obs_torch = {k: torch.tensor(v).float().unsqueeze(0) for k, v in obs_dict.items()} # add batch dimension
            actions = self.policy.predict_action(obs_torch, dbg_info)
            action_dict = {key: actions[key][0].cpu().numpy() for key in self.actions_cfg}
        t_fwd = time.monotonic()

        problems = self.observation_problems(stamp_dict) if self.recheck_age_after_forward else []
        if problems:
            self.discard_actions(", ".join(problems))
            return

        # [PATCH] hand calibration offset: demo coordinates -> today's joint values
        if self.hand_joint_offsets:
            for key in action_dict:
                if self._is_hand_key(key):  # [PATCH v4]
                    action_dict[key] = np.array(action_dict[key], dtype=np.float32)
                    for j, off in self.hand_joint_offsets.items():
                        action_dict[key][j] += off

        # [PATCH] hand latch: filter short reopen blips of the policy
        raw_actions = {k: v.copy() for k, v in action_dict.items()}

        # the policy ran its network in this step if it wrote its raw chunk into dbg_info (logged only)
        new_chunk = dbg_info is not None and any(str(k).startswith("step_raw_actions") for k in dbg_info)
        latched = False
        if self.hand_latch is not None:
            for key in action_dict:
                if self._is_hand_key(key):  # [PATCH v4]
                    action_dict[key] = self.hand_latch(action_dict[key])
            latched = self.hand_latch.latched

        # [PATCH v3] arm safety filter (reflex prevention): limits relative to the measured pose
        if self.arm_safety is not None and "actions_arm" in action_dict and obs_dict.get("qpos_arm") is not None:
            filtered, applied = self.arm_safety(action_dict["actions_arm"], obs_dict["qpos_arm"])
            if applied:
                action_dict["actions_arm"] = filtered
                for name in applied:
                    self.safety_counts[name] = self.safety_counts.get(name, 0) + 1
                self.get_logger().warn(f"[arm_safety] command limited: {', '.join(applied)}",
                                       throttle_duration_sec=2.0)

        # Warn about the gap between action publications.
        publish_gap = None
        if self.policy_stamp is not None:
            time_diff = rclpy.time.Time.from_msg(self.get_clock().now().to_msg()) - rclpy.time.Time.from_msg(self.policy_stamp)
            publish_gap = time_diff.nanoseconds / 1e9
            if time_diff.nanoseconds / 1e9 > self.max_observation_age:
                self.get_logger().warn(f"Policy execution is too slow ({time_diff.nanoseconds / 1e9:.3f} s).")
        if not self.publish(action_dict):
            return
        t_end = time.monotonic()

        self.check_arm_stall(action_dict, obs_dict)  # [PATCH]

        # [PATCH v6] classify grasp attempts
        retry_event, nudge_finger, nudge_scores = None, None, {}
        if (self.grasp_retry is not None and "actions_hand" in action_dict
                and obs_dict.get("qpos_arm") is not None and obs_dict.get("qpos_hand") is not None):
            hand_cmd = np.asarray(action_dict["actions_hand"], dtype=np.float64)
            if np.rad2deg(hand_cmd[MCP4].mean()) < self.grasp_retry.open_deg:
                self.open_hand_cmd = np.array(action_dict["actions_hand"], dtype=np.float32).copy()
            retry_event = self.grasp_retry.update(
                hand_cmd, self.hand_meas_in_cmd_coords(obs_dict["qpos_hand"]), float(obs_dict["qpos_arm"][2]))
            if retry_event is not None:
                self.get_logger().info(f"[grasp_retry] {retry_event} (misses in a row: {self.grasp_retry.fails})")
            if self.grasp_retry.fails >= self.retry_max_failures:
                nudge_finger, nudge_scores = self.grasp_retry.blocked_finger()

        # [PATCH v3] auto-home: remember the open hand of the ready pose, watch for release / timeout
        home_reason = None
        if self.auto_home is not None and "actions_hand" in action_dict and obs_dict.get("qpos_arm") is not None:
            if self.home_hand_cmd is None:
                self.home_hand_cmd = np.array(action_dict["actions_hand"], dtype=np.float32).copy()
            home_reason = self.auto_home.update(action_dict["actions_hand"], float(obs_dict["qpos_arm"][2]),
                                                time.monotonic())

        # [PATCH] periodic latency summary in the terminal
        if self.log_timing:
            self.timing_hist.append((1000 * (t_obs - t_start), 1000 * (t_fwd - t_obs), 1000 * (t_end - t_start)))
            th = np.array(self.timing_hist)
            self.get_logger().info(
                f"[timing] last {len(th)} steps: obs {th[:, 0].mean():.0f} ms, forward {th[:, 1].mean():.0f} ms "
                f"(max {th[:, 1].max():.0f}), total {th[:, 2].mean():.0f} ms (max {th[:, 2].max():.0f}); "
                f"max |q|-1 {self.max_quat_dev:.5f}",
                throttle_duration_sec=5.0,
            )

        # Log the actions if logging is enabled
        if self.log_file is not None:
            # Log actions in actions/{key} format
            action_group = self.log_file.create_group(f"step_{self.step_idx}/actions")
            for k, v in action_dict.items():
                action_group.create_dataset(f"{k}", data=v)

            # [PATCH] policy output before the hand latch / quaternion renormalization
            raw_group = self.log_file.create_group(f"step_{self.step_idx}/actions_raw")
            for k, v in raw_actions.items():
                raw_group.create_dataset(f"{k}", data=v)

            # Log observations in obs_{k} format
            obs_group = self.log_file.create_group(f"step_{self.step_idx}/observations")
            for k, v in obs_dict.items():
                obs_group.create_dataset(f"{k}", data=v)

            # Log debug information in dbg/{k} format (if available)
            if dbg_info is not None:
                dbg_group = self.log_file.create_group(f"step_{self.step_idx}/dbg")
                for k, v in dbg_info.items():
                    if isinstance(v, torch.Tensor) or isinstance(v, np.ndarray):
                        if isinstance(v, torch.Tensor):
                            v = v.detach().cpu()
                        dbg_group.create_dataset(f"{k}", data=v)

            # [PATCH] timing and health of this step
            if self.log_timing:
                tg = self.log_file.create_group(f"step_{self.step_idx}/timing")
                tg.create_dataset("t_wall", data=time.time())
                tg.create_dataset("obs_ms", data=1000 * (t_obs - t_start))
                tg.create_dataset("forward_ms", data=1000 * (t_fwd - t_obs))
                tg.create_dataset("total_ms", data=1000 * (t_end - t_start))
                tg.create_dataset("publish_gap_s", data=np.nan if publish_gap is None else publish_gap)
                tg.create_dataset("n_discards_before", data=self.n_discards)
                tg.create_dataset("last_discard_reason", data=self.last_discard_reason)
                tg.create_dataset("n_quat_renorm", data=self.n_quat_renorm)
                tg.create_dataset("max_quat_dev", data=self.max_quat_dev)
                tg.create_dataset("hand_latched", data=int(latched))
                for k, age in obs_ages.items():
                    tg.create_dataset(f"age_{k}_s", data=np.nan if age is None else age)
                # [PATCH v3]
                for name in ("box", "push_down", "lead", "rot"):
                    tg.create_dataset(f"safety_{name}", data=int(self.safety_counts.get(name, 0)))
                tg.create_dataset("n_auto_home", data=int(self.n_auto_home))
                tg.create_dataset("auto_home_reason", data=home_reason or "")
                tg.create_dataset("new_chunk", data=int(new_chunk))
                if self.grasp_retry is not None:
                    tg.create_dataset("retry_event", data=retry_event or "")
                    tg.create_dataset("retry_fails", data=int(self.grasp_retry.fails))
                    tg.create_dataset("n_nudges", data=int(self.n_nudges))
                    tg.create_dataset("nudge_info", data=self.last_nudge_info)
                    self.last_nudge_info = ""  # written once, in the first step after the nudge
                if self.eraser is not None:  # [PATCH v5]
                    tg.create_dataset("eraser_target", data=self.eraser_target or "")
                    for cam, info in self.eraser_info.items():
                        tg.create_dataset(f"eraser_n_{cam}", data=int(info["n_erased"]))
            if self.eraser is not None and self.eraser_log_masks and self.eraser_info:  # [PATCH v5]
                eg = self.log_file.create_group(f"step_{self.step_idx}/eraser")
                for cam, info in self.eraser_info.items():
                    eg.create_dataset(f"mask_{cam}", data=info["mask"], compression="gzip")
            self.n_discards = 0
            self.last_discard_reason = ""
            self.n_quat_renorm = 0
            self.max_quat_dev = 0.0
            self.log_file.flush()
            self.step_idx += 1
        self.safety_counts = {}  # [PATCH v3] counted per step

        if home_reason is not None:  # [PATCH v3] after logging this step
            self.start_auto_home(home_reason)
        elif self.grasp_retry is not None and self.grasp_retry.fails >= self.retry_max_failures:  # [PATCH v6]
            self.start_nudge(nudge_finger, nudge_scores)

def main(args=None):
    rclpy.init(args=args)
    node = PolicyPlayerAgent()
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        executor.shutdown()
        node.stop_logging()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
