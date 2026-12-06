# [PATCH v9] Policy switch by cube colour: instructions for the inference laptop

## What this is
A fallback for RWR26 task 2 (subtask 2): the inference node runs the all-colours **base policy** on `start`,
detects the colour of the single cube on the table from the front camera, and, once it is sure, switches to
that colour's **single-colour policy** (which only knows one bin, so it cannot drop in the wrong bin).
If it is not sure within 4 s, the base policy simply keeps running.

- Off by default: without a `policy_switch` block (or with `enabled: false`) the node behaves exactly as before.
- Purely additive: 242 added lines, no existing line changed (`policy_switch_v9.patch`).
- Made against `experiments/model_inference_node.py` of github.com/oscarlov/rwr_system_imitate2 at commit
  `7761e98` ("maybe useful", 6 Dec 16:50).

## Second mode for the BONUS subtask: `select: command`
In the bonus the target colour is given, so no detection is needed. With `select: command` the node
listens on `command_topic` (default `/task_command/color`, std_msgs/String `red|blue|yellow`), and on `start`
runs that colour's policy directly. `start` is refused until a colour with a configured policy was received;
a new colour applies at the next `start`. Use the per-colour BONUS policies here:

```yaml
  policy_switch:
    enabled: true
    select: command
    command_topic: /task_command/color
    policies:
      red: /ABS/PATH/bonus_red_ft_v1/checkpoints/checkpoint_15.pth
      blue: /ABS/PATH/bonus_blue_ft_v1/checkpoints/checkpoint_15.pth
      yellow: /ABS/PATH/bonus_yellow_ft_v1/checkpoints/checkpoint_15.pth
```
Robot check: publish a colour, e.g. `ros2 topic pub --once /task_command/color std_msgs/msg/String "{data: 'red'}"`,
expect `[PATCH v9] target colour set to RED`, then `start` -> `running the red policy (commanded colour)`.
Before the colour: `start` -> `not starting: no target colour yet`.

## Files
| file | what |
|---|---|
| `model_inference_node.py` | the patched node (commit 7761e98 + patch v9) |
| `policy_switch_v9.patch` | the same change as a unified diff against 7761e98 |
| `cube_color_detector.py` | the detector alone (identical to the code inside the node), for inspection |
| `test_policy_switch_offline.py` | offline tests used on the training server (needs the recorded demos; reference only) |

## How to install (agent on the inference laptop)
1. In `~/rwr_humble_ws/src/rwr_system_imitate2`, check `git status` / `git log -1`.
   - If `experiments/model_inference_node.py` is unchanged from commit `7761e98`: copy the patched
     `model_inference_node.py` over it.
   - If the laptop copy has other changes: apply `policy_switch_v9.patch` instead
     (`patch -p0 --dry-run experiments/model_inference_node.py < policy_switch_v9.patch`, then without
     `--dry-run`) or merge the `[PATCH v9]` parts by hand. Every added part is marked `[PATCH v9]`.
2. Nothing to rebuild for a Python edit (`--symlink-install`, editable install). Run
   `python -m py_compile experiments/model_inference_node.py` as a syntax check.
3. Make a NEW inference config (copy of the one used for subtask 2, e.g. `inference_config_cube_sorting.yaml`),
   and add under `runtime_patches`:

```yaml
  policy_switch:
    enabled: true
    policies:
      red: /ABS/PATH/red_ft_cmdarm_v1/checkpoints/checkpoint_40.pth
      blue: /ABS/PATH/blue_ft_cmdarm_v1/checkpoints/checkpoint_40.pth
      yellow: /ABS/PATH/act_crop_rec_cont_3_cmdarm/checkpoints/checkpoint_120.pth   # or the yellow fine-tune
    camera: side_view_images   # must be the FRONT camera name from camera_names
    consecutive: 4
    window_s: 4.0
    preload: true
```

   `policy_ckpt_path` (launch argument) stays the all-colours policy: it is the base policy.
   Every checkpoint needs its run's `config.yaml` one folder above `checkpoints/`, as usual.
   All of these policies are `cmdarm` policies with the same observations as the base policy,
   so the rest of the config (crop, topics, patches) stays the same.

## How to check it on the robot (10-15 min)
1. Start the node with the new config. The log must show
   `[PATCH v9] policy switch ON: base ..., colour policies {...}` and one `loading <colour> policy` line per colour.
   If the laptop GPU runs out of memory with 4 policies loaded, set `preload: false`
   (each colour policy is then loaded at its first use; the arm holds still for a few seconds while it loads).
2. One attempt per colour. After `start` look for
   `[PATCH v9] cube colour BLUE after N frames (x.x s): switched to the blue policy`.
   It should come within ~0.3 s when the cube is visible in the front view, up to ~2 s otherwise.
3. Put a cube under the hand at the start position (hidden in the front view): expect either a later decision
   once the arm moves, or `no cube colour decided within 4.0 s ... base policy keeps running`.
4. `stop`, then `start` again: the log of the next attempt must show a new decision (it starts from the base policy).

## Behaviour details
- Detection runs on every NEW front-camera frame during the first `window_s` seconds after `start`,
  on the full uncropped image (as validated). Cost: a few ms per frame.
- Decision: the same colour in `consecutive` consecutive frames. A frame without a clear cube resets the count.
- After the decision, the colour policy is reset (fresh action buffer) and runs until `stop`.
  `start` and `reset` return to the base policy and a new detection.
- The detector: HSV thresholds per colour, only inside the wooden table area (convex hull of the wood
  pixels), cube = compact blob of plausible size; two competing colours of similar size -> no decision.
  The arena walls have the cube colours, so a cube hidden by the hand cannot be seen; then no decision.
- Offline result on 312 recorded single-cube demos (red/blue/yellow, normal + recovery + 6 Dec demos),
  replayed at 10 Hz: 292 correct, 0 wrong, 20 undecided; decision after 0.3 s median, 2.0 s p90.
  Not validated: lighting or camera position different from the recordings, and several cubes on the table.
