"""Offline tests of [PATCH v9] in model_inference_node.py (no ROS, no robot).

1) The detector + CubeColourSwitch code block, cut out of the node file, replayed on recorded
   single-cube demos at 10 Hz: decided colour vs the true colour.
2) The node's new methods (load_colour_policy, reset_policy_switch, update_policy_switch), run on a
   stand-in node object with fake policies / camera, to catch wiring mistakes.

usage: python test_policy_switch_offline.py [demo folder with <colour> in its path ...]
"""
import glob
import os
import sys
import types
import time

import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NODE = os.path.join(HERE, "model_inference_node.py")
src = open(NODE).read()
block = src.split("# >>> [PATCH v9]", 1)[1].split("\n", 1)[1].split("# <<< [PATCH v9]", 1)[0]
ns = {}
exec("import cv2\nimport numpy as np\n" + block, ns)
CubeColourSwitch = ns["CubeColourSwitch"]

# ---------------- 1) replay on recorded demos ----------------
folders = sys.argv[1:] or (
    [f"/home/oscarlov/new_data/{c}" for c in ("red", "blue", "yellow")]
    + [f"/home/oscarlov/new_data/{c}_recovery" for c in ("red", "blue", "yellow")]
    + [f"/home/oscarlov/rwr_data/{c}_new_processed_10hz_lzf" for c in ("red", "blue", "yellow")]
    + ["/home/oscarlov/rwr_data/red_recovery_processed_10hz_lzf"])
counts = {"correct": 0, "wrong": 0, "undecided": 0}
times, wrong = [], []
for folder in folders:
    true = next(c for c in ("red", "blue", "yellow") if c in os.path.basename(folder))
    for f in sorted(glob.glob(os.path.join(folder, "*.h5"))):
        sw = CubeColourSwitch(consecutive=4, window_s=4.0)
        with h5py.File(f, "r") as h:
            imgs = h["observations/images/oakd_front_view/color"]
            decided = None
            for t in range(len(imgs)):
                decided = sw.update(imgs[t], now=0.1 * t, frame_key=t)
                if decided or sw.done:
                    break
        if decided is None:
            counts["undecided"] += 1
        elif decided == true:
            counts["correct"] += 1
            times.append(0.1 * (sw.n_frames - 1))
        else:
            counts["wrong"] += 1
            wrong.append((f, true, decided))
print("1) replay:", counts, "| decision time median %.1f s, p90 %.1f s" % (np.median(times), np.percentile(times, 90)))
for w in wrong:
    print("   WRONG:", w)

# ---------------- 2) node methods on a stand-in object ----------------
for name in ["rclpy", "rclpy.node", "rclpy.callback_groups", "rclpy.executors", "rclpy.qos", "rclpy.time",
             "std_msgs", "std_msgs.msg", "geometry_msgs", "geometry_msgs.msg", "sensor_msgs", "sensor_msgs.msg",
             "cv_bridge", "faive_system", "faive_system.src", "faive_system.src.common",
             "faive_system.src.common.ros_utils", "srl_il", "srl_il.export", "srl_il.export.policy"]:
    sys.modules.setdefault(name, types.ModuleType(name))
m = sys.modules
m["rclpy.node"].Node = object
m["rclpy.callback_groups"].MutuallyExclusiveCallbackGroup = object
m["rclpy.executors"].ExternalShutdownException = Exception
m["rclpy.executors"].MultiThreadedExecutor = object
for k in ["QoSProfile", "DurabilityPolicy", "ReliabilityPolicy", "HistoryPolicy"]:
    setattr(m["rclpy.qos"], k, object)
m["std_msgs.msg"].Float32MultiArray = object
m["std_msgs.msg"].String = object
m["geometry_msgs.msg"].PoseStamped = object
m["sensor_msgs.msg"].Image = object
m["cv_bridge"].CvBridge = object
m["faive_system.src.common.ros_utils"].numpy_to_float32_multiarray = None
m["faive_system.src.common.ros_utils"].float32_multiarray_to_numpy = None
loaded = []


class FakePolicy:
    def __init__(self, path):
        self.path, self.resets = path, 0

    def reset_policy(self):
        self.resets += 1


def fake_get_policy(path):
    loaded.append(path)
    return FakePolicy(path)


m["srl_il.export.policy"].get_policy_from_ckpt = fake_get_policy
sys.path.insert(0, HERE)
import model_inference_node as node_mod  # noqa: E402

node_mod.get_policy_from_ckpt = fake_get_policy
A = node_mod.PolicyPlayerAgent
with h5py.File("/home/oscarlov/new_data/blue/0020.h5", "r") as h:
    frames = [h["observations/images/oakd_front_view/color"][t] for t in range(30)]


class Stamp:
    def __init__(self, i):
        self.sec, self.nanosec = i // 10, (i % 10) * 100_000_000


class Logger:
    def __init__(self):
        self.lines = []

    def info(self, s):
        self.lines.append("INFO " + s)

    def warn(self, s):
        self.lines.append("WARN " + s)

    def error(self, s):
        self.lines.append("ERROR " + s)


class Stub:
    pass


n = Stub()
n.get_logger = (lambda lg: (lambda: lg))(Logger())
n.hand_aggr_k = None
n.apply_hand_aggr_k = lambda k: None
n.policy = FakePolicy("base.pth")
n.base_policy = n.policy
n.colour_policies = {}
n.switch_paths = {"red": "red.pth", "blue": "blue.pth", "yellow": "yellow.pth"}
n.colour_switch = node_mod.CubeColourSwitch(4, 4.0)
n.switch_select = "detector"
n.running_policy = False
n.switch_command_topic = "/task_command/color"
cam = {"i": 0}
n.switch_listener = types.SimpleNamespace(get_im=lambda: (cam["i"], Stamp(cam["i"])))
n.bridge = types.SimpleNamespace(imgmsg_to_cv2=lambda msg, enc: frames[msg])
for meth in ["load_colour_policy", "reset_policy_switch", "update_policy_switch",
             "switch_command_callback", "policy_switch_ready"]:
    setattr(n, meth, getattr(A, meth).__get__(n))

n.reset_policy_switch()
for i in range(30):
    cam["i"] = i
    n.update_policy_switch()
    n.update_policy_switch()  # same frame twice: must not count twice
    if n.policy is not n.base_policy:
        break
ok1 = n.policy.path == "blue.pth" and n.colour_switch.colour == "blue"
n.reset_policy_switch()
ok2 = n.policy is n.base_policy and n.colour_switch.colour is None and not n.colour_switch.done
print("2) node methods: switched to", n.colour_switch.colour or "(reset)", "| blue policy after a blue cube:", ok1,
      "| reset back to base:", ok2, "| policies loaded:", loaded)
print("   log:", n.get_logger().lines)

# select: command (bonus): colour from the command topic, no detection
n.get_logger().lines.clear()
n.switch_select = "command"
n.commanded_colour = None
ok3 = n.policy_switch_ready() is False                  # 'start' refused without a colour
n.reset_policy_switch()                                 # 'reset' without a colour must not fail
ok4 = n.policy is n.base_policy
n.switch_command_callback(types.SimpleNamespace(data="purple"))   # unknown colour ignored
n.switch_command_callback(types.SimpleNamespace(data=" Yellow "))
ok5 = n.policy_switch_ready() is True
n.reset_policy_switch()                                 # what 'start' does
ok6 = n.policy.path == "yellow.pth" and n.colour_switch.done
before = n.policy
cam["i"] = 3
n.update_policy_switch()                                # no detection in command mode
ok7 = n.policy is before
print("3) command mode: start refused without colour:", ok3, "| reset without colour ok:", ok4,
      "| colour accepted:", ok5, "| yellow policy on start:", ok6, "| detector idle:", ok7)
print("   log:", n.get_logger().lines)
sys.exit(0 if all([ok1, ok2, ok3, ok4, ok5, ok6, ok7]) and counts["wrong"] == 0 else 1)
