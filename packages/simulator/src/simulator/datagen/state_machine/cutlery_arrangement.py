"""State machine for the Franka cutlery-arrangement task."""

from __future__ import annotations

import math
import os

import torch
from isaaclab.utils.math import (
    axis_angle_from_quat,
    matrix_from_quat,
    quat_apply,
    quat_from_euler_xyz,
    quat_inv,
    quat_mul,
)

from leisaac.datagen.state_machine.base import StateMachineBase

# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------
_FORK_NAME = "fork"
_KNIFE_NAME = "knife"
_PLATE_NAME = "plate"
_EE_BODY_NAME = "panda_hand"
_FRANKA_ARM_JOINT_NAMES = (
    "panda_joint1",
    "panda_joint2",
    "panda_joint3",
    "panda_joint4",
    "panda_joint5",
    "panda_joint6",
    "panda_joint7",
)

_GRIPPER_OPEN = 1.0
_GRIPPER_CLOSE = -1.0

_MAX_CARTESIAN_DELTA = 0.018
_MAX_ROT_DELTA = 0.08
_IK_DLS_LAMBDA = 0.01

_HOVER_Z_OFFSET = 0.15
_GRASP_Z_OFFSET = 0.08
_LIFT_Z_OFFSET = 0.2
_RELEASE_Z_OFFSET = 0.09
_GRIPPER_DOWN_ROLL_W = math.pi
_GRIPPER_DOWN_PITCH_W = 0.0
_GRIPPER_DOWN_YAW_OFFSET_RANGE = (-0.15, 0.15)
# Grasp yaw bias (rad) on top of the object's world yaw, before the random
# jitter. Cutlery items are elongated, so π/2 closes the fingers across the
# short axis. Per-USD orientation correction lives in env_cfg's
# ``per_object_yaw_offset``.
_GRASP_YAW_OFFSET: float = math.pi / 2.0
# Horizontal retreat (m) toward the robot base applied to approach + grasp
# targets. Per-object so each cutlery item can be tuned independently
# (e.g. knife may grab better with no retreat than fork).
# Course-project experiments: SM_FORK_RETREAT / SM_KNIFE_RETREAT override the
# values below without editing this file, so several variants can run at once.
_GRASP_RETREAT_PER_OBJECT: dict[str, float] = {
    "fork": float(os.environ.get("SM_FORK_RETREAT", 0.025)),
    "knife": float(os.environ.get("SM_KNIFE_RETREAT", 0.0)),
}

_PLACE_OFFSET = 0.10

_SUCCESS_MAX_DIST_XY = 0.15

_FRANKA_REST_JOINT_POS = {
    "panda_joint1": 0.0,
    "panda_joint2": -math.pi / 4.0,
    "panda_joint3": 0.0,
    "panda_joint4": -3.0 * math.pi / 4.0,
    "panda_joint5": 0.0,
    "panda_joint6": math.pi / 2.0,
    "panda_joint7": math.pi / 4.0,
    "panda_finger_joint1": 0.04,
    "panda_finger_joint2": 0.04,
}

# Pick order. Default (as shipped): knife first, then fork. Set SM_PICK_ORDER=fork_first
# to pick the fork first: in the evaluation layout the knife starts behind the fork and
# its path to the +x side of the plate crosses the fork's start area.
# Place sides: fork -> -x of the plate (left), knife -> +x of the plate (right).
if os.environ.get("SM_PICK_ORDER", "fork_first") == "fork_first":
    _PICK_ORDER = (_FORK_NAME, _KNIFE_NAME)
    _PLACE_X_SIGNS = (-1.0, +1.0)
else:
    _PICK_ORDER = (_KNIFE_NAME, _FORK_NAME)
    _PLACE_X_SIGNS = (+1.0, -1.0)
print(f"[SM config] pick order={_PICK_ORDER} grasp retreat={_GRASP_RETREAT_PER_OBJECT}", flush=True)

_PHASE_DURATIONS_PER_OBJECT = (180, 130, 20, 160, 170, 15, 50)
_PHASES_PER_OBJECT = len(_PHASE_DURATIONS_PER_OBJECT)

# ---------------------------------------------------------------------------
# Round-3 recovery demonstrations (course project). All off by default.
#
# SM_HOVER_JITTER=<m>     Hover above the object at a random horizontal offset of up to this
#                         radius, then correct back while descending (shows "misaligned -> fix").
# SM_MISS_PROB=<0..1>     Probability that the FIRST grasp of an object is deliberately aimed
#                         SM_MISS_OFFSET metres to the side along the finger-closing axis, so the
#                         fingers close next to the object. At most one deliberate miss per
#                         episode, so a retry always fits in the 40 s episode.
# SM_MISS_OFFSET=<m>      Lateral offset of a deliberate miss (default 0.08 m: the nearer finger
#                         lands well clear of the object; 0.06 m still caught the fork's edge).
# SM_MISS_OBJECTS=a,b     Objects that may get a deliberate miss (default "fork,knife").
# SM_LIFT_CHECK=1         After the lift phase, check that the object rose; if not, open the
#                         gripper and redo hover -> approach -> grasp -> lift once (retry).
#                         Turned on automatically when SM_MISS_PROB > 0.
#
# Retries rewind the shared timeline, so they are meant for --num_envs 1 (the default).
# ---------------------------------------------------------------------------
_HOVER_JITTER = float(os.environ.get("SM_HOVER_JITTER", 0.0))
_MISS_PROB = float(os.environ.get("SM_MISS_PROB", 0.0))
_MISS_OFFSET = float(os.environ.get("SM_MISS_OFFSET", 0.08))
_MISS_OBJECTS = tuple(o.strip() for o in os.environ.get("SM_MISS_OBJECTS", "fork,knife").split(",") if o.strip())
_LIFT_CHECK = os.environ.get("SM_LIFT_CHECK", "1" if _MISS_PROB > 0 else "0") == "1"
_LIFT_MIN_RISE = 0.03           # m the object must rise during the lift phase to count as grasped
_MAX_RETRIES_PER_OBJECT = 1
_LIFT_PHASE, _MOVE_ABOVE_PLACE_PHASE = 3, 4
_GRASP_PHASE = 2
_RECOVERY_ON = _HOVER_JITTER > 0 or _MISS_PROB > 0 or _LIFT_CHECK
# With recovery demos on, the approach first lines up horizontally at hover height and only
# then descends, so a misaligned hover is corrected *before* the fingers go down (a diagonal
# descent from an offset hover clipped the fork and caused unplanned failed grasps).
_ALIGN_STEPS = 50
print(f"[SM config] hover jitter={_HOVER_JITTER} miss prob={_MISS_PROB} miss offset={_MISS_OFFSET} "
      f"miss objects={_MISS_OBJECTS} lift check={_LIFT_CHECK}", flush=True)


def _constant_gripper(num_envs: int, device: torch.device, value: float) -> torch.Tensor:
    return torch.full((num_envs, 1), value, device=device)


def _clamp_delta(delta: torch.Tensor, max_norm: float = _MAX_CARTESIAN_DELTA) -> torch.Tensor:
    norm = torch.linalg.norm(delta, dim=-1, keepdim=True).clamp_min(1e-6)
    scale = torch.clamp(max_norm / norm, max=1.0)
    return delta * scale


def _shortest_quat(quat: torch.Tensor) -> torch.Tensor:
    return torch.where(quat[:, 0:1] < 0.0, -quat, quat)


def _retreat_xy_toward(
    target_pos_w: torch.Tensor,
    anchor_pos_w: torch.Tensor,
    distance: float,
) -> torch.Tensor:
    """Pull ``target_pos_w`` xy toward ``anchor_pos_w`` by ``distance`` metres."""
    out = target_pos_w.clone()
    delta_xy = out[:, :2] - anchor_pos_w[:, :2]
    norm = torch.linalg.norm(delta_xy, dim=-1, keepdim=True).clamp_min(1e-6)
    out[:, :2] -= distance * (delta_xy / norm)
    return out


def _yaw_from_quat_wxyz(quat_wxyz: torch.Tensor) -> torch.Tensor:
    """Yaw (rotation about world z) from a (w, x, y, z) quaternion."""
    w, x, y, z = quat_wxyz[:, 0], quat_wxyz[:, 1], quat_wxyz[:, 2], quat_wxyz[:, 3]
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return torch.atan2(siny_cosp, cosy_cosp)


def _find_body_index(robot, body_name: str) -> int:
    if hasattr(robot, "find_bodies"):
        body_ids, _ = robot.find_bodies(body_name)
        if len(body_ids) > 0:
            return int(body_ids[0])

    body_names = getattr(robot.data, "body_names", None)
    if body_names is not None and body_name in body_names:
        return body_names.index(body_name)

    return -1


# ---------------------------------------------------------------------------
# State machine
# ---------------------------------------------------------------------------


class CutleryArrangementStateMachine(StateMachineBase):
    """Scripted Franka policy for arranging cutlery around a plate.

    Picks up the fork and places it on the +y (left) side of the plate,
    then picks up the knife and places it on the -y (right) side.

    Each object goes through 7 phases:

    0. Move above object
    1. Approach down to object
    2. Close gripper to grasp
    3. Lift object upward
    4. Move above target position (beside plate)
    5. Lower and release
    6. Retreat upward

    The action vector is ``[panda_joint1, ..., panda_joint7, gripper]``.
    """

    MAX_STEPS: int = (len(_PICK_ORDER) * sum(_PHASE_DURATIONS_PER_OBJECT)
                      + _MAX_RETRIES_PER_OBJECT * len(_PICK_ORDER) * sum(_PHASE_DURATIONS_PER_OBJECT[:_MOVE_ABOVE_PLACE_PHASE])
                      + 100)

    def __init__(self) -> None:
        self._step_count: int = 0
        self._episode_done: bool = False
        self._ee_body_idx: int = -1
        self._jacobi_body_idx: int = -1
        self._arm_joint_ids: list[int] = []
        self._jacobi_joint_ids: list[int] = []
        self._rest_joint_pos: torch.Tensor | None = None
        self._rest_ee_pos_w: torch.Tensor | None = None
        self._initial_ee_pos_w: torch.Tensor | None = None
        self._gripper_down_yaw_w: torch.Tensor | None = None
        self._gripper_down_yaw_offset_w: torch.Tensor | None = None
        self._current_object_idx: int = 0
        self._event: int = 0
        self._events_dt: list[int] = list(_PHASE_DURATIONS_PER_OBJECT) * len(_PICK_ORDER)
        self._reset_recovery_state()

    def _reset_recovery_state(self) -> None:
        """Per-object state of the round-3 recovery demonstrations."""
        self._attempt_obj_z: torch.Tensor | None = None     # object z when the grasp phase started (settled)
        self._attempt_obj_yaw: torch.Tensor | None = None   # object yaw when the attempt started
        self._hover_offset_xy: torch.Tensor | None = None   # jitter for the current attempt
        self._miss_offset_xy: torch.Tensor | None = None    # deliberate-miss offset for the current attempt
        self._retries: int = 0                              # retries used for the current object
        self._episode_misses: int = 0                       # deliberate misses so far this episode
        self.recovery_log: list[str] = []                   # what happened, for the [DIAG] line / console

    # ------------------------------------------------------------------
    # StateMachineBase interface
    # ------------------------------------------------------------------

    def setup(self, env) -> None:
        robot = env.scene["robot"]
        self._ee_body_idx = _find_body_index(robot, _EE_BODY_NAME)
        joint_names = list(robot.data.joint_names)
        missing = [j for j in _FRANKA_ARM_JOINT_NAMES if j not in joint_names]
        if missing:
            raise ValueError(f"Missing Franka joints {missing} in {joint_names}")
        self._arm_joint_ids = [joint_names.index(j) for j in _FRANKA_ARM_JOINT_NAMES]

        if self._ee_body_idx < 0:
            raise ValueError(f"Could not find body '{_EE_BODY_NAME}' in Franka.")
        if robot.is_fixed_base:
            self._jacobi_body_idx = self._ee_body_idx - 1
            self._jacobi_joint_ids = self._arm_joint_ids
        else:
            self._jacobi_body_idx = self._ee_body_idx
            self._jacobi_joint_ids = [jid + 6 for jid in self._arm_joint_ids]

        self._rest_joint_pos = torch.zeros(env.num_envs, len(joint_names), device=env.device)
        for idx, name in enumerate(joint_names):
            if name in _FRANKA_REST_JOINT_POS:
                self._rest_joint_pos[:, idx] = _FRANKA_REST_JOINT_POS[name]

        robot.write_joint_state_to_sim(
            position=self._rest_joint_pos,
            velocity=torch.zeros_like(self._rest_joint_pos),
        )
        env.sim.step(render=False)
        env.scene.update(dt=env.physics_dt)
        self._rest_ee_pos_w = self._ee_pos_w(robot).clone()

    def success_mask(self, env) -> torch.Tensor:
        """(num_envs,) bool: which envs completed the task."""
        plate_pos = env.scene[_PLATE_NAME].data.root_pos_w - env.scene.env_origins
        fork_pos = env.scene[_FORK_NAME].data.root_pos_w - env.scene.env_origins
        knife_pos = env.scene[_KNIFE_NAME].data.root_pos_w - env.scene.env_origins

        done = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)

        fork_dist_xy = torch.norm(fork_pos[:, :2] - plate_pos[:, :2], dim=1)
        knife_dist_xy = torch.norm(knife_pos[:, :2] - plate_pos[:, :2], dim=1)

        done = torch.logical_and(done, fork_dist_xy <= _SUCCESS_MAX_DIST_XY)
        done = torch.logical_and(done, knife_dist_xy <= _SUCCESS_MAX_DIST_XY)
        done = torch.logical_and(done, fork_pos[:, 0] < plate_pos[:, 0]) # fork left
        done = torch.logical_and(done, knife_pos[:, 0] > plate_pos[:, 0]) # knife right

        return done

    def check_success(self, env) -> bool:
        """True when every env completed the task."""
        return bool(self.success_mask(env).all().item())

    def pre_step(self, env) -> None:
        pass

    def get_action(self, env) -> torch.Tensor:
        robot = env.scene["robot"]
        robot.write_joint_damping_to_sim(damping=10.0)

        device = env.device
        num_envs = env.num_envs

        obj_name = _PICK_ORDER[self._current_object_idx]
        x_sign = _PLACE_X_SIGNS[self._current_object_idx]
        obj_pos_w = env.scene[obj_name].data.root_pos_w.clone()
        obj_quat_w = env.scene[obj_name].data.root_quat_w.clone()
        plate_pos_w = env.scene[_PLATE_NAME].data.root_pos_w.clone()
        robot_root_pos_w = robot.data.root_pos_w.clone()

        place_target_w = plate_pos_w.clone()
        place_target_w[:, 0] += x_sign * _PLACE_OFFSET

        if self._step_count == 0 and self._event == 0:
            self._initial_ee_pos_w = self._ee_pos_w(robot).clone()

        phase_in_cycle = self._event % _PHASES_PER_OBJECT

        # --- Round-3 recovery logic -------------------------------------------------
        if phase_in_cycle == 0 and self._step_count == 0:
            self._start_attempt(obj_name, obj_pos_w, obj_quat_w, num_envs, device)
        if phase_in_cycle == _GRASP_PHASE and self._step_count == 0:
            self._attempt_obj_z = obj_pos_w[:, 2].clone()   # object has settled on the table by now
        if (_LIFT_CHECK and phase_in_cycle == _MOVE_ABOVE_PLACE_PHASE and self._step_count == 0
                and self._attempt_obj_z is not None):
            lifted = (obj_pos_w[:, 2] - self._attempt_obj_z) > _LIFT_MIN_RISE
            if not bool(lifted.all()) and self._retries < _MAX_RETRIES_PER_OBJECT:
                self._retries += 1
                msg = f"{obj_name}: lift failed (rise {float((obj_pos_w[0, 2] - self._attempt_obj_z[0]) * 100):.1f} cm) -> retry"
                self.recovery_log.append(msg)
                print(f"[SM recovery] {msg}", flush=True)
                self._event -= _MOVE_ABOVE_PLACE_PHASE      # back to "move above object" of this object
                self._step_count = 0
                self._initial_ee_pos_w = None
                phase_in_cycle = 0
                # The failed grasp may have turned the object: rotate the cached grasp yaw by
                # the same amount (works for the knife too, whose base yaw is fixed to 0).
                if self._gripper_down_yaw_w is not None and self._attempt_obj_yaw is not None:
                    d_yaw = _yaw_from_quat_wxyz(obj_quat_w).to(self._gripper_down_yaw_w.dtype) - self._attempt_obj_yaw
                    d_yaw = torch.atan2(torch.sin(d_yaw), torch.cos(d_yaw))
                    self._gripper_down_yaw_w = self._gripper_down_yaw_w + d_yaw
                self._start_attempt(obj_name, obj_pos_w, obj_quat_w, num_envs, device)

        target_quat_w = self._gripper_down_quat_w(
            obj_quat_w,
            obj_name,
            num_envs,
            device,
            obj_quat_w.dtype,
            yaw_offset=_GRASP_YAW_OFFSET,
        )

        grasp_anchor_w = _retreat_xy_toward(
            obj_pos_w,
            robot_root_pos_w,
            _GRASP_RETREAT_PER_OBJECT.get(obj_name, 0.0),
        )

        if self._miss_offset_xy is not None and phase_in_cycle in (1, 2):
            grasp_anchor_w = grasp_anchor_w.clone()
            grasp_anchor_w[:, :2] += self._miss_offset_xy

        if phase_in_cycle == 0:
            hover_w = obj_pos_w
            if self._hover_offset_xy is not None:
                hover_w = obj_pos_w.clone()
                hover_w[:, :2] += self._hover_offset_xy
            target_pos_w, gripper_cmd = self._phase_move_above_object(hover_w, num_envs, device)
        elif phase_in_cycle == 1:
            target_pos_w, gripper_cmd = self._phase_approach_object(grasp_anchor_w, num_envs, device)
            if _RECOVERY_ON and self._step_count < _ALIGN_STEPS:
                target_pos_w = target_pos_w.clone()
                target_pos_w[:, 2] = obj_pos_w[:, 2] + _HOVER_Z_OFFSET   # line up at hover height first
        elif phase_in_cycle == 2:
            target_pos_w, gripper_cmd = self._phase_grasp(grasp_anchor_w, num_envs, device)
        elif phase_in_cycle == 3:
            target_pos_w, gripper_cmd = self._phase_lift(obj_pos_w, num_envs, device)
        elif phase_in_cycle == 4:
            target_pos_w, gripper_cmd = self._phase_move_above_place(place_target_w, num_envs, device)
        elif phase_in_cycle == 5:
            target_pos_w, gripper_cmd = self._phase_lower_to_release(place_target_w, num_envs, device)
        else:
            target_pos_w, gripper_cmd = self._phase_retreat(place_target_w, num_envs, device)

        return self._joint_position_franka_action(env, target_pos_w, target_quat_w, gripper_cmd)

    def _start_attempt(self, obj_name, obj_pos_w, obj_quat_w, num_envs, device) -> None:
        """Called when an object's hover phase starts (first attempt or retry)."""
        self._attempt_obj_z = None
        self._attempt_obj_yaw = _yaw_from_quat_wxyz(obj_quat_w).to(obj_pos_w.dtype)
        dtype = obj_pos_w.dtype
        # Hover jitter: uniform in a disk of radius _HOVER_JITTER.
        if _HOVER_JITTER > 0:
            r = _HOVER_JITTER * torch.sqrt(torch.rand(num_envs, device=device, dtype=dtype))
            a = 2 * math.pi * torch.rand(num_envs, device=device, dtype=dtype)
            self._hover_offset_xy = torch.stack([r * torch.cos(a), r * torch.sin(a)], dim=-1)
        else:
            self._hover_offset_xy = None
        # Deliberate miss: only on the first attempt, sideways along the finger-closing axis.
        self._miss_offset_xy = None
        if (self._retries == 0 and self._episode_misses == 0 and _MISS_PROB > 0
                and obj_name in _MISS_OBJECTS and float(torch.rand(1)) < _MISS_PROB):
            self._episode_misses += 1
            quat = self._gripper_down_quat_w(obj_quat_w, obj_name, num_envs, device, dtype,
                                             yaw_offset=_GRASP_YAW_OFFSET)
            finger_axis = quat_apply(quat, torch.tensor([[0.0, 1.0, 0.0]], device=device, dtype=dtype).expand(num_envs, 3))
            axis_xy = finger_axis[:, :2] / torch.linalg.norm(finger_axis[:, :2], dim=-1, keepdim=True).clamp_min(1e-6)
            sign = 1.0 if float(torch.rand(1)) < 0.5 else -1.0
            self._miss_offset_xy = sign * _MISS_OFFSET * axis_xy
            msg = f"{obj_name}: deliberate miss {_MISS_OFFSET * 100:.0f} cm"
            self.recovery_log.append(msg)
            print(f"[SM recovery] {msg}", flush=True)

    # ------------------------------------------------------------------
    # Phase helpers
    # ------------------------------------------------------------------

    def _phase_move_above_object(self, obj_pos_w, num_envs, device):
        target = obj_pos_w.clone()
        target[:, 2] += _HOVER_Z_OFFSET
        if self._initial_ee_pos_w is not None:
            denom = max(self._events_dt[self._event] - 1, 1)
            alpha = min(self._step_count / denom, 1.0)
            target = (1.0 - alpha) * self._initial_ee_pos_w + alpha * target
        return target, _constant_gripper(num_envs, device, _GRIPPER_OPEN)

    def _phase_approach_object(self, obj_pos_w, num_envs, device):
        target = obj_pos_w.clone()
        target[:, 2] += _GRASP_Z_OFFSET
        return target, _constant_gripper(num_envs, device, _GRIPPER_OPEN)

    def _phase_grasp(self, obj_pos_w, num_envs, device):
        # Hold the same height as the approach phase so the EE doesn't keep
        # descending while the fingers are closing — that timing race causes
        # empty grasps.
        target = obj_pos_w.clone()
        target[:, 2] += _GRASP_Z_OFFSET
        return target, _constant_gripper(num_envs, device, _GRIPPER_CLOSE)

    def _phase_lift(self, obj_pos_w, num_envs, device):
        target = obj_pos_w.clone()
        target[:, 2] += _LIFT_Z_OFFSET
        return target, _constant_gripper(num_envs, device, _GRIPPER_CLOSE)

    def _phase_move_above_place(self, place_pos_w, num_envs, device):
        target = place_pos_w.clone()
        target[:, 2] += _LIFT_Z_OFFSET
        return target, _constant_gripper(num_envs, device, _GRIPPER_CLOSE)

    def _phase_lower_to_release(self, place_pos_w, num_envs, device):
        target = place_pos_w.clone()
        target[:, 2] += _RELEASE_Z_OFFSET
        return target, _constant_gripper(num_envs, device, _GRIPPER_CLOSE)

    def _phase_retreat(self, place_pos_w, num_envs, device):
        target = place_pos_w.clone()
        target[:, 2] += _LIFT_Z_OFFSET
        return target, _constant_gripper(num_envs, device, _GRIPPER_OPEN)

    # ------------------------------------------------------------------
    # Timeline
    # ------------------------------------------------------------------

    def advance(self) -> None:
        if self._episode_done:
            return

        self._step_count += 1
        if self._step_count < self._events_dt[self._event]:
            return

        self._event += 1
        self._step_count = 0

        if self._event >= len(self._events_dt):
            self._episode_done = True
            return

        new_obj_idx = self._event // _PHASES_PER_OBJECT
        if new_obj_idx != self._current_object_idx:
            self._current_object_idx = new_obj_idx
            self._initial_ee_pos_w = None
            self._gripper_down_yaw_w = None
            self._gripper_down_yaw_offset_w = None
            self._retries = 0
            self._miss_offset_xy = None
            self._hover_offset_xy = None
            self._attempt_obj_z = None

    def reset(self) -> None:
        self._step_count = 0
        self._episode_done = False
        self._event = 0
        self._current_object_idx = 0
        self._initial_ee_pos_w = None
        self._gripper_down_yaw_w = None
        self._gripper_down_yaw_offset_w = None
        self._reset_recovery_state()

    # ------------------------------------------------------------------
    # IK / control helpers (same as CupStackingStateMachine)
    # ------------------------------------------------------------------

    def _ee_pos_w(self, robot) -> torch.Tensor:
        body_idx = self._ee_body_idx if self._ee_body_idx >= 0 else -1
        return robot.data.body_pos_w[:, body_idx, :]

    def _ee_quat_w(self, robot) -> torch.Tensor:
        body_idx = self._ee_body_idx if self._ee_body_idx >= 0 else -1
        return robot.data.body_quat_w[:, body_idx, :]

    def _joint_position_franka_action(
        self,
        env,
        target_pos_w: torch.Tensor,
        target_quat_w: torch.Tensor,
        gripper_cmd: torch.Tensor,
    ) -> torch.Tensor:
        robot = env.scene["robot"]
        root_pos_w = robot.data.root_pos_w
        root_quat_w = robot.data.root_quat_w
        root_quat_inv = quat_inv(root_quat_w)

        target_pos_root = quat_apply(root_quat_inv, target_pos_w - root_pos_w)
        ee_pos_root = quat_apply(root_quat_inv, self._ee_pos_w(robot) - root_pos_w)
        delta_pos_root = _clamp_delta(target_pos_root - ee_pos_root)

        delta_quat_w = _shortest_quat(quat_mul(target_quat_w, quat_inv(self._ee_quat_w(robot))))
        delta_rot_w = axis_angle_from_quat(delta_quat_w)
        delta_rot_root = _clamp_delta(quat_apply(root_quat_inv, delta_rot_w), _MAX_ROT_DELTA)

        pose_delta_root = torch.cat([delta_pos_root, delta_rot_root], dim=-1)
        joint_pos_target = self._arm_joint_pos(robot) + self._compute_delta_joint_pos(
            pose_delta_root, self._ee_jacobian_root(robot)
        )
        joint_pos_target = self._clamp_arm_joint_pos(robot, joint_pos_target)
        return torch.cat([joint_pos_target, gripper_cmd], dim=-1)

    def _arm_joint_pos(self, robot) -> torch.Tensor:
        if not self._arm_joint_ids:
            raise RuntimeError("setup() must run before requesting actions.")
        return robot.data.joint_pos[:, self._arm_joint_ids]

    def _ee_jacobian_root(self, robot) -> torch.Tensor:
        if self._jacobi_body_idx < 0 or not self._jacobi_joint_ids:
            raise RuntimeError("setup() must run before requesting actions.")

        jacobian = robot.root_physx_view.get_jacobians()[
            :, self._jacobi_body_idx, :, self._jacobi_joint_ids
        ].clone()
        root_rot_matrix = matrix_from_quat(quat_inv(robot.data.root_quat_w))
        jacobian[:, :3, :] = torch.bmm(root_rot_matrix, jacobian[:, :3, :])
        jacobian[:, 3:, :] = torch.bmm(root_rot_matrix, jacobian[:, 3:, :])
        return jacobian

    def _compute_delta_joint_pos(self, pose_delta: torch.Tensor, jacobian: torch.Tensor) -> torch.Tensor:
        jacobian_t = torch.transpose(jacobian, dim0=1, dim1=2)
        lambda_matrix = (_IK_DLS_LAMBDA**2) * torch.eye(
            jacobian.shape[1], device=jacobian.device, dtype=jacobian.dtype
        )
        delta_joint_pos = (
            jacobian_t @ torch.inverse(jacobian @ jacobian_t + lambda_matrix) @ pose_delta.unsqueeze(-1)
        )
        return delta_joint_pos.squeeze(-1)

    def _clamp_arm_joint_pos(self, robot, joint_pos: torch.Tensor) -> torch.Tensor:
        joint_pos_limits = getattr(robot.data, "soft_joint_pos_limits", None)
        if joint_pos_limits is None:
            joint_pos_limits = getattr(robot.data, "joint_pos_limits", None)
        if joint_pos_limits is None:
            return joint_pos
        arm_joint_pos_limits = joint_pos_limits[:, self._arm_joint_ids, :]
        return torch.clamp(joint_pos, arm_joint_pos_limits[..., 0], arm_joint_pos_limits[..., 1])

    def _gripper_down_quat_w(
        self,
        obj_quat_w: torch.Tensor,
        obj_name: str,
        num_envs: int,
        device: torch.device,
        dtype: torch.dtype,
        yaw_offset: float = 0.0,
    ) -> torch.Tensor:
        if self._gripper_down_yaw_w is None or self._gripper_down_yaw_w.shape[0] != num_envs:
            base_yaw = _yaw_from_quat_wxyz(obj_quat_w).to(device=device, dtype=dtype) # gripper aligned with the orientation of the object
            self._gripper_down_yaw_offset_w = torch.empty(num_envs, device=device, dtype=dtype).uniform_(
                _GRIPPER_DOWN_YAW_OFFSET_RANGE[0],
                _GRIPPER_DOWN_YAW_OFFSET_RANGE[1],
            )
            if obj_name == _KNIFE_NAME:
                base_yaw = torch.zeros_like(base_yaw) # fixed direction
            self._gripper_down_yaw_w = (
                base_yaw + yaw_offset + self._gripper_down_yaw_offset_w
            ).clone()

        roll = torch.full((num_envs,), _GRIPPER_DOWN_ROLL_W, device=device, dtype=dtype)
        pitch = torch.full((num_envs,), _GRIPPER_DOWN_PITCH_W, device=device, dtype=dtype)
        yaw = self._gripper_down_yaw_w.to(device=device, dtype=dtype)
        return quat_from_euler_xyz(roll, pitch, yaw)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def is_episode_done(self) -> bool:
        return self._episode_done

    @property
    def step_count(self) -> int:
        return self._step_count

    @property
    def task_object_names(self) -> tuple[str, ...]:
        return (_FORK_NAME, _KNIFE_NAME, _PLATE_NAME)
