"""Robot definitions and semantic-slot adapters for state and kinematics."""
from dataclasses import dataclass

import mujoco as mj
import numpy as np
import torch
import torch.nn.functional as F
import yaml

from .geometry import quat_to_mat
from .kinematics import G1Kinematics
from . import g1_control

from .config import project_path


def tensor(value, device, dtype=torch.float32):
    return torch.as_tensor(np.array(value), device=device, dtype=dtype)


def is_head_body(model, name, explicit_head_bodies):
    body = model.body(name).id
    while body:
        body_name = model.body(body).name
        if body_name in explicit_head_bodies or any(part in body_name.casefold() for part in ("head", "neck")):
            return True
        body = int(model.body_parentid[body])
    return False


@dataclass
class RobotSpec:
    id: str
    model: mj.MjModel
    xml: str
    root_body: str
    joint_names: tuple
    semantic: tuple
    signs: tuple
    tracked: tuple
    style_bodies: tuple
    reference: dict
    control_source: str
    q_addr: np.ndarray
    v_addr: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    effort: np.ndarray
    default: np.ndarray
    scale: np.ndarray
    plane: int

    @property
    def J(self):
        return len(self.joint_names)

    def metadata(self):
        info = dict(id=self.id, xml=self.xml, root_body=self.root_body, control_source=self.control_source,
                    joints=list(self.joint_names), semantic=list(self.semantic), sign=list(self.signs))
        for key in ("q_addr", "v_addr", "lower", "upper", "kp", "kd", "effort", "default", "scale"):
            info[key] = getattr(self, key).tolist()
        info["tracked_bodies"] = list(self.tracked)
        info["style_bodies"] = list(self.style_bodies)
        return info


def load_robot(robot, sim):
    cfg = yaml.safe_load(project_path(robot["spec"]).read_text())
    if cfg["id"] != robot["id"]:
        raise ValueError("Robot ID and spec disagree")
    xml = project_path(cfg["mjcf"])
    spec = mj.MjSpec.from_file(str(xml))
    src = spec.compile()
    if (src.jnt_type[0] != mj.mjtJoint.mjJNT_FREE or src.jnt_qposadr[0] != 0
            or src.jnt_dofadr[0] != 0 or src.jnt_bodyid[0] != src.body(cfg["root_body"]).id
            or not np.all(src.jnt_type[1:] == mj.mjtJoint.mjJNT_HINGE)):
        raise ValueError(f"{cfg['id']}: expected one free root and exclusively controlled hinges")
    names = tuple(src.joint(i).name for i in range(1, src.njnt))
    if len(set(names)) != len(names) or not all(names):
        raise ValueError("Controlled joints must have unique names")
    j = len(names)
    semantic_map = cfg.get("semantic", {n: n.removesuffix("_joint") for n in names})
    if set(semantic_map) != set(names) or len(set(semantic_map.values())) != j:
        raise ValueError("Provide exactly one semantic slot per controlled joint")
    semantic = tuple(semantic_map[n] for n in names)
    signs = tuple(cfg.get("signs", {}).get(n, 1) for n in names)
    if set(signs) - {-1, 1}:
        raise ValueError("Slot signs must be -1 or 1")

    qadr, vadr = src.jnt_qposadr[1:].copy(), src.jnt_dofadr[1:].copy()
    armature = src.dof_armature[vadr].copy()
    low, high = src.jnt_range[1:].T.copy()
    effort = src.jnt_actfrcrange[1:, 1].copy()
    mode = cfg["control"]
    mode = {"uni_g1": "g1_calibrated", "ufo_roban": "joint_pd"}.get(mode, mode)
    if mode == "g1_calibrated":
        if names != tuple(g1_control.G1_JOINT_NAMES):
            raise ValueError("G1 joint order differs from the pinned source")
        effort, _, armature = np.array([g1_control.motor_of(n) for n in names]).T
        kp = np.array([g1_control._kp(a) for a in armature])
        kd = np.array([g1_control._kd(a) for a in armature])
        default, scale = g1_control.default_joint_pos_list(), [g1_control.action_scale(n) for n in names]
    elif mode == "joint_pd":
        raw = yaml.safe_load(project_path(cfg["control_file"]).read_text())
        control = raw["training"]["control"]
        effort_by_joint = dict(zip(raw["control_joints"]["names"], control["effort_limit"], strict=True))
        effort = np.array([effort_by_joint[n] * control["effort_limit_scale"] for n in names])
        kp, kd = (np.array([control[k][n] for n in names]) for k in ("stiffness", "damping"))
        default = [raw["training"]["init_state"]["default_joint_angles"][n] for n in names]
        scale = [control.get("action_target_scales", {}).get(n, control["action_scale"]) for n in names]
    elif mode == "mjcf_armature":
        omega = 2 * np.pi * cfg["natural_frequency_hz"]
        kp = armature * omega**2
        kd = 2 * cfg["damping_ratio"] * armature * omega
        default = src.qpos0[qadr]
        scale = 0.25 * effort / kp
    else:
        raise ValueError(f"Unknown robot control source {mode}")
    if sim.get("normalize_action_effort", False):
        # MorphMimic Eq. (3) and Uni-SuperMimic's G1 use the same effort fraction.
        scale = 0.25 * effort / kp
    default, scale = np.array(default), np.array(scale)
    if (not all(np.isfinite(x).all() for x in (kp, kd, effort, default, scale))
            or np.any(np.stack([effort, kp, kd, scale]) <= 0)
            or np.any((default < low) | (default > high))):
        raise ValueError(f"{cfg['id']}: invalid joint control or limit")

    # Use MuJoCo's native position actuator: the same PD/force limit is applied
    # inside each of the four physics substeps, on either simulator.
    for key in list(spec.keys):
        spec.delete(key)
    for actuator in list(spec.actuators):
        spec.delete(actuator)
    for n, p, d, limit, a in zip(names, kp, kd, effort, armature, strict=True):
        spec.joint(n).armature = float(a)
        actuator = spec.add_actuator(name=f"mimic_{n}", target=n, trntype=mj.mjtTrn.mjTRN_JOINT)
        actuator.set_to_position(float(p), float(d))
        actuator.forcelimited = 1
        actuator.forcerange = [-float(limit), float(limit)]
    uni_domain = sim.get("uni_domain_randomization", False)
    ground_priority = 0 if uni_domain else 1
    if not np.any(src.geom_type == mj.mjtGeom.mjGEOM_PLANE):
        spec.worldbody.add_geom(name="mimic_ground", type=mj.mjtGeom.mjGEOM_PLANE,
                                size=[0, 0, 0.05], friction=[0.75, 0.005, 0.0001], priority=ground_priority)
    else:
        for geom in spec.geoms:
            if geom.type == mj.mjtGeom.mjGEOM_PLANE:
                geom.pos[2] = 0.0
                geom.priority = ground_priority
    spec.option.timestep = sim["sim_dt"]
    spec.option.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    if uni_domain:
        spec.option.cone = mj.mjtCone.mjCONE_PYRAMIDAL
    if sim.get("party_solver", False):
        spec.option.solver = mj.mjtSolver.mjSOL_NEWTON
        spec.option.cone = mj.mjtCone.mjCONE_PYRAMIDAL
        spec.option.iterations = 100
        spec.option.ls_iterations = 50
        spec.option.tolerance = 1e-6
        spec.option.ccd_iterations = 35
    model = spec.compile()
    planes = np.flatnonzero(model.geom_type == mj.mjtGeom.mjGEOM_PLANE)
    if len(planes) != 1 or not np.allclose(model.geom_pos[planes[0], 2], 0):
        raise ValueError("The SEED task requires one ground plane at z=0")
    if tuple(model.joint(i).name for i in range(1, model.njnt)) != names or model.nu != j:
        raise ValueError("Position actuators changed joint order")
    tracked = tuple(cfg["tracked"])
    if sim.get("exclude_head_tracking", False):
        head_bodies = frozenset(cfg.get("head_tracking_bodies", ()))
        tracked = tuple(name for name in tracked if not is_head_body(model, name, head_bodies))
    style = (cfg["torso"], *cfg["hands"], *cfg["feet"])
    if not set(style) <= set(tracked):
        raise ValueError("Track the torso, hands and feet for FK features")
    source = mode + "+effort_scaled_action" if sim.get("normalize_action_effort", False) else mode
    return RobotSpec(cfg["id"], model, cfg["mjcf"], cfg["root_body"], names, semantic, signs, tracked,
                     style, cfg["reference"], source, qadr, vadr, low, high,
                     kp, kd, effort, default, scale, int(planes[0]))


class SlotMap:
    """Use gather and explicit signs/masks for Torch and ONNX, including joint offsets."""

    def __init__(self, robot, slots, device, *, sensor_only=False):
        self.names = tuple(slots)
        self.sensor_only = sensor_only
        self.native_dim = robot.J
        self.native_to_slot = tensor([slots.index(k) for k in robot.semantic], device, torch.long)
        self.native_sign = tensor(robot.signs, device)
        self.mask = torch.zeros(len(slots), device=device)
        self.mask[self.native_to_slot] = 1
        self.slot_to_native = torch.zeros(len(slots), dtype=torch.long, device=device)
        self.slot_to_native[self.native_to_slot] = torch.arange(robot.J, device=device)
        self.slot_sign = self.native_sign[self.slot_to_native] * self.mask

    def pack(self, value):
        return value.index_select(-1, self.slot_to_native) * self.slot_sign

    def unpack(self, value):
        return value.index_select(-1, self.native_to_slot) * self.native_sign

    def state(self, state):
        return (*state[:4], self.pack(state[4]), self.pack(state[5]))

    def native_state(self, state):
        return (*state[:4], self.unpack(state[4]), self.unpack(state[5]))

    def observation(self, x):
        j = self.native_dim
        if self.sensor_only:
            imu, q, qd, a = x.split((6, j, j, j), -1)
            return torch.cat((imu, self.pack(q), self.pack(qd), self.pack(a)), -1)
        q, qd, inertial, a, root = x.split((j, j, 6, j, x.shape[-1] - 3*j - 6), -1)
        return torch.cat((self.pack(q), self.pack(qd), inertial, self.pack(a), root), -1)

    def goal(self, x):
        root, q, qd = x.split((15, self.native_dim, self.native_dim), -1)
        return torch.cat((root, self.pack(q), self.pack(qd)), -1)

    def actor_goal(self, x):
        if self.sensor_only:
            q, qd, rotation = x.split((self.native_dim, self.native_dim, 6), -1)
            return torch.cat((self.pack(q), self.pack(qd), rotation), -1)
        return self.goal(x)

    def context(self, xi, payload_max=0.0):
        j = self.native_dim
        parts = ((xi[..., :1] - 0.75) / 0.45, self.pack(xi[..., 1:1+j]) / 0.01,
                 xi[..., 1+j:4+j] / 0.05)
        if payload_max:
            masses = xi[..., 4+j:]
            if not masses.shape[-1]:
                masses = xi.new_zeros((*xi.shape[:-1], 2))
            parts += (2*masses / payload_max - 1,)
        return torch.cat(parts, -1)


def semantic_union(specs):
    used = {name for spec in specs for name in spec.semantic}
    standard = [name.removesuffix("_joint") for name in g1_control.G1_JOINT_NAMES]
    return [s for s in standard if s in used] + sorted(used.difference(standard))


def morphology(spec, slots, slot_map):
    """Deterministic 64D projection of MJCF and controller data in semantic order."""
    m = spec.model
    body = m.jnt_bodyid[1:]
    axes = m.jnt_axis[1:] * np.array(spec.signs)[:, None]
    signed_limit = np.sort(np.stack((spec.lower, spec.upper), -1) * np.array(spec.signs)[:, None], -1)
    rows = np.column_stack((
        np.ones(spec.J), axes, signed_limit / np.pi, spec.default * np.array(spec.signs) / np.pi,
        np.log1p(spec.kp) / 6, np.log1p(spec.kd) / 4, np.log1p(spec.effort) / 6, spec.scale,
        np.log1p(m.body_mass[body]), np.log1p(m.body_inertia[body]),
        m.body_pos[body], np.log1p(m.dof_armature[spec.v_addr]),
    ))
    padded = np.zeros((len(slots), rows.shape[-1]), np.float32)
    padded[[slots.index(s) for s in spec.semantic]] = rows
    root = m.body(spec.root_body).id
    global_features = np.r_[np.log1p(m.body_mass.sum()) / 5, np.log1p(m.body_inertia.sum(0)),
                            np.log1p(m.body_mass[root]), np.log1p(m.body_inertia[root])]
    packed = torch.from_numpy(np.r_[global_features, padded.ravel()].astype(np.float32))
    generator = torch.Generator().manual_seed(61874)
    projection = torch.randn((packed.numel(), 64), generator=generator) / packed.numel()**0.5
    return (packed @ projection).to(slot_map.mask.device)


class RobotKinematics(G1Kinematics):
    """Populate the official differentiable FK with a robot's MJCF tree.

    Fixed tracked links (e.g. Roban handballs) use a zero-angle dummy hinge.
    Keep only the tracked bodies and their ancestors; no sensor/visual branches.
    """

    def __init__(self, robot, device):
        m = robot.model
        self.device = torch.device(device)
        root = m.body(robot.root_body).id
        tracked = [m.body(name).id for name in robot.tracked]
        used = {root}
        for body in tracked:
            while body and body not in used:
                used.add(body)
                body = int(m.body_parentid[body])
        bodies = sorted(used)
        if bodies[0] != root:
            raise ValueError("Tracked bodies must descend from the free root")
        self.num_bodies = len(bodies)
        self.body_names = [m.body(i).name for i in bodies]
        self.parent, self.joint_idx, axes = [-1], [-1], [[0, 0, 1]]
        for i in bodies[1:]:
            self.parent.append(bodies.index(m.body_parentid[i]))
            if m.body_jntnum[i] == 0:
                self.joint_idx.append(robot.J)
                axes.append([0, 0, 1])
            else:
                a = int(m.body_jntadr[i])
                if (m.body_jntnum[i] != 1 or not np.allclose(m.jnt_pos[a], 0)
                        or abs(m.qpos0[m.jnt_qposadr[a]]) > 1e-8):
                    raise ValueError("Upstream FK requires one zero-reference centered hinge per body")
                self.joint_idx.append(robot.joint_names.index(m.joint(a).name))
                axes.append(m.jnt_axis[a])
        self.axes = tensor(axes, device)
        self.off_p = tensor(m.body_pos[bodies], device)
        self.off_R = quat_to_mat(tensor(m.body_quat[bodies], device))
        self.tracked_idx = [bodies.index(i) for i in tracked]
        self.style_indices = [robot.tracked.index(n) for n in robot.style_bodies]
        self.q_lo, self.q_hi = tensor(robot.lower, device), tensor(robot.upper, device)

    def forward(self, p, R, v, w, q, qd, all_bodies=False):
        return super().forward(p, R, v, w, F.pad(q, (0, 1)), F.pad(qd, (0, 1)), all_bodies)
