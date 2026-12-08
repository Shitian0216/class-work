"""Batched MJWarp simulation and a MuJoCo CPU validation backend."""
import contextlib
import time

import mujoco as mj
import numpy as np
import torch

from .geometry import matvec, quat_to_mat, unflatten_state

from .getup import lying_start
from .hybrid_sampling import HybridResetSampler
from .robot import tensor
from .sampling import UniResetSampler
from .robust_tracking import StubbornScore


class RobotEnv:
    def __init__(self, spec, mdp, num_envs, cfg, device, *, clip_start_partition=None, reset_sampler=None,
                 paper_dynamics=None, getup_push=None, getup=None, iteration=0):
        self.spec, self.mdp, self.motion = spec, mdp, mdp.motion
        self.device, self.n, self.cfg = torch.device(device), num_envs, cfg
        self.model = spec.model
        self.substeps = round(cfg["ctrl_dt"] / cfg["sim_dt"])
        self.j, self.root = spec.J, self.model.body(spec.root_body).id
        self.qadr, self.vadr = tensor(spec.q_addr, device, torch.long), tensor(spec.v_addr, device, torch.long)
        self.default, self.scale = tensor(spec.default, device), tensor(spec.scale, device)
        actuator_order = cfg.get("actuator_order")
        self.actuator_order = None if actuator_order is None else tensor(actuator_order, device, torch.long)
        self.q_lo, self.q_hi = mdp.kin.q_lo, mdp.kin.q_hi
        self.ep_step = torch.zeros(num_envs, device=device, dtype=torch.int32)
        self.f = torch.zeros(num_envs, device=device, dtype=torch.long)
        self.a_prev = torch.zeros((num_envs, self.j), device=device)
        self.payload_max = cfg.get("wrist_payload", 0.0)
        self.xi = torch.zeros((num_envs, self.j + 4 + 2*(self.payload_max > 0)), device=device)
        self.offset_slice = slice(1, self.j + 1)
        self.com_slice = slice(self.j + 1, self.j + 4)
        self.randomization_initialized = False
        if self.payload_max:
            self.wrist_ids = [self.model.body(name).id for name in spec.style_bodies[1:3]]
            self.wrist_mass = tensor(self.model.body_mass[self.wrist_ids], device)
        self.reset_counts = torch.zeros(2, device=device, dtype=torch.long)
        self.clip_start_partition = clip_start_partition
        self.reset_sampler = reset_sampler
        self.clip_starts_to_cover = None
        self.clip_starts_covered = torch.zeros((), device=device, dtype=torch.long)
        self.is_lie = torch.zeros(num_envs, device=device, dtype=torch.bool)
        self.robustness = cfg.get("robustness")
        self.getup = getup
        self.getup_push = getup["push"] if getup is not None else getup_push
        self.getup_stage = 0
        if getup is not None:
            self.getup_immune = torch.zeros_like(self.is_lie)
            self.getup_pushed = torch.zeros_like(self.is_lie)
        if self.getup_push is not None:
            self.getup_push_time_left = torch.full((num_envs,), torch.inf, device=device)
            self.getup_push_counts = torch.zeros(2, device=device, dtype=torch.long)
            self.getup_push_invalid_states = torch.zeros((), device=device, dtype=torch.long)
        self.stubborn = isinstance(mdp, StubbornScore)
        if self.stubborn:
            self.stubborn_counts = torch.zeros(3, device=device, dtype=torch.long)
            self.bad_tracking = torch.zeros_like(self.is_lie)
        if self.robustness:
            if cfg["lie_down_reset_prob"] and not len(self.motion.lie_frames):
                raise ValueError(f"{spec.id}: robustness training requires verified get-up starts")
            self.push_step = torch.full_like(self.ep_step, -1)
            self.push_count = torch.zeros((), device=device, dtype=torch.long)
            if self.robustness.get("repeat_push_step_range"):
                self.episode_pushes = torch.zeros_like(self.ep_step)
            self.recovery_height = torch.zeros(num_envs, device=device)
            self.upright_streak = torch.zeros_like(self.ep_step)
            self.recovery_counts = torch.zeros(2, device=device, dtype=torch.long)
            ends = self.motion.clip_end[self.motion.clip_id[self.motion.lie_frames]]
            self.getup_heights = self.motion.packed_state(ends)[:, 2] * 0.8
        self.sim_steps = 0
        self.uni_domain = cfg.get("uni_domain_randomization", False)
        self.com_body = self.model.body(spec.style_bodies[0]).id if self.uni_domain else self.root
        self.base_com = tensor(self.model.body_ipos[self.com_body], device)
        self.com_width = cfg["com_offset"]
        if self.uni_domain:
            self.robot_geoms = tensor(np.flatnonzero(self.model.geom_bodyid != 0), device, torch.long)
            self.com_width = self.com_width * self.base_com.new_tensor((0.5, 1.0, 1.0))
        self.graph = None
        self.gpu_initialized = False
        self.paper_dynamics = None
        self.sim_compile_seconds = 0.0
        self.check_warp_capacity = cfg.get("check_warp_capacity", False)
        if cfg["backend"] == "mjwarp":
            if self.device.type != "cuda":
                raise ValueError("MJWarp requires a CUDA device; use the CPU check config otherwise")
            import mujoco_warp as mw
            import warp as wp

            if (epa_horizon := cfg.get("epa_horizon")) is not None:
                from mujoco_warp._src import collision_convex, collision_flex

                # MJWarp allocates these buffers inside the collision drivers.
                collision_convex.MJ_MAX_EPAHORIZON = epa_horizon
                collision_flex.MJ_MAX_EPAHORIZON = epa_horizon
                print(f"{spec.id} on {self.device}: MJWarp EPA horizon = {epa_horizon}", flush=True)
            self.wp, self.mw = wp, mw
            with wp.ScopedDevice(str(self.device)):
                clock = time.perf_counter()
                self.warp_stream = wp.Stream(device=str(self.device))
                self.torch_warp_stream = wp.stream_to_torch(self.warp_stream)
                # The COM is sampled once per world. Allocate every qpos0-derived
                # field that changes with it before using the official recompute.
                batched = ("geom_friction", "body_ipos", "dof_invweight0", "body_invweight0",
                           "actuator_acc0", "actuator_biasprm", "cam_pos0", "cam_poscom0", "cam_mat0",
                           "light_pos0", "light_poscom0", "light_dir0", "tendon_length0", "tendon_invweight0")
                if self.payload_max:
                    batched += ("body_mass", "body_subtreemass")
                if paper_dynamics:
                    from .push_dynamics import StubbornDynamics
                    batched += StubbornDynamics.model_fields
                self.wm = mw.put_model(self.model, batch_sizes={k: num_envs for k in batched})
                self.wm.stat.meaninertia = wp.zeros(num_envs, dtype=float)
                d = mj.MjData(self.model)
                mj.mj_forward(self.model, d)
                self.wd = mw.put_data(self.model, d, nworld=num_envs, nconmax=cfg.get("nconmax", 96),
                                      njmax=cfg.get("njmax", 384))
                self.qpos, self.qvel, self.ctrl, self.qacc_ws = (
                    wp.to_torch(x) for x in (self.wd.qpos, self.wd.qvel, self.wd.ctrl, self.wd.qacc_warmstart)
                )
                if self.getup_push is not None:
                    self.qacc = wp.to_torch(self.wd.qacc)
                self.friction = wp.to_torch(self.wm.geom_friction)
                self.com = wp.to_torch(self.wm.body_ipos)
                if self.payload_max:
                    self.mass = wp.to_torch(self.wm.body_mass)
                if self.check_warp_capacity:
                    self.constraints = wp.to_torch(self.wd.nefc)
                    self.contacts = wp.to_torch(self.wd.nacon)
                    self.collision_pairs = wp.to_torch(self.wd.ncollision)
                    self.peak_constraints = torch.zeros((), dtype=torch.int32, device=device)
                    self.peak_contacts = torch.zeros_like(self.peak_constraints)
                    self.peak_collision_pairs = torch.zeros_like(self.peak_constraints)
                if self.friction.shape[0] != num_envs or self.com.shape[0] != num_envs:
                    raise RuntimeError("The MJWarp model did not allocate per-world randomization")
                if paper_dynamics:
                    self.paper_dynamics = StubbornDynamics(self, paper_dynamics)
                wp.synchronize_device(str(self.device))
                self.sim_compile_seconds = time.perf_counter() - clock
        else:
            if self.device.type != "cpu":
                raise ValueError("Use CPU with the MuJoCo validation backend")
            # CPU data structures need their own models when friction and COM differ.
            import copy
            self.models = [copy.copy(self.model) for _ in range(num_envs)]
            self.data = [mj.MjData(m) for m in self.models]
            self.qpos = torch.empty((num_envs, self.model.nq), dtype=torch.float32)
            self.qvel = torch.empty((num_envs, self.model.nv), dtype=torch.float32)
        if self.getup is not None:
            self.set_getup_iteration(iteration)
        self.reset_for_training()
        if cfg["backend"] == "mjwarp":
            clock = time.perf_counter()
            with self._stream():
                if self.paper_dynamics is not None:
                    self.mw.set_const(self.wm, self.wd)
                else:
                    if self.payload_max:
                        self.mw.set_const_fixed(self.wm, self.wd)
                    self.mw.set_const_0(self.wm, self.wd)
            torch.cuda.current_stream(self.device).synchronize()
            self.gpu_initialized = True
            self.sim_compile_seconds += time.perf_counter() - clock

    @contextlib.contextmanager
    def _stream(self):
        source = torch.cuda.current_stream(self.device)
        self.torch_warp_stream.wait_stream(source)
        with self.wp.ScopedStream(self.warp_stream, sync_enter=False, sync_exit=False):
            yield
        source.wait_stream(self.torch_warp_stream)

    def _commit(self, mask, state, xi):
        p, v = self.qpos.clone(), self.qvel.clone()
        p[..., :7] = state[..., :7]
        p[..., self.qadr] = state[..., 13:13+self.j].clamp(self.q_lo, self.q_hi)
        v[..., :3] = state[..., 7:10]
        rot = quat_to_mat(state[..., 3:7])
        v[..., 3:6] = matvec(rot.transpose(-1, -2), state[..., 10:13])
        v[..., self.vadr] = state[..., 13+self.j:]
        self.qpos.copy_(torch.where(mask[:, None], p, self.qpos))
        self.qvel.copy_(torch.where(mask[:, None], v, self.qvel))
        if self.cfg["backend"] == "mjwarp":
            self.qacc_ws.masked_fill_(mask[:, None], 0)
            if self.paper_dynamics is not None:
                self.paper_dynamics.reset(mask)
                return
            if self.uni_domain:
                self.friction[:, self.spec.plane, 0].fill_(self.cfg["floor_friction"])
                self.friction[:, self.robot_geoms, 0] = xi[:, :1]
            else:
                self.friction[:, self.spec.plane, 0].copy_(xi[:, 0])
            self.com[:, self.com_body].copy_(self.base_com + xi[:, self.com_slice])
            if self.payload_max and not self.randomization_initialized:
                self.mass[:, self.wrist_ids] = self.wrist_mass + xi[:, -2:]
        else:
            for i in torch.where(mask)[0].tolist():
                model, d = self.models[i], self.data[i]
                mj.mj_resetData(model, d)
                if self.uni_domain:
                    model.geom_friction[self.spec.plane, 0] = self.cfg["floor_friction"]
                    model.geom_friction[self.robot_geoms.numpy(), 0] = float(xi[i, 0])
                else:
                    model.geom_friction[self.spec.plane, 0] = float(xi[i, 0])
                model.body_ipos[self.com_body] = (self.base_com + xi[i, self.com_slice]).numpy()
                if self.payload_max:
                    model.body_mass[self.wrist_ids] = (self.wrist_mass + xi[i, -2:]).numpy()
                mj.mj_setConst(model, d)
                d.qpos[:] = self.qpos[i].numpy()
                d.qvel[:] = self.qvel[i].numpy()
                mj.mj_forward(model, d)

    @torch.no_grad()
    def reset_for_training(self):
        cover_clips = self.cfg.get("cover_clip_starts", False)
        if cover_clips and self.clip_start_partition is not None:
            worker, workers = self.clip_start_partition
            self.clip_starts_to_cover = self.motion.training_clip_starts[worker::workers]
            self.clip_starts_covered.zero_()
            cover_clips = False
        self.reset(torch.ones_like(self.is_lie), cover_clips=cover_clips)

    @torch.no_grad()
    def reset(self, mask, frames=None, lie=None, randomize=True, *, cover_clips=False):
        # Fixed shape on GPU, including resets with no completed environment.
        device = self.device
        if self.getup is not None and not mask.any():
            return
        clip_starts = self.motion.training_clip_starts
        covered = min(self.n, len(clip_starts)) if cover_clips else 0
        sample_frames = frames is None
        if sample_frames:
            if self.reset_sampler is not None:
                frames = self.reset_sampler.sample(self.n, mask.any())
            else:
                normal = self.motion.normal_frames
                frames = normal[torch.randint(len(normal), (self.n,), device=device)]
                ground = self.motion.ground_frames
                if self.cfg.get("include_ground_references", False) and len(ground):
                    count = len(normal) + len(ground)
                    draw = torch.randint(count, (self.n,), device=device)
                    frames = torch.where(draw < len(normal), normal[draw.clamp_max(len(normal) - 1)],
                                         ground[(draw - len(normal)).clamp_min(0)])
            first = self.cfg.get("clip_start_reset_prob", 0)
            if first:
                starts = clip_starts[torch.randint(len(clip_starts), (self.n,), device=device)]
                frames = torch.where(torch.rand(self.n, device=device) < first, starts, frames)
        if lie is None:
            probability = self.cfg["lie_down_reset_prob"] if len(self.motion.lie_frames) else 0
            probability = min(1., probability * self.n / max(1, self.n - covered))
            lie = torch.rand(self.n, device=device) < probability
        if covered:
            frames[:covered] = clip_starts[:covered]
            lie[:covered] = False
        if sample_frames and randomize and self.clip_starts_to_cover is not None:
            pending = self.clip_starts_to_cover
            if pending.numel():
                # Consume first frames only for environments that actually reset upright.
                eligible = mask & ~lie
                count = eligible.cumsum(0)
                positions = self.clip_starts_covered + count - 1
                use_first = eligible & (positions < pending.numel())
                frames = torch.where(use_first, pending[positions.clamp(0, pending.numel() - 1)], frames)
                self.clip_starts_covered.add_(count[-1]).clamp_max_(pending.numel())
        state = self.motion.packed_state(frames)
        if sample_frames and randomize:
            if isinstance(self.reset_sampler, HybridResetSampler):
                state = self.reset_sampler.reset_state(state, self.mdp.soft_lo, self.mdp.soft_hi)
            elif isinstance(self.reset_sampler, UniResetSampler):
                state = self.reset_sampler.reset_state(state, self.q_lo, self.q_hi)
        if self.getup is not None:
            immune = torch.zeros_like(mask)
            lie = torch.zeros_like(mask)
            if sample_frames and randomize:
                # Fill the quota among live worlds. Immune episodes tend to last longer.
                others = (self.getup_immune & ~mask).sum()
                probability = ((self.getup["immune_probability"] * self.n - others) /
                               mask.sum().clamp_min(1)).clamp(0, 1)
                immune = torch.rand(self.n, device=device) < probability
                if self.getup["lie_probability"]:
                    lie = torch.rand(self.n, device=device) < self.getup["lie_probability"]
                    state = lying_start(state, mask & lie, self.getup["lie_height_m"], self.getup["lie_pose_probs"])
            self.getup_immune.copy_(torch.where(mask, immune | lie, self.getup_immune))
            self.getup_pushed.masked_fill_(mask, False)
        elif len(self.motion.lie_frames):
            if randomize:
                pick = torch.randint(len(self.motion.lie_frames), (self.n,), device=device)
            else:
                pick = (frames[:, None] == self.motion.lie_frames).long().argmax(1)
            state = torch.where(lie[:, None], self.motion.lie_states[pick], state)
            frames = torch.where(lie, self.motion.lie_frames[pick], frames)
            if self.robustness:
                self.recovery_height.copy_(torch.where(mask & lie, self.getup_heights[pick],
                                                       self.recovery_height))
        xi = torch.zeros_like(self.xi)
        lo, hi = self.cfg["friction"]
        reuse_uni_context = self.uni_domain and self.randomization_initialized
        if randomize:
            if not reuse_uni_context:
                xi[:, 0] = lo + (hi - lo) * torch.rand(self.n, device=device)
            xi[:, self.offset_slice] = self.cfg["zero_offset"] * (2 * torch.rand_like(xi[:, self.offset_slice]) - 1)
            if not reuse_uni_context:
                xi[:, self.com_slice] = self.com_width * (2 * torch.rand_like(xi[:, self.com_slice]) - 1)
        else:
            xi[:, 0] = (lo + hi) / 2
        if reuse_uni_context or (self.cfg.get("per_world_randomization", False) and self.randomization_initialized):
            xi[:, 0] = self.xi[:, 0]
            xi[:, self.com_slice] = self.xi[:, self.com_slice]
        if self.payload_max:
            if self.randomization_initialized:
                xi[:, -2:] = self.xi[:, -2:]
            elif randomize:
                has_payload = torch.rand((self.n, 1), device=device) >= self.cfg["payload_p0"]
                xi[:, -2:] = torch.rand((self.n, 2), device=device) * self.payload_max * has_payload
        if self.gpu_initialized:
            # Keep the derived inertia constants valid for the whole run.
            xi[:, self.com_slice] = self.xi[:, self.com_slice]
        self.xi.copy_(torch.where(mask[:, None], xi, self.xi))
        self._commit(mask, state, self.xi)
        self.randomization_initialized = True
        self.f.copy_(torch.where(mask, frames, self.f))
        self.ep_step.masked_fill_(mask, 0)
        self.a_prev.masked_fill_(mask[:, None], 0)
        self.is_lie.copy_(torch.where(mask, lie, self.is_lie))
        if self.stubborn:
            self.bad_tracking.masked_fill_(mask, False)
        if self.getup_push is not None:
            self.schedule_getup_push(mask, randomize and (self.getup is None or self.getup_stage >= 2))
        if self.robustness and randomize:
            lo, hi = self.robustness["push_step_range"]
            step = torch.randint(lo, hi + 1, (self.n,), dtype=self.ep_step.dtype, device=device)
            chosen = (torch.rand(self.n, device=device) < self.robustness["push_probability"]) & ~lie
            self.push_step.copy_(torch.where(mask, torch.where(chosen, step, -1), self.push_step))
            if self.robustness.get("repeat_push_step_range"):
                self.episode_pushes.masked_fill_(mask, 0)
        if self.robustness:
            self.upright_streak.masked_fill_(mask, 0)
        self.reset_counts.add_(torch.stack((mask.sum(), (mask & lie).sum())))
        if self.reset_sampler is not None:
            self.reset_sampler.reset(frames, mask)

    def state(self):
        q = torch.nn.functional.normalize(self.qpos[..., 3:7], dim=-1)
        w = matvec(quat_to_mat(q), self.qvel[..., 3:6])
        return torch.cat((self.qpos[..., :3], q, self.qvel[..., :3], w,
                          self.qpos[..., self.qadr], self.qvel[..., self.vadr]), -1)

    @torch.no_grad()
    def add_root_velocity_xy(self, delta, pushed):
        self.qvel[:, :2].add_(delta)
        if self.device.type == "cpu":
            for i in pushed.nonzero().flatten().tolist():
                self.data[i].qvel[:2] = self.qvel[i, :2].numpy()

    def set_getup_iteration(self, iteration):
        stage = 1 + int(iteration >= self.getup["push_iteration"])
        if self.getup_stage < 2 <= stage:
            self.schedule_getup_push(torch.ones_like(self.is_lie))
        self.getup_stage = stage

    def schedule_getup_push(self, mask, enabled=True):
        if enabled:
            low, high = self.getup_push["interval_s"]
            delay = torch.empty_like(self.getup_push_time_left).uniform_(low, high)
        else:
            delay = torch.inf
        self.getup_push_time_left.copy_(torch.where(mask, delay, self.getup_push_time_left))

    @torch.no_grad()
    def apply_getup_push(self, ended):
        self.getup_push_time_left.sub_(self.cfg["ctrl_dt"])
        pushed = (self.getup_push_time_left < 1e-6) & ~ended
        self.schedule_getup_push(pushed)

        angle = torch.empty(self.n, device=self.device).uniform_(0, 2 * torch.pi)
        speed = torch.empty_like(angle).uniform_(*self.getup_push["speed_m_s"])
        down = (torch.rand_like(angle) < self.getup_push["down_probability"]) & pushed
        downward_speed = torch.empty_like(angle).uniform_(*self.getup_push["down_speed_m_s"])
        self.qvel[:, :2].add_(torch.stack((angle.cos(), angle.sin()), -1) * (speed * pushed)[:, None])
        self.qvel[:, 2].sub_(downward_speed * down)

        # MJLab's push uses world-frame angular velocity. MuJoCo stores it in the free joint's local frame.
        angular_limit = self.getup_push["angular_speed_rad_s"]
        angular_world = torch.zeros((self.n, 3), device=self.device)
        angular_world[:, :2].uniform_(-angular_limit, angular_limit)
        q = torch.nn.functional.normalize(self.qpos[:, 3:7], dim=-1)
        angular_local = matvec(quat_to_mat(q).transpose(-1, -2), angular_world)
        self.qvel[:, 3:6].add_(angular_local * pushed[:, None])
        self.getup_push_counts.add_(torch.stack((pushed.sum(), down.sum())))
        if self.device.type == "cpu":
            for i in pushed.nonzero().flatten().tolist():
                self.data[i].qvel[:6] = self.qvel[i, :6].numpy()
        return pushed

    @torch.no_grad()
    def apply_training_push(self, scale):
        # Inject before policy observation and replay's pre-step snapshot.
        if interval := self.robustness.get("repeat_push_step_range"):
            due = (self.push_step >= 0) & (self.ep_step >= self.push_step)
            upright = 1 - 2 * self.qpos[:, 4:6].square().sum(-1) > 0.85
            pushed = due & upright & ~self.bad_tracking
            self.episode_pushes.add_(pushed)
            delay = torch.randint(interval[0], interval[1] + 1, self.ep_step.shape,
                                  device=self.device, dtype=self.ep_step.dtype)
            next_step = torch.where(self.episode_pushes < self.robustness["max_pushes_per_episode"],
                                    self.ep_step + delay, -1)
            self.push_step.copy_(torch.where(pushed, next_step, self.push_step))
        else:
            pushed = self.ep_step == self.push_step
        angle = torch.rand(self.n, device=self.device) * (2 * torch.pi)
        low, high = self.robustness["push_speed_range"]
        speed = (low + (high - low) * torch.rand_like(angle)) * scale
        delta = torch.stack((angle.cos(), angle.sin()), -1) * (speed * pushed)[:, None]
        self.add_root_velocity_xy(delta, pushed)
        self.push_count.add_(pushed.sum())
        return pushed

    def _physics(self, target):
        if self.actuator_order is not None:
            target = target.index_select(-1, self.actuator_order)
        if self.cfg["backend"] == "mjwarp":
            command = self.ctrl if self.paper_dynamics is None else self.paper_dynamics.target
            command.copy_(target)
            with self._stream():
                if self.graph is None:
                    start = time.perf_counter()
                    # Preload the official kernels before capturing exactly four substeps.
                    self.mw.forward(self.wm, self.wd)
                    with torch.cuda.stream(self.torch_warp_stream), self.wp.ScopedCapture(stream=self.warp_stream) as cap:
                        for substep in range(self.substeps):
                            if self.paper_dynamics is not None:
                                self.paper_dynamics.set_delayed_control(self.ctrl, substep)
                            self.mw.step(self.wm, self.wd)
                            if self.check_warp_capacity:
                                torch.maximum(self.peak_constraints, self.constraints.max(), out=self.peak_constraints)
                                torch.maximum(self.peak_contacts, self.contacts.max(), out=self.peak_contacts)
                                torch.maximum(self.peak_collision_pairs, self.collision_pairs.max(),
                                              out=self.peak_collision_pairs)
                        if self.paper_dynamics is not None:
                            self.paper_dynamics.finish_control()
                    self.graph = cap.graph
                    self.sim_compile_seconds += time.perf_counter() - start
                self.wp.capture_launch(self.graph)
            if self.check_warp_capacity:
                within_capacity = ((self.peak_constraints <= self.wd.njmax) &
                                   (self.peak_contacts <= self.wd.naconmax) &
                                   (self.peak_collision_pairs <= self.wd.naconmax))
                torch._assert_async(within_capacity, f"{self.spec.id}: MJWarp capacity exceeded; increase njmax/nconmax")
        else:
            ctrl = target.numpy()
            for i, (model, d) in enumerate(zip(self.models, self.data, strict=True)):
                d.ctrl[:] = ctrl[i]
                mj.mj_step(model, d, nstep=self.substeps)
                self.qpos[i].copy_(torch.from_numpy(d.qpos))
                self.qvel[i].copy_(torch.from_numpy(d.qvel))

    @torch.no_grad()
    def step(self, native_action, auto_reset=True, *, reward_terms=False, recorded_action=None):
        a = native_action.clamp(-self.cfg["action_clip"], self.cfg["action_clip"])
        recorded = a if recorded_action is None else recorded_action.clamp(
            -self.cfg["action_clip"], self.cfg["action_clip"])
        s = self.state()
        a_prev, xi, f, ep = self.a_prev.clone(), self.xi.clone(), self.f.clone(), self.ep_step.clone()
        immune = self.getup_immune.clone() if self.getup is not None else None
        target = self.default + self.scale * a + xi[:, self.offset_slice]
        self._physics(target)
        s1 = self.state()  # snapshot BEFORE any reset
        finite = torch.isfinite(s1).all(-1)
        invalid = None
        if auto_reset and self.getup_push is not None:
            # MJLab's nan_detection ends only the numerically invalid world.
            invalid = ~(finite & torch.isfinite(self.qacc).all(-1) & torch.isfinite(self.qacc_ws).all(-1))
            self.getup_push_invalid_states.add_(invalid.sum())
            s1 = torch.where(invalid[:, None], s, s1)
        elif self.device.type == "cuda":
            torch._assert_async(finite.all(), f"{self.spec.id}: non-finite physical state")
        elif not finite.all():
            raise FloatingPointError("Non-finite physical state")
        end = self.motion.clip_end[self.motion.clip_id[f]]
        next_f = torch.minimum(f + 1, end)
        after = unflatten_state(s1)
        timed_out = ep + 1 >= self.cfg["max_episode_steps"]
        if self.stubborn:
            unstable = self.bad_tracking.clone()
            base_reward, error, bad = self.mdp.reward_and_error(after, next_f, recorded, a_prev)
            if self.paper_dynamics is not None:
                base_reward = base_reward - self.mdp.dt * self.paper_dynamics.contacts
            terminated = bad & (torch.rand_like(base_reward) < self.mdp.settings["termination_probability"])
            truncated = timed_out
            recovered = self.bad_tracking & ~bad
            self.stubborn_counts.add_(torch.stack((bad.sum(), terminated.sum(), recovered.sum())))
            self.bad_tracking.copy_(bad)
            reward = (base_reward, {"keypoint_error": error, "bad_tracking": bad}) if reward_terms else base_reward
        else:
            reward = self.mdp.reward(after, next_f, recorded, a_prev, terms=reward_terms)
            terminated = self.mdp.termination(after, next_f)
            truncated = (next_f >= end) | timed_out
        if immune is not None:
            terminated &= ~immune
        if invalid is not None:
            base_reward = reward[0] if reward_terms else reward
            base_reward.masked_fill_(invalid, 0.)
            terminated |= invalid
            truncated &= ~invalid
        self.ep_step.add_(1)
        self.f.copy_(next_f)
        self.a_prev.copy_(recorded)
        self.sim_steps += self.n
        if auto_reset:
            if self.robustness:
                upright = (self.is_lie & ~terminated & (after[0][:, 2] >= self.recovery_height)
                           & (after[1][:, 2, 2] > 0.85))
                new_streak = torch.where(upright, self.upright_streak + 1, 0)
                # Latch a success while the episode continues.
                hold = self.robustness["recovery_hold_steps"]
                self.upright_streak.copy_(torch.maximum(
                    new_streak.clamp_max(hold), torch.where(self.upright_streak >= hold, hold, 0)))
                ended = self.is_lie & (terminated | truncated)
                self.recovery_counts.add_(torch.stack((ended.sum(), (ended & (self.upright_streak >= hold)).sum())))
            ended = terminated | truncated
            cut = torch.zeros_like(ended) if immune is not None else None
            if self.getup_push is not None:
                if invalid.any():
                    ids = invalid.nonzero().flatten()
                    fields = {name: value[ids] for name, value in (
                        ("qpos", self.qpos), ("qvel", self.qvel), ("qacc", self.qacc),
                        ("qacc_warmstart", self.qacc_ws))}
                    defects = {name: dict(nan=int(value.isnan().sum()), inf=int(value.isinf().sum()))
                               for name, value in fields.items()}
                    print(f"{self.spec.id}: numerical reset | worlds={ids.tolist()} | "
                          f"control_step={self.sim_steps // self.n} | episode_steps={ep[ids].tolist()} | "
                          f"reference_frames={f[ids].tolist()} | {defects}", flush=True)
                    with self._stream():
                        self.mw.reset_data(self.wm, self.wd, reset=self.wp.from_torch(invalid))
                if self.getup is None or self.getup_stage >= 2:
                    pushed = self.apply_getup_push(ended)
                    if self.getup is not None:
                        cut = pushed
                        self.getup_pushed |= pushed
            if self.reset_sampler is not None:
                feedback = error if self.stubborn else reward[0] if reward_terms else reward
                if immune is not None:
                    discard = immune | self.getup_pushed | invalid
                    self.reset_sampler.observe(f, ep, feedback, terminated, truncated, self.is_lie, discard=discard)
                elif invalid is not None:
                    self.reset_sampler.observe(f, ep, feedback, terminated, truncated, self.is_lie, discard=invalid)
                else:
                    self.reset_sampler.observe(f, ep, feedback, terminated, truncated, self.is_lie)
            self.reset(ended)
        row = dict(s=s, s1=s1, a=a, a_prev=a_prev, xi=xi, f=f, ep_step=ep,
                   terminated=terminated, truncated=truncated)
        if self.stubborn:
            row["unstable"] = unstable
        if immune is not None and auto_reset:
            row.update(immune=immune, cut=cut, invalid=invalid)
        if reward_terms:
            row["r"], row["reward_terms"] = reward
        else:
            row["r"] = reward
        return row
