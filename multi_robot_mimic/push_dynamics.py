"""Stubborn Appendix VI-B dynamics on Roban's native MJWarp model."""
import numpy as np
import torch
import warp as wp
from mujoco_warp._src.types import vec5


@wp.kernel
def set_floor_friction(
    plane: int,
    slip_squared: float,
    coefficients: wp.array(dtype=wp.vec2),
    geom_bodies: wp.array(dtype=int),
    root_bodies: wp.array(dtype=int),
    centers: wp.array2d(dtype=wp.vec3),
    body_velocity: wp.array2d(dtype=wp.spatial_vector),
    ncontact: wp.array(dtype=int),
    geom_pair: wp.array(dtype=wp.vec2i),
    world_id: wp.array(dtype=int),
    points: wp.array(dtype=wp.vec3),
    friction: wp.array(dtype=vec5),
):
    i = wp.tid()
    if i >= ncontact[0]:
        return
    a, b = geom_pair[i][0], geom_pair[i][1]
    if a != plane and b != plane:
        return
    other = b if a == plane else a
    if other < 0:
        return
    world = world_id[i]
    body = geom_bodies[other]
    twist = body_velocity[world, body]
    offset = points[i] - centers[world, root_bodies[body]]
    velocity = wp.spatial_bottom(twist) + wp.cross(wp.spatial_top(twist), offset)
    mu = coefficients[world]
    tangent_speed_squared = velocity[0] * velocity[0] + velocity[1] * velocity[1]
    sliding = mu[1] if tangent_speed_squared > slip_squared else mu[0]
    value = friction[i]
    value[0] = sliding
    value[1] = sliding
    friction[i] = value


@wp.kernel
def count_undesired_contacts(
    plane: int,
    force_threshold_squared: float,
    exempt: wp.array(dtype=bool),
    geom_pair: wp.array(dtype=wp.vec2i),
    world_id: wp.array(dtype=int),
    ncontact: wp.array(dtype=int),
    forces: wp.array(dtype=wp.spatial_vector),
    counts: wp.array(dtype=int),
):
    i = wp.tid()
    if i >= ncontact[0]:
        return
    a, b = geom_pair[i][0], geom_pair[i][1]
    if a < 0 or b < 0:
        return
    if (a == plane and exempt[b]) or (b == plane and exempt[a]):
        return
    force = wp.spatial_top(forces[i])
    if wp.dot(force, force) > force_threshold_squared:
        wp.atomic_add(counts, world_id[i], 1)


class StubbornDynamics:
    model_fields = ("body_mass", "body_inertia", "body_subtreemass", "dof_armature", "actuator_gainprm")

    def __init__(self, env, cfg):
        self.mw, self.model, self.data = env.mw, env.wm, env.wd
        self.plane = env.spec.plane
        self.slip_squared = cfg["slip_threshold_m_s"] ** 2
        self.force_threshold_squared = cfg["contact_force_threshold_n"] ** 2
        device = env.device
        model = env.model

        def uniform(key, *shape):
            lo, hi = cfg[key]
            return lo + (hi - lo) * torch.rand(shape, device=device)

        def nominal(name):
            return torch.as_tensor(getattr(model, name), device=device, dtype=torch.float32)

        def set_scaled(name, scale):
            wp.to_torch(getattr(self.model, name)).copy_(nominal(name) * scale)

        mass = nominal("body_mass")
        factors = uniform("link_mass_scale", env.n, model.nbody)
        factors[:, env.root] = (mass[env.root] + uniform("base_mass_kg", env.n)) / mass[env.root]
        set_scaled("body_mass", factors)
        set_scaled("body_inertia", factors[..., None])
        self.com_offset = uniform("base_com_m", env.n, 3)
        env.com[:, env.root].copy_(env.base_com + self.com_offset)
        set_scaled("dof_armature", uniform("armature_scale", env.n, model.nv))
        gain = uniform("pd_scale", env.n, model.nu, 1)
        set_scaled("actuator_gainprm", gain)
        set_scaled("actuator_biasprm", gain)

        # Use the same quantile for the two ranges to keep kinetic friction below static.
        quantile = torch.rand(env.n, device=device)
        ranges = (cfg["static_friction"], cfg["dynamic_friction"])
        friction = torch.stack([low + (high - low) * quantile for low, high in ranges], dim=-1)
        self.friction = wp.from_torch(friction, dtype=wp.vec2)
        self.model.callback.contactfilter = self.update_friction

        exempt = np.isin(model.geom_bodyid, [model.body(name).id for name in env.spec.style_bodies[1:]])
        for hand in env.spec.style_bodies[1:3]:
            # Roban's distal support sphere is attached to the parent of the hand mesh.
            parent = model.body_parentid[model.body(hand).id]
            spheres = np.flatnonzero((model.geom_bodyid == parent) & (model.geom_type == 2)
                                     & ((model.geom_contype != 0) | (model.geom_conaffinity != 0)))
            if spheres.size:
                exempt[spheres[np.linalg.norm(model.geom_pos[spheres], axis=1).argmax()]] = True
        self.exempt = wp.array(exempt, dtype=bool, device=str(device))
        self.contact_ids = wp.from_torch(torch.arange(self.data.naconmax, dtype=torch.int32, device=device))
        self.forces = wp.empty(self.data.naconmax, dtype=wp.spatial_vector, device=str(device))
        self.counts = wp.zeros(env.n, dtype=int, device=str(device))
        self.contacts = wp.to_torch(self.counts)

        delay_min, delay_max = cfg["action_delay_s"]
        first = round(delay_min / env.cfg["sim_dt"])
        last = round(delay_max / env.cfg["sim_dt"])
        self.delay = torch.randint(first, last + 1, (env.n, 1), device=device)
        self.default_command = env.default.expand(env.n, -1)
        self.previous_command = self.default_command.clone()
        self.target = self.previous_command.clone()

    def update_friction(self, model, data):
        self.mw.com_vel(model, data)
        contact = data.contact
        wp.launch(set_floor_friction, dim=data.naconmax,
                  inputs=[self.plane, self.slip_squared, self.friction, model.geom_bodyid, model.body_rootid,
                          data.subtree_com, data.cvel, data.nacon, contact.geom, contact.worldid, contact.pos],
                  outputs=[contact.friction], device=contact.pos.device)

    def set_delayed_control(self, ctrl, substep):
        torch.where(substep < self.delay, self.previous_command, self.target, out=ctrl)

    def finish_control(self):
        self.previous_command.copy_(self.target)
        self.mw.contact_force(self.model, self.data, self.contact_ids, False, self.forces)
        self.counts.zero_()
        contact = self.data.contact
        wp.launch(count_undesired_contacts, dim=self.data.naconmax,
                  inputs=[self.plane, self.force_threshold_squared, self.exempt, contact.geom, contact.worldid,
                          self.data.nacon, self.forces],
                  outputs=[self.counts], device=contact.pos.device)

    def reset(self, mask):
        self.previous_command.copy_(torch.where(mask[:, None], self.default_command, self.previous_command))
