"""Render one or three EMA policy rollouts on a SEED training clip."""
import argparse
import math
from pathlib import Path

import imageio.v2 as imageio
import mujoco as mj
import numpy as np
import torch

from .config import project_path
from .evaluate import episode_env, observations
from .inference import models_from_checkpoint
from .seed import SeedLibrary, SeedShards, read_manifest
from .task import RobotMDP


DEFAULT_CHECKPOINT = "runs/seed_3robots_4096_40k/checkpoint.pt"
DEFAULT_CLIP = "main/230906/walk_ff_loop_270_R_fast_002__A448"
ROBOT_NAMES = {"g1": "G1", "roban": "Roban", "t800": "T800", "h2": "H2", "gr3": "GR3"}


def robot_label(robot_id):
    return ROBOT_NAMES.get(robot_id, robot_id.upper())


def load_render_motion(dataset, specs, clip):
    if not dataset.get("packed_index"):
        return {row["robot_id"]: (row, None)
                for row in read_manifest(project_path(dataset["manifest"]))
                if row["source_clip_id"] == clip and row["split"] == "train"
                and row.get("source_variant", "original") == "original"}
    shards = SeedShards(project_path(dataset["packed_index"]), [spec.id for spec in specs])
    motions = {}
    for spec in specs:
        for shard in range(len(shards.names)):
            rows, values = shards.read(shard, spec)
            start = 0
            for row in rows:
                end = start + row["length_50hz"]
                if row["source_clip_id"] == clip and row.get("source_variant", "original") == "original":
                    motions[spec.id] = (row, values[start:end].copy())
                    break
                start = end
            if spec.id in motions:
                break
    return motions


def rollout(spec, entry, slots, morph, policy, cfg, robot, *, packed=None, continue_after_termination=False):
    cache_dtype = "float32" if packed is not None else cfg["dataset"]["cache_dtype"]
    lib = SeedLibrary(spec, [entry], "cpu", cache_dtype, packed=packed)
    mdp = RobotMDP.from_training(spec, lib, "cpu", cfg["training"])
    env, _ = episode_env(spec, lib, mdp, lib.clip_start, cfg, full_motion=True)
    history = None
    h, g = (cfg["training"][key] for key in ("history_frames", "goal_frames"))
    planned = int(lib.clip_len[0]) - 1
    qpos = [env.qpos[0].numpy().copy()]
    score = 0.0
    first_termination = None
    for frame in range(1, planned + 1):
        history, goal = observations(env, mdp, history, h, g)
        action = slots.unpack(policy(slots.observation(history), slots.actor_goal(goal),
                                     morph[None], slots.mask[None], robot))
        step = env.step(action, auto_reset=False)
        qpos.append(env.qpos[0].numpy().copy())
        if first_termination is None:
            score += float(step["r"][0])
            if step["terminated"][0]:
                first_termination = frame
        if (first_termination is not None and not continue_after_termination) or step["truncated"][0]:
            break
    reference = lib.packed_state(torch.arange(lib.num_frames)).numpy()
    reference_qpos = np.broadcast_to(spec.model.qpos0, (len(reference), spec.model.nq)).copy()
    reference_qpos[:, :7] = reference[:, :7]
    reference_qpos[:, spec.q_addr] = reference[:, 13:13 + spec.J]
    return np.array(qpos, dtype=np.float64), reference_qpos, first_termination, score / (planned * mdp.max_step_reward)


def place_in_lane(qpos, reference_xy, lane_y):
    """Rotate the native track to +X and keep its displacement in metres."""
    delta = reference_xy[-1] - reference_xy[0]
    yaw = -math.atan2(delta[1], delta[0]) if np.linalg.norm(delta) > 1e-3 else 0.0
    c, s = math.cos(yaw), math.sin(yaw)
    qpos[:, :2] = (qpos[:, :2] - qpos[0, :2]) @ np.array([[c, s], [-s, c]]) + [0.0, lane_y]
    rotation = np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
    for pose in qpos:
        mj.mju_mulQuat(pose[3:7], rotation, pose[3:7].copy())


def make_scene(specs):
    scene = mj.MjSpec.from_string("""
        <mujoco model="three_robot_tracking">
          <option timestep=".005" integrator="implicitfast"/>
          <visual>
            <global offwidth="1280" offheight="720"/>
            <headlight ambient=".4 .4 .4" diffuse=".7 .7 .7"/>
          </visual>
          <asset>
            <texture name="floor_tex" type="2d" builtin="checker" width="256" height="256"
                     rgb1=".38 .42 .46" rgb2=".47 .51 .55" mark="edge" markrgb=".33 .37 .41"/>
            <material name="floor_mat" texture="floor_tex" texrepeat="1 1" texuniform="true"/>
          </asset>
          <worldbody><geom type="plane" size="0 0 .1" material="floor_mat" group="4"/></worldbody>
        </mujoco>
    """)
    scene.copy_during_attach = True
    for spec in specs:
        child = mj.MjSpec.from_file(str(project_path(spec.xml)))
        for element in [*child.worldbody.geoms, *child.actuators, *child.keys]:
            child.delete(element)
        child.option.timestep = scene.option.timestep
        child.option.integrator = scene.option.integrator
        child.option.tolerance = scene.option.tolerance
        scene.attach(child, prefix=f"{spec.id}_", frame=scene.worldbody.add_frame())
    model = scene.compile()
    columns = []
    for spec in specs:
        prefix = f"{spec.id}_"
        root_joint = model.body(prefix + spec.root_body).jntadr[0]
        root_addr = int(model.jnt_qposadr[root_joint])
        columns.append(np.array([*range(root_addr, root_addr + 7),
                                 *(int(model.joint(prefix + joint).qposadr[0]) for joint in spec.joint_names)]))
    return model, columns


def draw_label(scene, text, pos):
    label = scene.geoms[scene.ngeom]
    mj.mjv_initGeom(label, mj.mjtGeom.mjGEOM_LABEL, np.zeros(3), pos, np.eye(3).ravel(),
                    np.array([1, 1, 1, 1], dtype=np.float32))
    label.label = text
    scene.ngeom += 1


def render_video(specs, tracks, planned, output):
    model, columns = make_scene(specs)
    data = mj.MjData(model)
    camera = mj.MjvCamera()
    camera.azimuth, camera.elevation = 125, -25
    options = mj.MjvOption()
    options.geomgroup[:] = [0, 1, 1, 0, 1, 0]
    output.parent.mkdir(parents=True, exist_ok=True)
    with mj.Renderer(model, height=720, width=1280) as renderer, imageio.get_writer(
            output, fps=25, codec="libx264", quality=8, macro_block_size=None,
            ffmpeg_params=["-pix_fmt", "yuv420p", "-movflags", "+faststart"]) as writer:
        for frame in range(0, planned + 1, 2):  # 50 Hz simulation, 25 fps video.
            roots = []
            for indices, (qpos, _) in zip(columns, tracks, strict=True):
                pose = qpos[min(frame, len(qpos) - 1)]
                data.qpos[indices] = pose
                roots.append(pose[:3])
            roots = np.stack(roots)
            mj.mj_kinematics(model, data)
            if len(specs) == 1:
                camera.lookat[:] = [*roots[0, :2], max(0.65, roots[0, 2] * 0.8)]
                camera.distance = 3.8
            else:
                camera.lookat[:] = [*roots[:, :2].mean(0), 0.85]
                camera.distance = max(6.2, 1.45 * (1.3 + float(np.ptp(roots[:, :2], axis=0).max())))
            renderer.update_scene(data, camera=camera, scene_option=options)
            for spec, root, (qpos, first_termination) in zip(specs, roots, tracks, strict=True):
                name = robot_label(spec.id)
                if first_termination is not None and frame >= first_termination:
                    name += f" | tracking lost {first_termination / 50:.2f}s"
                draw_label(renderer.scene, name, np.array([root[0], root[1], max(1.65, root[2] + 0.85)]))
            writer.append_data(renderer.render())


def render_comparison(spec, reference, rollout_track, iteration, clip, output):
    from PIL import Image, ImageDraw, ImageFont

    model, (columns,) = make_scene([spec])
    floor = model.material("floor_mat").id
    model.mat_texid[floor] = -1
    model.mat_rgba[floor] = (0.075, 0.08, 0.085, 1.)
    model.vis.headlight.ambient[:] = (0.28, 0.28, 0.28)
    model.vis.headlight.diffuse[:] = (0.55, 0.55, 0.55)
    data = mj.MjData(model)
    chest = model.body(f"{spec.id}_{spec.style_bodies[0]}").id
    camera = mj.MjvCamera()
    camera.azimuth, camera.elevation = 120, -13
    options = mj.MjvOption()
    options.geomgroup[:] = [0, 1, 1, 0, 1, 0]
    rollout, first_termination = rollout_track
    output.parent.mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype("DejaVuSans.ttf", size=28)
    with mj.Renderer(model, height=624, width=960) as renderer, imageio.get_writer(
            output, fps=50, codec="libx264", quality=8, macro_block_size=None,
            ffmpeg_params=["-pix_fmt", "yuv420p", "-movflags", "+faststart"]) as writer:
        for frame in range(len(reference)):
            target, actual = reference[frame], rollout[min(frame, len(rollout) - 1)]
            center = (target[:3] + actual[:3]) * 0.5
            camera.lookat[:] = [*center[:2], max(0.72, center[2] * 0.86)]
            camera.distance = max(2.8, 2.4 + np.linalg.norm(target[:2] - actual[:2]))
            images, heights = [], []
            for pose in (target, actual):
                data.qpos[columns] = pose
                mj.mj_kinematics(model, data)
                renderer.update_scene(data, camera=camera, scene_option=options)
                images.append(renderer.render())
                heights.append(data.xpos[chest, 2])
            lost = first_termination is not None and frame >= first_termination
            status = f"tracking lost at {first_termination / 50:.2f} s" if lost else "tracking"
            header = Image.new("RGB", (1920, 96), (24, 33, 44))
            draw = ImageDraw.Draw(header)
            for x, top_line, bottom_line in (
                    (16, f"REFERENCE  |  {clip}",
                     f"frame {frame}   t={frame / 50:.2f} s   reference chest z={heights[0]:.3f} m"),
                    (976, f"POLICY  |  {robot_label(spec.id)}  |  {iteration:,} training iterations",
                     f"chest z={heights[1]:.3f} m   {status}")):
                draw.text((x, 6), top_line, font=font, fill=(240, 244, 249))
                draw.text((x, 49), bottom_line, font=font, fill=(201, 211, 225))
            writer.append_data(np.concatenate((np.asarray(header), np.concatenate(images, axis=1)), axis=0))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path(DEFAULT_CHECKPOINT))
    parser.add_argument("--clip", default=DEFAULT_CLIP, help="Source clip ID from the checkpoint's train split")
    parser.add_argument("--robot", help="Render only this robot from the shared checkpoint")
    parser.add_argument("--compare-reference", action="store_true", help="Put SEED to the left of a single robot rollout")
    parser.add_argument("--continue-after-termination", action="store_true", help="Show what happens after tracking loss")
    parser.add_argument("--output", type=Path, help="Output MP4 path")
    args = parser.parse_args()
    if args.compare_reference and args.robot is None:
        parser.error("Use --robot to select which reference to compare")
    suffix = args.robot or "three_robots"
    if args.compare_reference:
        suffix += "_comparison"
    output = args.output or args.checkpoint.parent / "renders" / f"{Path(args.clip).name}_{suffix}.mp4"
    if output.suffix.lower() != ".mp4":
        parser.error("--output must be an MP4 path")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    _, specs, maps, morphs, policy, _ = models_from_checkpoint(state, include_world=False)
    robot_indices = [i for i, spec in enumerate(specs) if args.robot is None or spec.id == args.robot]
    if not robot_indices:
        parser.error(f"Checkpoint has no {args.robot} policy input")
    if args.robot is None and len(specs) != 3:
        parser.error("Use --robot to select one robot from checkpoints with != 3 robots")
    selected = [specs[i] for i in robot_indices]
    cfg = dict(state["config"])
    motions = load_render_motion(cfg["dataset"], selected, args.clip)
    if any(spec.id not in motions for spec in selected):
        parser.error(f"{args.clip!r} is not in the original training split for every selected robot")
    if cfg["dataset"].get("packed_index"):
        cfg["sim"] = dict(cfg["sim"], friction=(1., 1.), floor_friction=1.0)
    lengths = {motions[spec.id][0]["length_50hz"] for spec in selected}
    if len(lengths) != 1:
        parser.error("The robots' training clips have different lengths")
    planned = lengths.pop() - 1
    tracks = []
    print(f"EMA checkpoint {state['iteration']} | training clip {args.clip} | {planned / 50:.2f}s", flush=True)
    for lane, i in enumerate(robot_indices):
        spec, slots, morph = specs[i], maps[i], morphs[i]
        entry, packed = motions[spec.id]
        qpos, reference_qpos, first_termination, score = rollout(
            spec, entry, slots, morph, policy, cfg, i, packed=packed,
            continue_after_termination=args.continue_after_termination)
        reference_xy = reference_qpos[:, :2].copy()
        place_in_lane(qpos, reference_xy, (lane - (len(selected) - 1) / 2) * 1.45)
        tracks.append((qpos, first_termination))
        print(f"{robot_label(spec.id)} | {len(qpos) - 1}/{planned} steps | return {score:.4f}", flush=True)
        if first_termination is not None:
            print(f"Tracking threshold reached at {first_termination / 50:.2f}s", flush=True)
    if args.compare_reference:
        place_in_lane(reference_qpos, reference_xy, 0.)
        render_comparison(selected[0], reference_qpos, tracks[0], state["iteration"], args.clip, output)
    else:
        render_video(selected, tracks, planned, output)
    print(f"Saved {output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
