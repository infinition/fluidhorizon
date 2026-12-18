"""Interactive replay and headless MP4 export from the same command trace."""

import argparse
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .collect import waypoint
from .cube import Cube, script
from .env import Arm
from .i18n import strings, tr


def scene(task, size, limit):
    return (Cube if task in Cube.tasks else Arm)(task, limit=limit, size=size)


def reference(env, seed):
    env.reset(seed=seed)
    commands = (
        script(env)
        if isinstance(env, Cube)
        else (waypoint(env, t) for t in range(env.limit))
    )
    result = []
    for a in commands:
        result.append(a.copy())
        _, _, done, stop, _ = env.step(a)
        if done or stop:
            break
    return np.array(result)


def play(env, seed, label, actions, speed, once, factory=None):
    from threading import Event

    import mujoco.viewer as viewer

    paused, rewind, single = Event(), Event(), Event()

    def key(k):
        if k == 32:
            paused.clear() if paused.is_set() else paused.set()
        if k == 82:
            rewind.set()
        if k == 262:
            paused.set()
            single.set()

    obs, _ = env.reset(seed=seed)
    policy = factory() if factory else None
    finished = False
    print(tr("viewer"))
    with viewer.launch_passive(
        env.model, env.data, key_callback=key, show_left_ui=False, show_right_ui=False
    ) as v:
        v.opt.geomgroup[3] = 0
        v.cam.lookat[:] = [0.18, 0, 0.115]
        v.cam.distance = 0.74
        v.cam.elevation = -27
        v.cam.azimuth = 142
        i = 0
        while v.is_running():
            start = time.monotonic()
            if rewind.is_set() or finished:
                if once and finished:
                    break
                with v.lock():
                    obs, _ = env.reset(seed=seed)
                policy = factory() if factory else None
                finished = False
                rewind.clear()
                i = 0
            if not paused.is_set() or single.is_set():
                single.clear()
                if policy and i % 5 == 0:
                    actions[i : i + 5] = policy(obs)
                with v.lock():
                    obs, _, done, _, info = env.step(actions[i])
                finished = done or i + 1 == len(actions)
                i += 1
                status = f"{tr('step')} {i}/{len(actions)}    {tr('distance')} {info['distance'] * 1000:.0f} mm"
                if finished:
                    status += "    " + tr("success" if info["success"] else "failure")
                v.set_texts(
                    (
                        None,
                        None,
                        f"{tr(env.task)}   /   {label}\n{status}\n{tr('keys')}",
                        "",
                    )
                )
            v.sync()
            delay = 0.04 / speed if not finished else (0.04 if once else 1.2)
            time.sleep(max(0, delay - (time.monotonic() - start)))


def video(env, seed, label, actions, path, speed):
    obs, info = env.reset(seed=seed)
    fonts = [
        ImageFont.truetype(
            "/System/Library/Fonts/Supplemental/Arial" + suffix + ".ttf", size
        )
        for suffix, size in [(" Bold", 31), ("", 19), (" Bold", 20)]
    ]
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1080x768",
        "-r",
        str(25 * speed),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for i in range(len(actions) + 1):
            if i:
                obs, _, _, _, info = env.step(actions[i - 1])
            page = Image.new("RGB", (1080, 768), "#0d1924")
            page.paste(Image.fromarray(obs["rgb"]), (0, 0))
            draw = ImageDraw.Draw(page)

            def line(y, s, k=1, color="#cfdae2"):
                draw.text((794, y), s, font=fonts[k], fill=color)

            line(34, "SO-101    /    MuJoCo", 2, "#5de3c2")
            line(78, tr(env.task), 0, "white")
            line(124, label)
            line(190, tr("goal"), 2)
            page.paste(Image.fromarray(obs["goal"]).resize((258, 258)), (794, 224))
            line(515, f"{tr('distance')}    {info['distance'] * 1000:.0f} mm")
            if "height" in info:
                line(548, f"{tr('height')}    {info['height'] * 1000:.0f} mm")
            line(610, f"{tr('step')}    {i} / {len(actions)}", 2)
            draw.rectangle((794, 650, 1052, 656), fill="#263b4e")
            draw.rectangle(
                (794, 650, 794 + 258 * i / len(actions), 656), fill="#5de3c2"
            )
            if i == len(actions) or info["success"]:
                line(
                    684,
                    tr("success" if info["success"] else "failure"),
                    0,
                    "#5de3c2" if info["success"] else "#ff7885",
                )
            proc.stdin.write(
                page.tobytes()
                * (18 if info["success"] or i in (0, len(actions)) else 1)
            )
            if info["success"]:
                break
        proc.stdin.close()
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, cmd)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=Arm.tasks + Cube.tasks, default="place")
    p.add_argument("--seed", type=int, default=42)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--trace", type=Path)
    group.add_argument("--live", type=Path)
    p.add_argument(
        "--mode",
        default="short",
        choices=["short", "flat", "fixed", "split", "adaptive", "randomsplit"],
    )
    p.add_argument("--video", type=Path)
    p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--once", action="store_true")
    p.add_argument("--hold", type=int, default=0)
    args = p.parse_args()
    task, seed, label = args.task, args.seed, tr("scripted")
    factory = None
    if args.live:
        from .control import CEM
        from .train import load

        if args.video:
            raise ValueError(args.video)
        model, meta = load(args.live)
        label = f"{meta['kind']} / {args.mode}"
        actions = np.zeros((180 if task in Cube.tasks else 60, 6), dtype="f")

        def factory():
            return CEM(model, args.mode, rounds=2, seed=seed)

    if args.trace:
        with np.load(args.trace) as f:
            task, seed, label, actions = (
                str(f["task"]),
                int(f["seed"]),
                str(f["label"]),
                f["a"],
            )
        if args.hold:
            actions = np.pad(actions, ((0, args.hold), (0, 0)))
    label = strings.get(label, label)
    env = scene(task, 768 if args.video else 64, 200)
    try:
        if not args.video and not args.live:
            # Interactive viewer renders directly. Avoid a second OpenGL context.
            def placeholder(*_):
                return np.empty((64, 64, 3), dtype=np.uint8)

            env.render = placeholder
        if not args.trace and not args.live:
            actions = reference(env, seed)
        if args.video:
            video(env, seed, label, actions, args.video, args.speed)
        else:
            play(env, seed, label, actions, args.speed, args.once, factory)
    finally:
        env.close()


if __name__ == "__main__":
    main()
