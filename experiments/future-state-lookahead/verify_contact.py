"""Branch at a measured finger/bowl contact and replay recorded canonical commands."""

import argparse, json
from pathlib import Path
import numpy as np
import mujoco
from shadow import new_world, synchronize, state, digest, rng, isolated_rng
from libero.libero import benchmark


def finger_bowl(w):
    pairs = []
    for contact in w.data.contact:
        names = [
            mujoco.mj_id2name(w.model, mujoco.mjtObj.mjOBJ_GEOM, int(i)) or ""
            for i in (contact.geom1, contact.geom2)
        ]
        if any("gripper" in n for n in names) and any("akita_black_bowl_1" in n for n in names):
            pairs.append(names)
    return pairs


def verify(output):
    suite = benchmark.get_benchmark_dict()["libero_spatial"]()
    task = suite.get_task(0)
    initial = suite.get_task_init_states(0)[0]
    main = new_world(task, initial)
    branch = None
    try:
        history = []
        for n in range(180):
            obs = main.telemetry()
            bowl = np.array(obs["objects"]["akita_black_bowl_1"][:3])
            goal = bowl + np.array([0.0, 0.0, 0.12 if n < 35 else 0.0])
            cmd = np.r_[
                np.clip((goal - obs["eef"]) * 18, -1, 1), 0.0, 0.0, 0.0, 1.0 if n > 65 else -1.0
            ]
            if main.step(cmd):
                raise ValueError("fixture terminated before contact")
            history.append(cmd.copy())
            pairs = finger_bowl(main)
            if pairs:
                break
        else:
            raise ValueError("no measured finger/bowl contact")
        with isolated_rng(rng()):
            branch = new_world(task, initial)
        synchronize(main, branch)
        # Compare before/after each contact step, including both cameras.
        checks = []
        for i in range(4):
            action = np.array([0.05, -0.04, -0.10, 0.03, -0.05, 0.02, 1.0])
            pred = branch.step(action.copy())
            done = main.step(action.copy())
            if (
                pred != done
                or digest(state(main)) != digest(state(branch))
                or digest(main.capture()) != digest(branch.capture())
            ):
                raise ValueError("contact branch mismatch")
            checks.append(
                dict(action=action.tolist(), contacts=finger_bowl(main), digest=digest(state(main)))
            )
            if done:
                break
        output.write_text(
            json.dumps(
                dict(
                    task=0,
                    trial=0,
                    history=[x.tolist() for x in history],
                    source_contacts=pairs,
                    boundaries=checks,
                ),
                indent=2,
            )
        )
    finally:
        if branch:
            branch.env.close()
        main.env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    a = p.parse_args()
    if a.output.exists():
        p.error("output exists")
    verify(a.output)
