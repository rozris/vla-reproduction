"""Matched physical quantities at a reached boundary (predicted minus actual)."""

import numpy as np


def quat_degrees(a, b):
    return float(
        np.degrees(
            2
            * np.arccos(np.clip(abs(np.dot(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b)), 0, 1))
        )
    )


def metrics(pred, true, ps, ts):
    out = {}
    xyz = (pred["robot0_eef_pos"] - true["robot0_eef_pos"]) * 1000
    out.update(
        eef_xyz_mm=xyz.tolist(),
        eef_l2_mm=float(np.linalg.norm(xyz)),
        eef_angle_deg=quat_degrees(pred["robot0_eef_quat"], true["robot0_eef_quat"]),
        gripper_error=(pred["robot0_gripper_qpos"] - true["robot0_gripper_qpos"]).tolist(),
    )
    for cam in ("agentview_image", "robot0_eye_in_hand_image"):
        diff = pred[cam].astype(float) - true[cam]
        out[cam] = dict(
            mae_255=float(np.abs(diff).mean()),
            rmse_255=float(np.sqrt(np.mean(diff**2))),
            changed_fraction=float(np.any(diff != 0, axis=2).mean()),
        )
    out["objects"] = {}
    for k, v in ps.items():
        if k.startswith("telemetry/objects/"):
            out["objects"][k.split("/")[-1]] = dict(
                l2_mm=float(np.linalg.norm(v[:3] - ts[k][:3]) * 1000),
                orientation_deg=quat_degrees(v[3:], ts[k][3:]),
            )
    for k in ("qpos", "qvel"):
        if "telemetry/" + k in ps:
            out[k + "_difference"] = (ps["telemetry/" + k] - ts["telemetry/" + k]).tolist()
    return out
