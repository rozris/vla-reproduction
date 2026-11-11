"""Offline consistency audit of one virtual_event benchmark run.

Run: python -m beyond_eval.verify_virtual_timing beyond_eval/results/<run_dir>
Exit code 1 if CSV timestamps/causality fail. This checks internal invariants,
NOT equivalence to the unpublished Beyond LLM simulator implementation.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path


def read_csv(file: Path) -> list[dict]:
    if not file.is_file():
        raise FileNotFoundError(
            f'{file} is missing. The benchmark likely terminated before writing '
            'its first completed episode. Fix the benchmark error and rerun '
            'before invoking verify_virtual_timing.')
    with file.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def value(row: dict, name: str) -> float:
    return float(row[name])


def check(directory: Path) -> dict:
    cfg = json.loads((directory / 'configuration.json').read_text(encoding='utf-8'))
    if cfg.get('timeline') != 'virtual_event':
        raise ValueError('Expected virtual_event experiment, not ' + str(cfg.get('timeline')))
    episodes = read_csv(directory / 'episodes.csv')
    predictions = read_csv(directory / 'inference_requests.csv')
    actions = read_csv(directory / 'action_trace.csv')
    if not episodes or not predictions or not actions:
        raise ValueError('Missing episode/inference/action CSV records')
    issues = []
    stats = {'episodes':len(episodes),'inference_requests':len(predictions), 'actions':len(actions)}
    by_request = defaultdict(dict)
    by_action = defaultdict(list)
    by_episode = {}
    for episode in episodes:
        key = (episode['task_id'], episode['trial'])
        if key in by_episode:
            issues.append(f'{key}: duplicate episode')
        by_episode[key] = episode
        if episode.get('timeline') != 'virtual_event':
            issues.append(f'{key}: wrong episode timeline')
        dt = value(episode,'physics_step_ms') / 1000
        duration = value(episode,'physics_steps') * dt
        if abs(value(episode,'virtual_episode_sec') - duration) > 1e-7:
            issues.append(f'{key}: virtual episode time != physics_steps*dt')
        if abs(value(episode,'simulation_sec') - duration) > 1e-7:
            issues.append(f'{key}: simulation seconds inconsistent')
        success = episode['success'].lower() in ('true','1')
        reason = episode.get('termination_reason', '')
        if reason:
            if reason not in ('task_success', 'control_budget', 'env_budget', 'environment_horizon'):
                issues.append(f'{key}: unknown termination reason {reason}')
            if success != (reason == 'task_success'):
                issues.append(f'{key}: success and termination reason disagree')
            if (episode.get('truncated_by_env_horizon', 'false').strip().lower() == 'true') != (reason == 'environment_horizon'):
                issues.append(f'{key}: horizon truncation flag disagrees with termination reason')
            original = episode.get('env_horizon_original', '')
            effective = episode.get('env_horizon_effective', '')
            if original and effective and float(effective) < float(original):
                issues.append(f'{key}: horizon must not shrink')
        if success and abs(value(episode,'virtual_task_sec') - duration) > 1e-7:
            issues.append(f'{key}: successful episode task time mismatch')
        if not success and episode.get('virtual_task_sec','').strip():
            issues.append(f'{key}: unsuccessful episode must not report task completion time')
        if not 0 <= value(episode,'virtual_stall_sec') <= duration + 1e-7:
            issues.append(f'{key}: invalid virtual stall duration')
        if not 0 <= value(episode,'virtual_inference_overlap_sec') <= duration + 1e-7:
            issues.append(f'{key}: invalid virtual inference overlap duration')
        if value(episode,'host_wall_sec') <= 0 or value(episode,'physics_compute_wall_sec') < 0:
            issues.append(f'{key}: invalid host compute time')
    first_policy = {}
    for a in actions:
        if a['source'] == 'policy':
            k = (a['task_id'], a['trial'], a['request_id'])
            first_policy[k] = min(first_policy.get(k, float('inf')), value(a, 'virtual_action_apply_s'))
    for pred in predictions:
        key = (pred['task_id'],pred['trial'])
        request_id = pred['request_id']
        if request_id in by_request[key]:
            issues.append(f'{key}: duplicate prediction ID {request_id}')
        by_request[key][request_id] = pred
        sample = value(pred,'virtual_captured_at_s')
        requested = value(pred,'virtual_request_sim_s')
        available = value(pred,'virtual_sensor_available_s')
        ready = value(pred,'virtual_ready_sim_s')
        if not sample <= requested + 1e-7 <= available + 1e-7 <= ready + 1e-7:
            issues.append(f'{key}: noncausal request {request_id}')
        expected = max(requested, sample + value(pred,'virtual_sensor_latency_ms')/1000)
        if abs(available - expected) > 1e-7:
            issues.append(f'{key}: sensor delivery mismatch {request_id}')
        expected_ready = available + (value(pred,'virtual_inference_pipeline_ms') + value(pred,'virtual_transport_ms')) / 1000
        if abs(ready - expected_ready) > 1e-6:
            issues.append(f'{key}: pipeline completion mismatch {request_id}')
        if abs(value(pred,'virtual_observation_to_ready_ms') - (ready-sample)*1000) > .001:
            issues.append(f'{key}: RTT mismatch {request_id}')
        is_v2 = cfg.get('control_semantics_version', 1) >= 2
        received = pred.get('virtual_received_sim_s' if is_v2 else 'virtual_actual_install_sim_s', '')
        if received != '':
            tick = value(by_episode[key], 'physics_step_ms') / 1000
            lag = float(received) - ready
            if lag < -1e-7 or lag > tick + 1e-6:
                issues.append(f'{key}: receipt before ready or > one tick late {request_id}')
        if is_v2:
            installed = pred.get('virtual_actual_install_sim_s', '')
            first = pred.get('virtual_first_action_sim_s', '')
            if installed != '' and (received == '' or float(installed) < float(received) - 1e-7):
                issues.append(f'{key}: install before receipt {request_id}')
            actual_first = first_policy.get((*key, request_id))
            policy_times = [actual_first] if actual_first is not None else []
            if policy_times:
                if first == '' or abs(float(first) - min(policy_times)) > 1e-7:
                    issues.append(f'{key}: first action timestamp mismatch {request_id}')
                if installed == '' or float(installed) > min(policy_times) + 1e-7:
                    issues.append(f'{key}: action before actual install {request_id}')
    for action in actions:
        key = (action['task_id'],action['trial'])
        by_action[key].append(action)
        t = value(action,'virtual_action_apply_s')
        if abs(t-value(action,'sim_time_s')) > 1e-7:
            issues.append(f'{key}: mismatch action virtual/sim timestamps')
        if action['source'] == 'policy':
            req = by_request.get(key,{}).get(action['request_id'])
            if req is None:
                issues.append(f'{key}: unknown request ID in policy action')
                continue
            ready = value(req,'virtual_ready_sim_s')
            if t + 1e-7 < ready:
                issues.append(f'{key}: action applied before inference ready')
            age = (t-value(req,'virtual_captured_at_s'))*1000
            if abs(age-value(action,'staleness_ms')) > 1e-4:
                issues.append(f'{key}: incorrect virtual staleness')
        elif action['source'] != 'hold':
            issues.append(f'{key}: unknown action source')
    for key, rows in by_action.items():
        if key not in by_episode:
            issues.append(f'{key}: action without episode')
            continue
        rows.sort(key=lambda r:value(r,'sim_time_s'))
        dt = value(by_episode[key],'physics_step_ms') / 1000
        period = value(by_episode[key],'control_period_requested_ms')/1000
        for row in rows:
            if value(row,'deadline_lateness_ms') > 1000*dt + .01:
                issues.append(f'{key}: action deadline lateness exceeds tick resolution')
        for earlier, later in zip(rows,rows[1:]):
            if value(later,'sim_time_s') <= value(earlier,'sim_time_s'):
                issues.append(f'{key}: nonincreasing action virtual times')
            if value(later,'sim_time_s') - value(earlier,'sim_time_s') > period + dt + 1e-6:
                issues.append(f'{key}: action interval too large')
        if len(rows) != int(float(by_episode[key]['control_opportunities'])):
            issues.append(f'{key}: action count mismatch')
    return {'pass':not issues, 'directory':str(directory), 'stats':stats, 'issues':issues,
            'scope':'Internal clock and causality invariants only; not real-hardware or source-paper equivalence'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run_dir',type=Path)
    p.add_argument('--output',type=Path,default=None)
    args = p.parse_args()
    result = check(args.run_dir)
    output = args.output or args.run_dir / 'virtual_timing_audit.json'
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))
    print('Saved:', output.resolve())
    if not result['pass']:
        raise SystemExit(1)

if __name__ == '__main__': main()
