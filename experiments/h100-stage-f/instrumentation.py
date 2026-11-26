"""Add telemetry only in a new disposable copy of the exact pinned Stage E source."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import shutil
from common import CONTROLLER_SHA,HERE,digest


def instrument_source(source):
    if hashlib.sha256(source.encode()).hexdigest()!=CONTROLLER_SHA:
        raise ValueError('Unsupported Stage E controller source')
    changes=[
      ('import numpy as np\n','import numpy as np\nfrom stage_f_telemetry import PhysicsProbe\n'),
      ('    sampler = None\n','    sampler = None\n    probe = None\n'),
      ('        start_reset = float(core.sim.data.time)\n',
       '        probe = PhysicsProbe(core)\n        start_reset = float(core.sim.data.time)\n'),
      ('        host_start = perf_counter()\n','        host_start = perf_counter()\n        integration_origin = probe.steps\n'),
      ("            rec = {'request_id': pred.request_id, 'inference_ms': pred.inference_ms,",
       "            rec = {'inference_host_request_s': before, 'inference_host_ready_s': perf_counter(),\n"
       "                   'observation_capture_host_s': capture_host,\n"
       "                   'inference_host_ready_kind': 'controller_received_chunk',\n"
       "                   'observation_sensor_physical_s': None,\n"
       "                   'physical_capture_state_json': json.dumps(probe.snapshot(observation), sort_keys=True),\n"
       "                   'inference_ready_physical_s': None,\n"
       "                   'physical_capture_kind': 'request_boundary_not_nominal_sensor_phase',\n"
       "                   'request_id': pred.request_id, 'inference_ms': pred.inference_ms,"),
      ('            before_phys = physical_time()\n',
       '            before_phys = physical_time()\n            slot_wall_start = perf_counter()\n'
       '            probe_before = probe.snapshot(latest_obs)\n            first_step_dispatch_host = None\n'),
      ('                host_before = perf_counter()\n',
       '                host_before = perf_counter()\n                if j == 0:\n                    first_step_dispatch_host = host_before\n'),
      ('            after_pose = pose(core, latest_obs)\n',
       '            after_pose = pose(core, latest_obs)\n            probe_after = probe.snapshot(latest_obs)\n'
       '            slot_wall_end = perf_counter()\n'
       "            if not is_policy and settings.stall_physics == 'freeze' and probe_before['state_sha256'] != probe_after['state_sha256']:\n"
       "                raise RuntimeError('Frozen stall changed actual MuJoCo mechanical state')\n"),
      ("            actions.append({'slot_index': index, 'source': cmd.source,",
       "            actions.append({'stage_f_telemetry': True, 'slot_host_start_s': slot_wall_start,\n"
       "                'action_dispatch_host_s': first_step_dispatch_host, 'action_dispatch_host_kind': 'before_first_env_step_call',\n"
       "                'action_dispatch_physical_s': before_phys if actual else None,\n"
       "                'slot_host_end_s': slot_wall_end, 'scheduler_slot_duration_ms': slot*1000.,\n"
       "                'physical_scheduler_ratio': (after_phys-before_phys)/slot,\n"
       "                'mujoco_time_start_s': probe_before['sim_time'], 'mujoco_time_end_s': probe_after['sim_time'],\n"
       "                'actual_internal_integrations': probe_after['integrations_total']-probe_before['integrations_total'],\n"
       "                'physical_state_before_json': json.dumps(probe_before, sort_keys=True),\n"
       "                'physical_state_after_json': json.dumps(probe_after, sort_keys=True),\n"
       "                'slot_index': index, 'source': cmd.source,"),
      ("        result = {'success': success, 'termination_reason': reason,",
       "        result = {'stage_f_telemetry': True, 'actual_internal_integrations': probe.steps-integration_origin,\n"
       "            'physical_scheduler_ratio': physical_time()/end_sched if end_sched else None,\n"
       "            'stall_physical_advance_s': sum(float(a['physical_advance_ms'])/1000. for a in actions if a['source']!='policy'),\n"
       "            'clock_note': 'scheduler replay, measured MuJoCo time, independent host perf_counter',\n"
       "            'success': success, 'termination_reason': reason,"),
      ('    finally:\n        if sampler is not None:',
       '    finally:\n        if probe is not None:\n            probe.close()\n        if sampler is not None:'),
    ]
    # Every mutation is anchored to the reviewed source. No broad pattern edits.
    for old,new in changes:
        if old==new:continue
        if source.count(old)!=1:raise ValueError('Stage F instrumentation anchor mismatch: '+old[:60])
        source=source.replace(old,new,1)
    compile(source,'stage_f_controller','exec')
    return source


def instrument_overlay(overlay):
    folder=Path(overlay)/'beyond_eval'
    controller=folder/'physics_hypothesis_controller.py'
    source=controller.read_text()
    # Stage E optionally adds episode-energy boundaries before F instrumentation.
    energy="        host_end = perf_counter()\n        host = host_end-host_start"
    energy_result="        result = {'energy_wall_start_s': host_start, 'energy_wall_end_s': host_end,\n            'success': success, 'termination_reason': reason,"
    has_energy=energy in source
    if has_energy:
        source=source.replace(energy,'        host = perf_counter()-host_start',1)
        source=source.replace(energy_result,"        result = {'success': success, 'termination_reason': reason,",1)
    source=instrument_source(source)
    if has_energy:
        source=source.replace('        host = perf_counter()-host_start',energy,1)
        source=source.replace("        result = {'stage_f_telemetry': True,", "        result = {'energy_wall_start_s': host_start, 'energy_wall_end_s': host_end, 'stage_f_telemetry': True,",1)
    controller.write_text(source)
    benchmark=folder/'run_benchmark.py'
    text=benchmark.read_text()
    anchor='"implementation_stage": "physics_hypothesis_v1_two_clocks",'
    if text.count(anchor)!=1:raise ValueError('Unknown benchmark configuration provenance anchor')
    text=text.replace(anchor,anchor+' "stage_f_telemetry": True, "stage_f_instrumentation_sha256": '+repr(digest(__file__))+',',1)
    compile(text,str(benchmark),'exec');benchmark.write_text(text)
    shutil.copy2(HERE/'telemetry.py',Path(overlay)/'stage_f_telemetry.py')
    manifest_path=Path(overlay)/'physics_overlay_manifest.json'
    manifest=json.loads(manifest_path.read_text())
    manifest['before_stage_f_sha256']=dict(manifest['sha256'])
    manifest['sha256']['physics_hypothesis_controller.py']=digest(controller)
    manifest['sha256']['run_benchmark.py']=digest(benchmark)
    manifest['stage_f']={'telemetry_sha256':digest(Path(overlay)/'stage_f_telemetry.py'),
                         'instrumentation_sha256':digest(__file__), 'original_controller_sha256':CONTROLLER_SHA}
    manifest_path.write_text(json.dumps(manifest,indent=2))
