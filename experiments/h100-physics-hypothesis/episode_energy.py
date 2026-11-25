"""Integrate board power over each episode's measured host-wall interval."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
import csv
import json
import math
from pathlib import Path

from nvml_energy import EnergySample, integrate_energy


SCOPE = (
    'GPU board energy during the episode host-wall control loop, including '
    'inference, simulation, stalls and idle power; reset, stabilization, '
    'warmup, model load and compile prewarm excluded'
)


def interval_energy(samples, timestamps, summary, start, end):
    """Interpolate the two boundaries and reject missing or invalid coverage."""
    result = dict(valid=False, energy_j=None, mean_power_w=None,
                  peak_power_w=None, duration_s=None, samples=0, errors=[])
    try:
        if not math.isfinite(start) or not math.isfinite(end) or end <= start:
            raise ValueError('Invalid episode host-wall interval')
        result['duration_s'] = end - start
        if not summary.valid:
            raise ValueError('Batch power monitor invalid: ' + '; '.join(summary.errors))
        first = bisect_right(timestamps, start) - 1
        last = bisect_left(timestamps, end)
        if first < 0 or last >= len(samples):
            raise ValueError('Power samples do not bracket both episode boundaries')
        window = samples[first:last + 1]
        if any(b.timestamp_s - a.timestamp_s > summary.max_allowed_gap_s
               for a, b in zip(window, window[1:])):
            raise ValueError('Episode power sampling gap exceeds allowed limit')

        def boundary(at, a, b):
            if a.timestamp_s == at:
                return EnergySample(at, a.power_w)
            fraction = (at - a.timestamp_s) / (b.timestamp_s - a.timestamp_s)
            return EnergySample(at, a.power_w + fraction * (b.power_w - a.power_w))

        clipped = [boundary(start, window[0], window[1])]
        clipped.extend(s for s in window if start < s.timestamp_s < end)
        clipped.append(boundary(end, window[-2], window[-1]))
        duration, energy, mean, peak, _ = integrate_energy(clipped)
        result.update(valid=True, energy_j=energy, mean_power_w=mean,
                      peak_power_w=peak, duration_s=duration, samples=len(window))
    except (ValueError, IndexError) as exc:
        result['errors'].append(str(exc))
    return result


def save_episode_energy(output, monitor, completed):
    """Save audited episodes after the continuous monitor has stopped."""
    summary = monitor.stop()
    samples = monitor.samples
    timestamps = [sample.timestamp_s for sample in samples]
    records = []
    for condition, episodes in completed:
        for episode in episodes:
            start = float(episode['energy_wall_start_s'])
            end = float(episode['energy_wall_end_s'])
            record = {
                **condition, 'trial': episode['trial'], 'success': episode['success'],
                'phase': 'calibration' if condition['mode'] == 'sync' else 'comparison',
                'host_wall_sec': episode['host_wall_sec'],
                'simulation_sec': episode['simulation_sec'],
                'virtual_episode_sec': episode['virtual_episode_sec'],
                'mean_measured_rtt_ms': episode['mean_measured_rtt_ms'],
                'start_elapsed_s': start - monitor._start_time,
                'end_elapsed_s': end - monitor._start_time,
                'gpu_uuid': summary.gpu_uuid, 'backend': summary.backend,
                'scope': SCOPE, 'power_semantics': summary.power_semantics,
                **interval_energy(samples, timestamps, summary, start, end),
            }
            records.append(record)
    output = Path(output)
    with (output / 'episode_gpu_energy.jsonl').open('x') as stream:
        for record in records:
            stream.write(json.dumps(record, allow_nan=False) + '\n')
    with (output / 'episode_gpu_energy.csv').open('x', newline='') as stream:
        if records:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            for record in records:
                writer.writerow({**record, 'errors': json.dumps(record['errors'])})
    return len(records), bool(records) and all(record['valid'] for record in records)
