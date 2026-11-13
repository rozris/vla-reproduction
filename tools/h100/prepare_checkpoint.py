#!/usr/bin/env python3
"""Plan public HF inference files, then optionally download an immutable revision."""
from __future__ import annotations
import argparse
import fnmatch
import json
import math
from pathlib import Path
import re
import shutil
from common import write_new

PATTERNS = ('*.json', '*.py', '*.safetensors', '*.model', '*.txt', '*.tiktoken',
            '*action_head*checkpoint*.pt', '*proprio_projector*checkpoint*.pt')


def inference_files(siblings):
    # This profile uses the merged root checkpoint; training LoRA adapters are unnecessary.
    selected = [s for s in siblings if '/' not in s.rfilename and
                any(fnmatch.fnmatch(s.rfilename, p) for p in PATTERNS)]
    if not selected or any(s.size is None for s in selected):
        raise ValueError('File sizes unavailable; cannot check download budget')
    names = [s.rfilename for s in selected]
    if not any(n.endswith('.safetensors') for n in names):
        raise ValueError('Expected OFT safetensors weights')
    for part in ('action_head', 'proprio_projector'):
        if sum(part in n and 'checkpoint' in n and n.endswith('.pt') for n in names) != 1:
            raise ValueError(f'Expected exactly one {part} checkpoint')
    return selected


def runtime_view(manifest, destination):
    """Loader mutates config/code. Copy these; symlink weights, never the HF snapshot."""
    source = Path(manifest['snapshot']).resolve()
    destination = Path(destination).resolve()
    if destination == source or destination.is_relative_to(source) or source.is_relative_to(destination):
        raise ValueError('Runtime view must be outside immutable checkpoint snapshot')
    if not re.fullmatch(r'[0-9a-f]{40}', manifest['resolved_revision']):
        raise ValueError('Checkpoint revision must be a resolved 40-character SHA')
    paths = []
    for item in manifest['files']:
        relative = Path(item['path'])
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Unsafe checkpoint file path')
        original = source / relative
        if not original.is_file() or original.stat().st_size != item['size']:
            raise ValueError(f'Missing or changed checkpoint file: {relative}')
        paths.append((relative, original))
    destination.mkdir(parents=True, exist_ok=False)
    for relative, original in paths:
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if original.suffix in ('.safetensors', '.pt', '.bin'):
            target.symlink_to(original.resolve())
        else:
            shutil.copy2(original, target)
    return destination


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-id', default='moojink/openvla-7b-oft-finetuned-libero-spatial')
    p.add_argument('--revision', default='main', help='Plan resolves this to an immutable commit SHA')
    p.add_argument('--cache-dir', type=Path, required=True)
    p.add_argument('--manifest', type=Path)
    p.add_argument('--download', action='store_true')
    p.add_argument('--max-download-gib', type=float)
    p.add_argument('--reserve-free-gib', type=float, default=5.)
    args = p.parse_args()
    if args.download and (args.manifest is None or args.max_download_gib is None):
        p.error('--download requires a NEW --manifest and explicit --max-download-gib budget')
    if args.manifest and args.manifest.exists(): p.error('Manifest exists; choose a new path')
    from huggingface_hub import HfApi, snapshot_download
    info = HfApi().model_info(args.model_id, revision=args.revision, files_metadata=True)
    files = inference_files(info.siblings)
    total = sum(s.size for s in files)
    plan = dict(schema=1, model_id=args.model_id, requested_revision=args.revision,
        resolved_revision=info.sha, required_download_bytes=total,
        files=[{'path': s.rfilename, 'size': s.size, 'blob_id': s.blob_id,
                'lfs': s.lfs} for s in files], snapshot=None)
    print(json.dumps(plan, indent=2, default=lambda obj: vars(obj)), flush=True)
    if not args.download: return
    if (not math.isfinite(args.max_download_gib) or not math.isfinite(args.reserve_free_gib)
            or args.max_download_gib <= 0 or args.reserve_free_gib < 0):
        p.error('Download budget must be positive; reserve must be nonnegative')
    if total > args.max_download_gib * 1024**3: p.error('Model exceeds explicit download budget')
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(args.cache_dir).free < total + args.reserve_free_gib * 1024**3:
        p.error('Insufficient free space (NFS quota needs a separate manual check)')
    plan['snapshot'] = snapshot_download(args.model_id, revision=info.sha,
        cache_dir=str(args.cache_dir), allow_patterns=[s.rfilename for s in files])
    # LFS dataclasses are normalized without dumping tokens or environment variables.
    plan = json.loads(json.dumps(plan, default=lambda obj: vars(obj)))
    write_new(args.manifest, plan)

if __name__ == '__main__': main()
