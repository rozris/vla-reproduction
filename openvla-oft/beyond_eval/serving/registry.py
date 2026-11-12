"""Paper Table 2 execution settings; upstream code revisions are explicit."""
from dataclasses import dataclass

SUITES = ('libero_spatial', 'libero_object', 'libero_goal', 'libero_10')

@dataclass(frozen=True)
class ModelSpec:
    chunk_size: int
    denoising_steps: int | None
    repository: str
    revision: str

MODELS = {
    'openvla_oft': ModelSpec(8, None, 'https://github.com/moojink/openvla-oft', 'bundled'),
    'gr00t_n16': ModelSpec(16, 4, 'https://github.com/NVIDIA/Isaac-GR00T', 'ead52833afbbf4243f8cd5e7664f48a94de03b19'),
    'pi05': ModelSpec(10, 10, 'https://github.com/Physical-Intelligence/openpi', '215abfb217dbac7d5f1273282331b9b1866c0479'),
    'cosmos_policy': ModelSpec(16, 5, 'https://github.com/NVlabs/cosmos-policy', '18a2accadf4e7a3531e56754102af5a24d2316da'),
}

def default_checkpoint(model, suite):
    if suite not in SUITES:
        raise ValueError(f'Unknown suite: {suite}')
    if model == 'openvla_oft':
        suffix = suite.removeprefix('libero_')
        return f'moojink/openvla-7b-oft-finetuned-libero-{suffix}'
    if model == 'pi05':
        return 'gs://openpi-assets/checkpoints/pi05_libero'
    if model == 'cosmos_policy':
        return 'nvidia/Cosmos-Policy-LIBERO-Predict2-2B'
    if model == 'gr00t_n16':
        raise ValueError('GR00T N1.6 requires an explicit LIBERO-finetuned local checkpoint; base/N1.7 weights are not substitutes')
    raise ValueError(f'Unknown model: {model}')
