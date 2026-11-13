# H100 OpenVLA-OFT deployment profile

Start with [日本語手順書](../../openvla-oft/docs/reproduction/H100_SETUP_JA.md),
[監査報告](../../openvla-oft/docs/reproduction/H100_AUDIT_JA.md), and
[CPU validation / untested GPU stages](../../openvla-oft/docs/reproduction/H100_VALIDATION.json).

The helpers live in `tools/h100/`. Setup and episode execution default to a read-only plan.
Setup installs only in explicitly selected Python 3.10 venvs. GPU work requires an allocated
single device and an explicit authorization flag. No sudo, driver changes, automatic model
download, full experiment sweep, or results overwrite is performed.

`requirements/*.in` selects inference dependencies; `*.lock` pins all resolved versions
and VCS commits for Ubuntu x86_64 / Python 3.10.12. Use the committed locks without
re-resolving. The model profile uses CUDA 12.1 PyTorch wheels; the simulator profile uses
CPU PyTorch. Model weights and lab H100 operation have not been validated in Codex.

CPU tests:

```bash
python -m unittest discover -s tools/h100/tests -v
```

The optional `tools/h100/tests/smoke_real_libero.py` integration check needs LIBERO,
MuJoCo and a rendering backend. It uses scripted actions and synthetic latency,
so passing it is not evidence of VLA accuracy or task success.
