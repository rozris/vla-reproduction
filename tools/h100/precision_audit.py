"""Read parameter metadata; optional forward hooks are for one-shot probes ONLY."""
from collections import Counter
from contextlib import contextmanager


def component_report(module):
    parameters = list(module.named_parameters())
    buffers = list(module.named_buffers())
    def histogram(items):
        counts = Counter()
        for _, tensor in items: counts[str(tensor.dtype)] += tensor.numel()
        return dict(counts)
    floating = [(name, p) for name, p in parameters if p.is_floating_point()]
    quantized = [name for name, child in module.named_modules()
                 if type(child).__module__.startswith('bitsandbytes') and
                 type(child).__name__ in ('Linear4bit', 'Linear8bitLt')]
    return dict(parameter_numel_by_dtype=histogram(parameters), buffer_numel_by_dtype=histogram(buffers),
        parameter_devices=sorted({str(p.device) for _, p in parameters}),
        all_floating_parameters_bf16=bool(floating) and all(str(p.dtype) == 'torch.bfloat16' for _, p in floating),
        floating_parameter_dtypes=sorted({str(p.dtype) for _, p in floating}),
        non_floating_parameter_examples=[name for name, p in parameters if not p.is_floating_point()][:12],
        non_bf16_floating_parameter_examples=[name for name, p in floating if str(p.dtype) != 'torch.bfloat16'][:12],
        quantized_module_names=quantized,
        parameter_storage_bytes=sum(p.numel() * p.element_size() for _, p in parameters))


def audit_precision(parts, requested):
    model, head, proprio = parts[:3]
    components = {'vla': model, 'action_head': head, 'proprio_projector': proprio}
    if hasattr(model, 'vision_backbone'): components['vision_backbone'] = model.vision_backbone
    reports = {name: component_report(module) for name, module in components.items() if module is not None}
    flags = {key: bool(getattr(model, key, False)) for key in
             ('is_loaded_in_4bit', 'is_loaded_in_8bit', 'is_quantized')}
    issues = []
    if flags['is_loaded_in_4bit'] != (requested == '4bit'): issues.append('4bit flag differs from request')
    if flags['is_loaded_in_8bit']: issues.append('Unexpected 8bit model')
    if requested == 'bf16' and (any(flags.values()) or reports['vla']['quantized_module_names']):
        issues.append('Quantization detected in BF16 request')
    if requested == 'bf16' and reports['vla']['non_floating_parameter_examples']:
        issues.append('Non-floating VLA parameters in BF16 request')
    if requested == 'bf16' and 'torch.bfloat16' not in reports['vla']['floating_parameter_dtypes']:
        issues.append('No BF16 VLA floating parameters found')
    for name in ('action_head', 'proprio_projector'):
        if name not in reports or not reports[name]['all_floating_parameters_bf16']:
            issues.append(f'{name} is missing or has non-BF16 floating parameters')
    all_bf16 = all(r['all_floating_parameters_bf16'] for r in reports.values())
    return dict(requested=requested, pass_check=not issues, issues=issues, flags=flags,
        components=reports, all_components_floating_parameters_bf16=all_bf16,
        note='Parameter/buffer inventory, not proof of arithmetic precision. FP32 buffers may be intentional. '
             'Components overlap (VLA contains vision); storage bytes must not be summed as GPU VRAM.')


def memory_snapshot(torch):
    return dict(allocated_bytes=torch.cuda.memory_allocated(), reserved_bytes=torch.cuda.memory_reserved(),
        peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        scope='PyTorch allocator on the visible device; excludes other processes and non-PyTorch allocations')


def tensor_summary(value):
    # No tensor values or device-to-host copies: observe shape/dtype/device only.
    if hasattr(value, 'dtype') and hasattr(value, 'shape'):
        return {'dtype': str(value.dtype), 'shape': list(value.shape), 'device': str(getattr(value, 'device', 'CPU array'))}
    if isinstance(value, dict): return {str(k): tensor_summary(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [tensor_summary(v) for v in value]
    return type(value).__name__


@contextmanager
def capture_forward_dtypes(parts):
    """Install only during --load-only --observation. Never instrument timed serving."""
    model, head, proprio = parts[:3]
    # predict_action() bypasses __call__ on VLA and head. Hook the modules
    # actually called by it, without changing any tensor or operation.
    modules = {'action_head': getattr(head, 'model', None), 'proprio_projector': proprio,
               'vision_backbone': getattr(model, 'vision_backbone', None),
               'language_model': getattr(model, 'language_model', None)}
    records, handles = {}, []
    try:
        for name, module in modules.items():
            if module is None: continue
            def hook(_module, inputs, kwargs, output, name=name):
                if name not in records:
                    records[name] = {'inputs': tensor_summary(inputs), 'kwargs': tensor_summary(kwargs),
                                     'output': tensor_summary(output)}
            handles.append(module.register_forward_hook(hook, with_kwargs=True))
        yield records
    finally:
        for handle in handles: handle.remove()
