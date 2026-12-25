import torch
def zero(_module, _inputs, output):
    return torch.zeros_like(output)

def constant(_module, _inputs, output):
    return torch.full_like(output, 50)

def freeze_parameter(module, name):
    value = getattr(module, name, None)
    if isinstance(value, torch.nn.Parameter):
        with torch.no_grad():
            value.zero_()
        value.requires_grad_(False)

def ablate(model, variant):
    if variant == 'NoDelta':
        model.input.register_forward_pre_hook(
            lambda _, x: (torch.cat([x[0][..., :1], torch.zeros_like(x[0][..., 1:])], -1),))
    if variant == 'NoDeltaGate':
        model.change.register_forward_hook(constant)
    if variant == 'NoNodeEmbedding':
        freeze_parameter(model, 'emb')
        model.node.register_forward_hook(zero)
    if variant == 'NoDepthSkip':
        freeze_parameter(model, 'skip_mix')
        freeze_parameter(model, 'mean_mix')
    if variant == 'MeanReadout':
        model.head = torch.nn.Linear(7 * 12, 1)
        model.head.register_forward_pre_hook(lambda _, x: (x[0].reshape(-1, 17, 7, 12).mean(1).flatten(1),))
    for block in model.blocks:
        if variant == 'NoTemporal':
            block.temporal.register_forward_hook(zero)
        if variant in ('NoGraph', 'NoNeighborhood'):
            block.low.register_forward_hook(zero)
        if variant in ('NoGraph', 'NoContrast'):
            block.high.register_forward_hook(zero)
        if variant == 'NoDynamicAdjacency':
            block.q.register_forward_hook(zero)
        if variant == 'NoGraphGate':
            block.gate.register_forward_hook(zero)
        params = {'DirectionFixedZero': ('direction_logit', 'channel_offset'),
                  'NoChannelOffset': ('channel_offset',), 'NoGraphGain': ('graph_logit',),
                  'NoQueryHistory': ('history_logit',)}
        for parameter in params.get(variant, ()):
            freeze_parameter(block, parameter)
    return model
