"""Within-trial directional temporal correction for InnovationContrastGraphTCN."""

import torch
from torch import nn
from torch.nn import functional as F

from robust_backbone import Block as OriginalBlock, Model as Backbone



NAME = 'KDEDEDirectionalTemporalTCN'


class Block(OriginalBlock):
    def __init__(self, dilation):
        super().__init__(dilation)
        self.direction_logit = nn.Parameter(torch.zeros(()))

    def temporal_preactivation(self, sequence):
        padding = (2 * self.d, 0)
        forward = self.temporal(F.pad(sequence, padding))
        backward = self.temporal(F.pad(sequence.flip(-1), padding)).flip(-1)
        direction = 0.5 * self.direction_logit.tanh()
        return forward + direction * (backward - forward)

    def forward(self, h, e):
        batch, windows, nodes, channels = h.shape
        sequence = h.permute(0, 2, 3, 1).reshape(batch * nodes, channels, windows)
        temporal = F.gelu(self.temporal_preactivation(sequence))
        temporal = temporal.reshape(batch, nodes, channels, windows).permute(0, 3, 1, 2)
        z = h + self.drop(temporal)

        prior = F.relu(e @ e.T)[None, None]
        dynamic = torch.einsum('btnd,btmd->btnm', self.q(z), self.k(z))
        adjacency = (prior + dynamic / 2).softmax(-1)
        aggregate = torch.einsum('btnm,btmh->btnh', adjacency, z)
        embedding = e[None, None].expand(batch, windows, -1, -1)
        gate = self.gate(torch.cat([z, embedding], -1)).sigmoid()
        message = gate * self.low(aggregate) + (1 - gate) * self.high(z - aggregate)
        return z + self.drop(F.gelu(message))


class Model(Backbone):
    def __init__(self, n):
        nn.Module.__init__(self)
        self.n = n
        self.emb = nn.Parameter(torch.randn(n, 4) * 0.1)
        self.change = nn.Linear(6, 1)
        self.input = nn.Linear(2, 12)
        self.node = nn.Linear(4, 12)
        self.blocks = nn.ModuleList(Block(dilation) for dilation in (1, 2, 4, 1))
        self.drop = nn.Dropout(0.25)
        self.head = nn.Linear(17 * n * 12, 1)
