"""Trophic position layer (M2) and the predictor that reads its heights.

Heights are computed inside the network from the visible links AND the links
the network predicts (Levine 1980)::

    tau_c = 1 + sum_r P~_rc tau_r,   P~_rc = W~_rc / (sum_r' W~_r'c + eps0),
    W~ = A + lambda (1 - A) sigmoid(s^)   (off the diagonal)

``s^`` is a cheap link predictor on unconditioned node states ``g`` (traits and
two rounds of directed mean message passing)::

    s^_rc = <P g_r, Q g_c> / sqrt(d) + b + w1 rho + w2 rho^2 - beta (tau_c - tau_r - 1)^2

with ``rho = log m_r - log m_c``. The update runs ``iterations`` times from
``tau = 1``, so a predicted link changes the heights and the heights change the
next predictions. The final heights and their diet spread (omnivory) are
appended to the node features, so M2 differs from M1 only by these two learned
features and the layer that computes them. ``s^`` gets
an auxiliary masked BCE so its "predicted links" really are link predictions.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.models.common.graph import WebGraph
from src.models.common.layers import DirectedGATLayer, DirectedMeanMessages, QueryLinkPredictor
from src.models.common.training import TrainingConfig, masked_link_loss
from src.models.common.data import FEATURE_COLUMNS, LOG_MASS_INDEX

TRAIT_DIM = len(FEATURE_COLUMNS)
HEIGHT_FEATURES = 2  # (tau - 1) / 2 and omnivory
NUM_BASE_LAYERS = 2  # message-passing rounds of the cheap link predictor s^


class TrophicPositionLayer(nn.Module):
    """Computes every species' trophic height and omnivory inside the network (see the module docstring)."""

    def __init__(
        self, hidden_dim: int = 32, iterations: int = 5, eps0: float = 0.1, attention: bool = False,
        heads: int = 4, dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.iterations, self.eps0 = iterations, eps0
        self.attention = attention
        self.input = nn.Linear(TRAIT_DIM, hidden_dim)
        if attention:
            self.gat_layers = nn.ModuleList(
                DirectedGATLayer(hidden_dim, dropout=dropout, heads=heads) for _ in range(NUM_BASE_LAYERS)
            )
        else:
            self.self_linear = nn.ModuleList(nn.Linear(hidden_dim, hidden_dim) for _ in range(NUM_BASE_LAYERS))
            self.message_layers = nn.ModuleList(DirectedMeanMessages(hidden_dim) for _ in range(NUM_BASE_LAYERS))
            self.norms = nn.ModuleList(nn.LayerNorm(hidden_dim) for _ in range(NUM_BASE_LAYERS))
        self.prey_projection = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.consumer_projection = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.bias = nn.Parameter(torch.tensor(-3.0))
        self.mass_weights = nn.Parameter(torch.zeros(2))
        self.height_penalty = nn.Parameter(torch.tensor(0.0))
        self.predicted_weight = nn.Parameter(torch.tensor(-2.0))  # lambda = sigmoid(-2) at the start

    def base_logits(self, graph: WebGraph, traits: torch.Tensor) -> torch.Tensor:
        """``(n, n)`` logits of the cheap predictor without the height term (rows prey)."""
        states = F.relu(self.input(traits))
        if self.attention:
            states = states[None]
            for layer in self.gat_layers:
                states = layer(graph, states)
            states = states[0]
        else:
            for index in range(NUM_BASE_LAYERS):
                prey_messages, consumer_messages = self.message_layers[index](graph, states[None])
                update = (
                    self.self_linear[index](states)
                    + prey_messages[0]
                    + consumer_messages[0]
                )
                states = self.norms[index](states + F.relu(update))
        logits = self.prey_projection(states) @ self.consumer_projection(states).T / math.sqrt(states.shape[1])
        mass = traits[:, LOG_MASS_INDEX]
        ratio = mass[:, None] - mass[None, :]
        return logits + self.bias + self.mass_weights[0] * ratio + self.mass_weights[1] * ratio**2

    def forward(self, graph: WebGraph) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Heights ``(n,)``, omnivory ``(n,)``, and the final ``s^`` logits ``(n, n)``."""
        adjacency = graph.adjacency
        num_nodes = adjacency.shape[0]
        base = self.base_logits(graph, graph.node_features[:, :TRAIT_DIM])
        off_diagonal = 1.0 - torch.eye(num_nodes, device=adjacency.device)
        mix = torch.sigmoid(self.predicted_weight)
        penalty = F.softplus(self.height_penalty)
        heights = torch.ones(num_nodes, device=adjacency.device)
        logits = base
        # Dense on purpose: the heights use the predicted weight of every pair, not only the visible links.
        for _ in range(self.iterations):
            logits = base - penalty * (heights[None, :] - heights[:, None] - 1.0) ** 2
            weights = (adjacency + mix * (1.0 - adjacency) * torch.sigmoid(logits)) * off_diagonal
            diet = weights / (weights.sum(0, keepdim=True) + self.eps0)
            heights = 1.0 + (diet * heights[:, None]).sum(0)
        diet = weights / (weights.sum(0, keepdim=True) + 1e-6)
        mean_prey = (diet * heights[:, None]).sum(0, keepdim=True)
        spread = torch.sqrt(((diet * (heights[:, None] - mean_prey) ** 2).sum(0)).clamp_min(1e-8))
        return heights, spread, logits


class TrophicLinkPredictor(QueryLinkPredictor):
    """M1-style predictor whose node features and trophic heights come from the M2 layer.

    The encoder and decoder see ``node_dim = 18 + 2`` features.
    """

    def __init__(
        self,
        encoder: nn.Module,
        decoder: nn.Module,
        trophic: TrophicPositionLayer,
        auxiliary_weight: float = 0.3,
    ) -> None:
        super().__init__(encoder, decoder)
        self.trophic = trophic
        self.auxiliary_weight = auxiliary_weight
        self._auxiliary_logits: torch.Tensor | None = None

    def with_heights(self, graph: WebGraph) -> WebGraph:
        """The graph with two extra node features: the learned height and the omnivory of every species."""
        heights, spread, logits = self.trophic(graph)
        self._auxiliary_logits = logits
        features = torch.cat(
            [graph.node_features[:, :TRAIT_DIM], ((heights - 1.0) / 2.0)[:, None], spread[:, None]], dim=1
        )
        return dataclasses.replace(graph, node_features=features, trophic_level=heights)

    def forward(self, graph: WebGraph, consumers: torch.Tensor) -> torch.Tensor:
        return super().forward(self.with_heights(graph), consumers)

    def training_loss(
        self,
        logits: torch.Tensor,
        consumers: np.ndarray,
        num_nodes: int,
        visible: np.ndarray,
        targets: np.ndarray,
        config: TrainingConfig,
    ) -> torch.Tensor:
        """M1's masked-link loss plus the same loss on the trophic layer's own link predictions ``s^``."""
        loss = masked_link_loss(logits, consumers, num_nodes, visible, targets, config.pos_weight)
        index = torch.as_tensor(consumers, dtype=torch.long, device=logits.device)
        auxiliary = self._auxiliary_logits[:, index].T
        self._auxiliary_logits = None  # used once; keeping it would break copy.deepcopy(model) in adapt()
        return loss + self.auxiliary_weight * masked_link_loss(
            auxiliary, consumers, num_nodes, visible, targets, config.pos_weight
        )
