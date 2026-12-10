"""PyG layers, encoders and the pair decoder shared by the GNN models.

The models answer one question at a time: "which species does consumer ``u``
eat?". Each consumer ``u`` in a batch gets its own copy of the node states with
``u`` flagged by an extra input bit (the labelling trick), so node tensors have
shape ``(B, n, d)``. Without the flag, the state of a species would be the same
whatever consumer is asked about, so message passing could not use the
question. With the flag and 3 layers, species ``v`` can learn, for example, that
it is eaten by species that share prey with ``u``. One forward pass scores every
possible prey of a batch of consumers.

Eq. 1 (encoder) and Eq. 2 (pair decoder) are written out in the README.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATConv, SAGEConv

from .graph import NUM_PAIR_FEATURES, WebGraph, pair_inputs, structural_pair_features


def _flatten_queries(hidden: torch.Tensor, edge_index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Turn a batch of consumer queries into one graph that PyG convolutions accept.

    ``hidden`` holds one copy of the node states per query, shape ``(B, n, d)``.
    PyG convolutions take a 2-D node matrix, so the B copies become B
    disconnected graphs (the same layout as ``torch_geometric.data.Batch``):
    node ``v`` of query ``b`` is row ``b * n + v``, and no message crosses
    between queries.
    """
    batch_size, num_nodes, hidden_dim = hidden.shape
    edge_index = edge_index.to(device=hidden.device, dtype=torch.long)
    offsets = torch.arange(batch_size, device=hidden.device) * num_nodes
    batched_edges = (edge_index.unsqueeze(0) + offsets[:, None, None]).permute(1, 0, 2).reshape(2, -1)
    return hidden.reshape(batch_size * num_nodes, hidden_dim), batched_edges


def flagged_input(linear: nn.Linear, node_features: torch.Tensor, consumers: torch.Tensor) -> torch.Tensor:
    """``h^(0)_{v|u} = relu(W [x_v, 1{v = u}])`` for every consumer in the batch."""
    batch, num_nodes = len(consumers), node_features.shape[0]
    flag = torch.zeros(batch, num_nodes, 1, dtype=node_features.dtype, device=node_features.device)
    flag[torch.arange(batch, device=node_features.device), consumers, 0] = 1.0
    expanded = node_features[None].expand(batch, num_nodes, -1)
    return F.relu(linear(torch.cat([expanded, flag], dim=-1)))


class DirectedMeanMessages(nn.Module):
    """The two directed mean messages of Eq. 1, each a PyG ``SAGEConv``.

    ``prey_to_consumer`` gives every species ``W_prey · mean of the states of its
    prey``; ``consumer_to_prey`` runs on the flipped edges and gives ``W_cons ·
    mean of the states of its consumers``. ``root_weight=False`` and
    ``bias=False`` keep only this neighbour term: the layer that uses them owns
    the self term and the residual. A species with no neighbours in one
    direction gets a zero message.
    """

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        convolution_args = dict(
            aggr="mean",
            normalize=False,
            root_weight=False,
            bias=False,
        )
        self.prey_to_consumer = SAGEConv(hidden_dim, hidden_dim, **convolution_args)
        self.consumer_to_prey = SAGEConv(hidden_dim, hidden_dim, **convolution_args)

    def forward(self, graph: WebGraph, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return directed prey and consumer messages for batched node states."""
        if graph.edge_index.numel() == 0:
            empty = hidden.new_zeros(hidden.shape)
            return empty, empty
        nodes, edges = _flatten_queries(hidden, graph.edge_index)  # one node matrix for both directions
        prey_messages = self.prey_to_consumer(nodes, edges).reshape(hidden.shape)
        consumer_messages = self.consumer_to_prey(nodes, edges.flip(0)).reshape(hidden.shape)
        return prey_messages, consumer_messages


class DirectedMeanLayer(nn.Module):
    """One layer of Eq. 1, directed mean message passing.

    ``h <- Dropout(LayerNorm(h + ReLU(W_self h + W_prey mean_prey(h) + W_cons mean_consumers(h))))``

    Prey and consumers get separate weights, because "what v eats" and "what
    eats v" mean different things.
    """

    def __init__(self, hidden_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.self_linear = nn.Linear(hidden_dim, hidden_dim)
        self.messages = DirectedMeanMessages(hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, graph: WebGraph, hidden: torch.Tensor) -> torch.Tensor:
        prey_messages, consumer_messages = self.messages(graph, hidden)
        update = F.relu(self.self_linear(hidden) + prey_messages + consumer_messages)
        return self.dropout(self.norm(update + hidden))


class DirectedEdgeAttention(nn.Module):
    """Attention over one direction of the food web: a PyG ``GATConv`` run on every query.

    Each neighbour gets a learned weight instead of the plain mean. With
    ``concat=True`` and ``hidden_dim // heads`` channels per head, the heads
    together give back ``hidden_dim`` channels. Self-loops are off, because
    :class:`DirectedGATLayer` has its own self term.
    """

    def __init__(self, hidden_dim: int, heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        if heads < 1 or hidden_dim % heads:
            raise ValueError("hidden_dim must be divisible by a positive number of heads")
        self.convolution = GATConv(
            hidden_dim,
            hidden_dim // heads,
            heads=heads,
            concat=True,
            dropout=dropout,
            add_self_loops=False,
            bias=False,
        )

    def forward(self, hidden: torch.Tensor, edge_index: torch.Tensor, *, reverse: bool = False) -> torch.Tensor:
        """Aggregate directed attention messages for each graph in the batch."""
        # ``edge_index`` encodes prey -> consumer. Flipping it yields the
        # consumer -> prey relation while retaining PyG's source -> target API.
        if reverse:
            edge_index = edge_index.flip(0)
        if edge_index.numel() == 0:
            return hidden.new_zeros(hidden.shape)
        nodes, edges = _flatten_queries(hidden, edge_index)
        return self.convolution(nodes, edges).reshape(hidden.shape)


class DirectedGATLayer(nn.Module):
    """Eq. 1 with attention: ``h <- Dropout(LayerNorm(ReLU(W_self h + att_prey(h) + att_cons(h)) + h))``.

    The GAT variants use it instead of :class:`DirectedMeanLayer`.
    """

    def __init__(self, hidden_dim: int, dropout: float = 0.1, heads: int = 4) -> None:
        super().__init__()
        self.self_linear = nn.Linear(hidden_dim, hidden_dim)
        self.prey_attention = DirectedEdgeAttention(hidden_dim, heads, dropout)
        self.consumer_attention = DirectedEdgeAttention(hidden_dim, heads, dropout)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, graph: WebGraph, hidden: torch.Tensor) -> torch.Tensor:
        update = (
            self.self_linear(hidden)
            + self.prey_attention(hidden, graph.edge_index)
            + self.consumer_attention(hidden, graph.edge_index, reverse=True)
        )
        return self.dropout(self.norm(F.relu(update) + hidden))


class QueryMessagePassingEncoder(nn.Module):
    """Encoder of M0/M1/M2/M5: flag the consumer, then ``num_layers`` directed mean layers.

    Returns ``(B, n, hidden_dim)``: row ``b`` holds the state of every species
    for the question "what does ``consumers[b]`` eat?".
    """

    def __init__(self, node_feature_dim: int, hidden_dim: int = 48, num_layers: int = 3, dropout: float = 0.1) -> None:
        super().__init__()
        self.input = nn.Linear(node_feature_dim + 1, hidden_dim)
        self.layers = nn.ModuleList(DirectedMeanLayer(hidden_dim, dropout) for _ in range(num_layers))

    def forward(self, graph: WebGraph, consumers: torch.Tensor) -> torch.Tensor:
        hidden = flagged_input(self.input, graph.node_features, consumers)
        for layer in self.layers:
            hidden = layer(graph, hidden)
        return hidden


class QueryGATEncoder(nn.Module):
    """The same encoder with attention layers (:class:`DirectedGATLayer`); used by the GAT variants."""

    def __init__(
        self, node_feature_dim: int, hidden_dim: int = 48, num_layers: int = 3,
        dropout: float = 0.1, heads: int = 4,
    ) -> None:
        super().__init__()
        self.input = nn.Linear(node_feature_dim + 1, hidden_dim)
        self.layers = nn.ModuleList(
            DirectedGATLayer(hidden_dim, dropout, heads) for _ in range(num_layers)
        )

    def forward(self, graph: WebGraph, consumers: torch.Tensor) -> torch.Tensor:
        hidden = flagged_input(self.input, graph.node_features, consumers)
        for layer in self.layers:
            hidden = layer(graph, hidden)
        return hidden


class PairDecoder(nn.Module):
    """Eq. 2: ``s(u, v) = MLP([h_{v|u}, x_u, x_v, log m_v - log m_u, z(u, v)])``, the score of the link ``v -> u``.

    It reads the state of the possible prey ``v``, the traits of both species,
    their body-mass gap and the 8 pair features ``z(u, v)`` of the visible links
    (``graph.structural_pair_features``). The ablations can drop all pair
    features or keep only some of them.
    """

    def __init__(
        self,
        hidden_dim: int,
        node_feature_dim: int,
        *,
        include_structural_features: bool = True,
        structural_feature_indices: tuple[int, ...] | None = None,
    ) -> None:
        super().__init__()
        if structural_feature_indices is not None and not include_structural_features:
            raise ValueError("structural_feature_indices requires include_structural_features=True")
        if structural_feature_indices is not None and any(
            index < 0 or index >= NUM_PAIR_FEATURES for index in structural_feature_indices
        ):
            raise ValueError("structural_feature_indices contains an invalid feature index")
        self.include_structural_features = include_structural_features
        self.structural_feature_indices = structural_feature_indices
        structural_dim = (
            len(structural_feature_indices)
            if structural_feature_indices is not None
            else (NUM_PAIR_FEATURES if include_structural_features else 0)
        )
        input_dim = hidden_dim + 2 * node_feature_dim + 1 + structural_dim
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, graph: WebGraph, states: torch.Tensor, consumers: torch.Tensor) -> torch.Tensor:
        pairs = pair_inputs(graph.node_features, consumers)
        parts = [states, pairs]
        if self.include_structural_features:
            structure = structural_pair_features(graph.adjacency, consumers)
            if self.structural_feature_indices is not None:
                structure = structure[..., list(self.structural_feature_indices)]
            parts.append(structure)
        return self.mlp(torch.cat(parts, dim=-1)).squeeze(-1)


class QueryLinkPredictor(nn.Module):
    """Encoder and pair decoder; returns ``(B, n)`` logits.

    ``logits[b, v]`` scores the link ``v -> consumers[b]`` (prey ``v`` eaten by
    the flagged consumer).
    """

    def __init__(self, encoder: nn.Module, decoder: PairDecoder) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, graph: WebGraph, consumers: torch.Tensor) -> torch.Tensor:
        consumers = consumers.to(graph.device)
        states = self.encoder(graph, consumers)
        return self.decoder(graph, states, consumers)
