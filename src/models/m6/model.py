"""M6 taxon-hub relational GNN.

Species nodes retain the query-conditioned M1 representation.  Each layer
also passes relation-specific messages along food links, species--genus links,
and species--family links.  Genus/family embeddings are shared by every web in
the fold; taxa absent from that fold use index-zero ``<UNK>`` embeddings.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.utils import scatter

from src.models.common.graph import WebGraph
from src.models.common.layers import (
    DirectedEdgeAttention,
    DirectedMeanMessages,
    PairDecoder,
    QueryLinkPredictor,
    flagged_input,
)


class TaxonHubLayer(nn.Module):
    """One R-GCN update with separate food, genus, and family relations."""

    def __init__(self, hidden_dim: int, dropout: float, attention: bool = False, heads: int = 4) -> None:
        super().__init__()
        self.attention = attention
        self.species_self = nn.Linear(hidden_dim, hidden_dim)
        if attention:
            self.prey_to_species = nn.Linear(hidden_dim, hidden_dim, bias=False)
            self.consumer_to_species = nn.Linear(hidden_dim, hidden_dim, bias=False)
            self.prey_attention = DirectedEdgeAttention(hidden_dim, heads, dropout)
            self.consumer_attention = DirectedEdgeAttention(hidden_dim, heads, dropout)
        else:
            self.food_messages = DirectedMeanMessages(hidden_dim)
        self.genus_to_species = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.family_to_species = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.genus_self = nn.Linear(hidden_dim, hidden_dim)
        self.family_self = nn.Linear(hidden_dim, hidden_dim)
        self.species_to_genus = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.species_to_family = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.species_norm = nn.LayerNorm(hidden_dim)
        self.genus_norm = nn.LayerNorm(hidden_dim)
        self.family_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        graph: WebGraph,
        species: torch.Tensor,
        genus: torch.Tensor,
        family: torch.Tensor,
        genus_ids: torch.Tensor,
        family_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Update the hubs from their species, then the species from their prey, consumers and hubs."""
        # Mean species state of every genus and family hub (PyG scatter), separately for every query.
        genus_mean = scatter(species, genus_ids, dim=1, dim_size=genus.shape[1], reduce="mean")
        family_mean = scatter(species, family_ids, dim=1, dim_size=family.shape[1], reduce="mean")
        genus_next = self.genus_norm(F.relu(self.genus_self(genus) + self.species_to_genus(genus_mean)) + genus)
        family_next = self.family_norm(F.relu(self.family_self(family) + self.species_to_family(family_mean)) + family)
        if self.attention:
            edge_index = graph.edge_index
            prey_messages = self.prey_to_species(self.prey_attention(species, edge_index))
            consumer_messages = self.consumer_to_species(
                self.consumer_attention(species, edge_index, reverse=True)
            )
        else:
            prey_messages, consumer_messages = self.food_messages(graph, species)
        update = (
            self.species_self(species)
            + prey_messages
            + consumer_messages
            + self.genus_to_species(genus_next[:, genus_ids])
            + self.family_to_species(family_next[:, family_ids])
        )
        species_next = self.dropout(self.species_norm(F.relu(update) + species))
        return species_next, genus_next, family_next


class TaxonHubEncoder(nn.Module):
    """Query-conditioned R-GCN encoder whose taxon embeddings are fold-shared."""

    def __init__(
        self, node_feature_dim: int, num_genus: int, num_family: int, hidden_dim: int, num_layers: int,
        dropout: float, attention: bool = False, heads: int = 4,
    ) -> None:
        super().__init__()
        self.input = nn.Linear(node_feature_dim + 1, hidden_dim)
        self.genus_embedding = nn.Embedding(num_genus, hidden_dim)
        self.family_embedding = nn.Embedding(num_family, hidden_dim)
        self.layers = nn.ModuleList(
            TaxonHubLayer(hidden_dim, dropout, attention, heads) for _ in range(num_layers)
        )

    def forward(self, graph: WebGraph, consumers: torch.Tensor) -> torch.Tensor:
        try:
            genus_ids = graph.extra["genus_ids"]
            family_ids = graph.extra["family_ids"]
        except KeyError as error:
            raise ValueError("M6 graph is missing taxon hub IDs") from error
        if len(genus_ids) != graph.num_nodes or len(family_ids) != graph.num_nodes:
            raise ValueError("M6 taxon IDs must match the graph node count")
        species = flagged_input(self.input, graph.node_features, consumers)
        batch = len(consumers)
        genus = self.genus_embedding.weight[None].expand(batch, -1, -1)
        family = self.family_embedding.weight[None].expand(batch, -1, -1)
        for layer in self.layers:
            species, genus, family = layer(graph, species, genus, family, genus_ids, family_ids)
        return species


class TaxonHubLinkPredictor(QueryLinkPredictor):
    """M1 decoder operating on taxon-hub R-GCN species representations."""

    def __init__(self, encoder: TaxonHubEncoder, decoder: PairDecoder) -> None:
        super().__init__(encoder, decoder)
