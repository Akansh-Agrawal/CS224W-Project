"""Taxonomy labels aligned with the release's internal node IDs.

The source release provides a taxon label and its taxonomic rank for each
node.  A species/genus-labelled node connects to its genus hub (the first
taxon token); a ``family+`` label connects to its provided higher-taxon hub.
The release does not supply a family assignment for every species, so missing
information deliberately maps to an ``<UNK>`` hub rather than being guessed.
"""

from __future__ import annotations

import functools
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.evaluation import EvaluationCase


RAW_ROOT = Path(__file__).resolve().parents[3] / "data/raw_zenodo/lucyvk-food_web_link_prediction-cc2c5e7/Real_Networks"
INPUT_ROOT = RAW_ROOT / "Input_Data_Disaggregated_Lifestage"
NODE_IDS_PATH = INPUT_ROOT / "node_ids.csv"
TAXON_RANKS_PATH = RAW_ROOT / "Data_PreProcessing_Code_Disaggregated_Lifestage/tax_nodes.csv"
UNK = "<UNK>"


@dataclass(frozen=True)
class TaxonContext:
    """Fold-local vocabularies; index zero is the unseen-taxon fallback."""

    genus_vocabulary: dict[str, int]
    family_vocabulary: dict[str, int]


def _make_vocabulary(labels: list[str]) -> dict[str, int]:
    return {label: index for index, label in enumerate([UNK, *sorted(set(labels) - {UNK})])}


@functools.lru_cache(maxsize=1)
def _node_taxonomy() -> dict[tuple[int, str], tuple[tuple[str, ...], tuple[str, ...]]]:
    """Return ``(genus labels, family labels)`` indexed by ``(web id, name)``."""
    node_ids = pd.read_csv(NODE_IDS_PATH, header=0, names=["row", "web", "taxon", "id"])
    ranks_frame = pd.read_csv(TAXON_RANKS_PATH, header=0, names=["taxon", "rank"])
    ranks = dict(zip(ranks_frame["taxon"], ranks_frame["rank"]))
    output: dict[tuple[int, str], tuple[tuple[str, ...], tuple[str, ...]]] = {}
    for web_name, group in node_ids.groupby("web", sort=False):
        group = group.sort_values("id")
        if not np.array_equal(group.id.to_numpy(), np.arange(len(group))):
            raise ValueError(f"taxonomy node IDs for {web_name!r} are not contiguous")
        genus, family = [], []
        for raw in group.taxon:
            raw = str(raw).strip()
            taxon = re.sub(r"_[^_]*$", "", raw).strip()
            rank = str(ranks.get(raw, "unclassified")).lower()
            first_token = taxon.split(maxsplit=1)[0].casefold() if taxon else ""
            genus.append(f"genus:{first_token}" if rank in {"species", "genus"} and first_token else UNK)
            family.append(f"family:{taxon.casefold()}" if rank == "family+" and taxon else UNK)
        # The numeric ID is encoded in every input folder name.  Resolve it
        # from node IDs only after the web-name mapping is supplied below.
        output[(web_name, "pending")] = (tuple(genus), tuple(family))
    return output


@functools.lru_cache(maxsize=1)
def _web_name_to_id() -> dict[str, int]:
    from src.evaluation.protocol import load_web_index

    index = load_web_index()
    return dict(zip(index.web_name, index.web_id))


def labels_for_web(web_id: int, web_name: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Taxon labels in exactly the same order as the graph's node IDs."""
    expected_id = _web_name_to_id().get(web_name)
    if expected_id != web_id:
        raise ValueError(f"taxonomy metadata mismatch for web {web_id}: {web_name!r}")
    try:
        return _node_taxonomy()[(web_name, "pending")]
    except KeyError as error:
        raise KeyError(f"taxonomy labels not found for web {web_id}: {web_name!r}") from error


def make_taxon_context(cases: list[EvaluationCase]) -> TaxonContext:
    """Build fold-local taxon vocabularies without inspecting held-out webs."""
    genus, family = [], []
    for case in cases:
        current_genus, current_family = labels_for_web(case.web_id, case.metadata["web_name"])
        genus.extend(current_genus)
        family.extend(current_family)
    return TaxonContext(_make_vocabulary(genus), _make_vocabulary(family))


def taxon_ids(web_id: int, web_name: str, context: TaxonContext) -> tuple[torch.Tensor, torch.Tensor]:
    """Map a web's labels to fold vocabulary IDs, with unseen values mapped to zero."""
    genus, family = labels_for_web(web_id, web_name)
    return (
        torch.tensor([context.genus_vocabulary.get(label, 0) for label in genus], dtype=torch.long),
        torch.tensor([context.family_vocabulary.get(label, 0) for label in family], dtype=torch.long),
    )
