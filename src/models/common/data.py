"""Food-web node feature loading."""

from __future__ import annotations

import numpy as np

from src.evaluation.protocol import INPUT_ROOT as DATA_ROOT



FEATURE_COLUMNS = (
    "log_mass",
    "mass_missing",
    "met_dead_organic_material",
    "met_detritus",
    "met_ectotherm_vertebrate",
    "met_endotherm_vertebrate",
    "met_heterotrophic_bacteria",
    "met_heterotrophic_fungi",
    "met_invertebrate",
    "met_other",
    "met_primary_producer",
    "mov_floating",
    "mov_flying",
    "mov_other",
    "mov_other_nonliving",
    "mov_sessile",
    "mov_swimming",
    "mov_walking",
)
LOG_MASS_INDEX = FEATURE_COLUMNS.index("log_mass")


def load_node_features(folder: str, web_id: int) -> np.ndarray:
    """Load traits into a canonical cross-web feature schema."""
    path = DATA_ROOT / folder / f"{web_id}_node_attr_list.txt"
    feature_index = {name: index for index, name in enumerate(FEATURE_COLUMNS)}
    rows = []
    with path.open() as node_file:
        header = next(node_file).split()[1:]
        columns = [feature_index.get(name) for name in header]
        for line in node_file:
            values = line.split()
            row = [0.0] * len(FEATURE_COLUMNS)
            for value, column in zip(values[1:], columns):
                if column is not None:
                    row[column] = float(value)
            rows.append(row)
    return np.asarray(rows, dtype=np.float32)
