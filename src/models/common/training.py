"""Masked-link pretraining, target-web adaptation, and scoring for batched models.

Every training signal is created by hiding a fresh share of the links a model is
allowed to see (a training web's pool, or a test web's visible links). The
final hidden test links of the shared evaluator never reach this module.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.evaluation.protocol import candidate_labels, web_metrics
from .graph import WebGraph


@dataclass(frozen=True)
class TrainingConfig:
    """Recipe shared by the transfer models (each model overrides only what it changes)."""

    steps: int = 3000  # maximum pretraining steps (one web per step)
    batch_consumers: int = 32  # consumer questions per step
    learning_rate: float = 2e-3  # AdamW, pretraining
    weight_decay: float = 1e-4
    warmup_steps: int = 0  # linear learning-rate warm-up; 0 = off
    pos_weight: float = 3.0  # BCE weight of a hidden (positive) link
    eval_every: int = 150  # steps between two validation scores
    patience: int = 6  # stop after this many validation scores without a gain
    adapt_steps: int = 100  # training steps on a test web's own visible links
    adapt_learning_rate: float = 5e-4
    adapt_batch_consumers: int = 32
    hide_fraction: float = 0.2  # share of the known links hidden as targets at each step
    min_adapt_links: int = 5  # no adaptation below this many visible links
    score_chunk: int = 64  # consumers scored per forward pass at test time


@dataclass
class WebRecord:
    """One web as a model sees it: traits plus the links it may train on."""

    web_id: int
    web_name: str
    node_features: np.ndarray
    edges: np.ndarray
    seed: int = 0  # split seed, so stored per-web inputs (e.g. B1 scores) can be found
    visible_level: str | None = None  # None = the 80% pool; f00/f05/f20/f50 in Setting 4
    targets: np.ndarray | None = None  # fixed training targets (M5 trains on the split B1 was fitted on)

    @property
    def num_nodes(self) -> int:
        return len(self.node_features)


# (web, the links the model may see) -> model inputs
GraphBuilder = Callable[[WebRecord, np.ndarray], WebGraph]


def hide_links(
    edges: np.ndarray, fraction: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Split known links into visible message-passing links and target links."""
    edges = np.asarray(edges, dtype=int).reshape(-1, 2)
    if len(edges) < 2:
        return edges, edges[:0]
    hidden_count = max(1, int(round(fraction * len(edges))))
    order = rng.permutation(len(edges))
    return edges[order[hidden_count:]], edges[order[:hidden_count]]


def masked_link_loss(
    logits: torch.Tensor,
    consumers: np.ndarray,
    num_nodes: int,
    visible: np.ndarray,
    targets: np.ndarray,
    pos_weight: float,
) -> torch.Tensor:
    """Weighted BCE over candidate pairs (not visible, not self) of each consumer.

    Every non-visible pair is scored: the hidden links are the positives and
    all other pairs are negatives (no negative sampling).
    """
    labels = torch.zeros(num_nodes, num_nodes)
    labels[targets[:, 0], targets[:, 1]] = 1.0
    mask = torch.ones(num_nodes, num_nodes)
    mask.fill_diagonal_(0.0)
    if len(visible):
        mask[visible[:, 0], visible[:, 1]] = 0.0
    consumer_index = torch.as_tensor(consumers, dtype=torch.long)
    batch_labels = labels[:, consumer_index].T.to(logits.device)
    batch_mask = mask[:, consumer_index].T.to(logits.device)
    losses = F.binary_cross_entropy_with_logits(
        logits, batch_labels, pos_weight=torch.tensor(pos_weight, device=logits.device), reduction="none"
    )
    return (losses * batch_mask).sum() / batch_mask.sum().clamp_min(1.0)


def training_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    web: WebRecord,
    build_graph: GraphBuilder,
    config: TrainingConfig,
    rng: np.random.Generator,
    batch_consumers: int,
) -> float:
    """One gradient step on one web with a fresh internal link split.

    A model may define ``training_loss(logits, consumers, num_nodes, visible,
    targets, config)`` to replace the masked BCE (e.g. M2's auxiliary term).
    """
    if web.targets is not None:
        visible, targets = web.edges, web.targets
    else:
        visible, targets = hide_links(web.edges, config.hide_fraction, rng)
    if len(targets) == 0:
        return float("nan")
    graph = build_graph(web, visible)
    num_nodes = graph.num_nodes

    # Half the batch is consumers with a target link, the rest uniform.
    target_consumers = np.unique(targets[:, 1])
    positive_count = min(len(target_consumers), batch_consumers // 2)
    consumers = np.concatenate(
        [
            rng.choice(target_consumers, positive_count, replace=False),
            rng.integers(0, num_nodes, batch_consumers - positive_count),
        ]
    )
    model.train()
    logits = model(graph, torch.as_tensor(consumers, dtype=torch.long))
    loss_function = getattr(model, "training_loss", None)
    if loss_function is not None:
        loss = loss_function(logits, consumers, num_nodes, visible, targets, config)
    else:
        loss = masked_link_loss(logits, consumers, num_nodes, visible, targets, config.pos_weight)
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return float(loss.item())


@torch.no_grad()
def score_logits(model: nn.Module, graph: WebGraph, chunk: int = 64) -> np.ndarray:
    """``(n, n)`` logits with rows prey and columns consumer."""
    model.eval()
    num_nodes = graph.num_nodes
    scores = np.zeros((num_nodes, num_nodes), dtype=np.float64)
    for start in range(0, num_nodes, chunk):
        consumers = torch.arange(start, min(num_nodes, start + chunk))
        scores[:, consumers.numpy()] = model(graph, consumers).cpu().double().numpy().T
    return scores


def score_probabilities(model: nn.Module, graph: WebGraph, chunk: int = 64) -> np.ndarray:
    """``(n, n)`` link probabilities, computed in float64 to avoid rank ties."""
    return 1.0 / (1.0 + np.exp(-score_logits(model, graph, chunk)))


def validation_ap(
    model: nn.Module,
    validation: list[tuple[WebRecord, np.ndarray, np.ndarray]],
    build_graph: GraphBuilder,
    chunk: int,
) -> float:
    """Mean AP over validation webs (their own pool and hidden links, never test webs)."""
    scores = []
    for web, visible, hidden in validation:
        candidates, labels = candidate_labels(web.num_nodes, visible, hidden)
        graph = build_graph(web, visible)
        scores.append(web_metrics(score_logits(model, graph, chunk), candidates, labels)["ap"])
    return float(np.mean(scores)) if scores else float("nan")


def pretrain(
    model: nn.Module,
    training_webs: list[WebRecord],
    validation: list[tuple[WebRecord, np.ndarray, np.ndarray]],
    build_graph: GraphBuilder,
    config: TrainingConfig,
    *,
    seed: int,
    log: Callable[[str], None] | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Pretrain on fold-training webs; early stopping on validation-web AP.

    Webs are drawn with probability proportional to their size. Without
    validation webs (Setting 1) the model trains for the full step budget.
    """
    if not training_webs:
        raise ValueError("pretraining requires at least one training web")
    torch.manual_seed(seed)
    rng = np.random.default_rng([seed, 11])
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    scheduler = None
    if config.warmup_steps:
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda step: min(1.0, (step + 1) / config.warmup_steps)
        )
    sizes = np.asarray([web.num_nodes for web in training_webs], dtype=float)
    probabilities = sizes / sizes.sum()
    history: dict[str, Any] = {"validation": [], "best_step": config.steps, "best_val_ap": None}
    best_ap, best_state, bad_rounds = -1.0, None, 0
    losses: list[float] = []
    started = time.time()
    for step in range(1, config.steps + 1):
        web = training_webs[int(rng.choice(len(training_webs), p=probabilities))]
        losses.append(
            training_step(model, optimizer, web, build_graph, config, rng, config.batch_consumers)
        )
        if scheduler is not None:
            scheduler.step()
        if not validation or (step % config.eval_every and step != config.steps):
            continue
        ap = validation_ap(model, validation, build_graph, config.score_chunk)
        mean_loss = float(np.nanmean(losses[-config.eval_every :]))
        history["validation"].append({"step": step, "loss": mean_loss, "val_ap": ap})
        if log is not None:
            log(f"step {step} loss {mean_loss:.4f} val AP {ap:.4f} ({time.time() - started:.0f}s)")
        if ap > best_ap:
            best_ap, best_state, bad_rounds = ap, copy.deepcopy(model.state_dict()), 0
            history["best_step"], history["best_val_ap"] = step, ap
        else:
            bad_rounds += 1
            if bad_rounds >= config.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    history["seconds"] = round(time.time() - started, 1)
    history["final_train_loss"] = float(np.nanmean(losses[-config.eval_every :]))
    return model, history


def adapt(
    pretrained_model: nn.Module,
    web: WebRecord,
    build_graph: GraphBuilder,
    config: TrainingConfig,
    *,
    seed: int,
) -> nn.Module:
    """Fine-tune a copy on the target web's visible links only (M1 adaptation).

    With fewer than ``min_adapt_links`` visible links (e.g. zero-shot Setting 4)
    the pretrained model is returned unchanged.
    """
    model = copy.deepcopy(pretrained_model)
    if config.adapt_steps < 1 or len(web.edges) < config.min_adapt_links:
        return model
    torch.manual_seed(seed)
    rng = np.random.default_rng([seed, web.web_id, 31])
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.adapt_learning_rate, weight_decay=0.0)
    for _ in range(config.adapt_steps):
        training_step(
            model, optimizer, web, build_graph, config, rng, config.adapt_batch_consumers
        )
    return model
