"""Shared GNN code for M0, M1, M2, M5, M6, their GAT variants and the ablations.

data.py         species traits in one fixed 18-column layout
graph.py        model inputs (WebGraph) built from traits and visible links only
layers.py       PyG message-passing layers, the two encoders and the pair decoder
training.py     masked-link loss, pretraining with early stopping, adaptation, scoring
spec.py         ModelSpec: what the runner needs to build, train and score one model
adapter.py      turns a trained model into a scorer for the shared evaluator
checkpoints.py  loads fold checkpoints saved before the switch to PyG layers
runner.py       command-line runner: one job per (setting, split seed, fold)
results_io.py   job locks, result rows and summary tables on disk
"""
