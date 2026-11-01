# B2: SEAL-style subgraph link prediction

B2 is based on Zhang and Chen's 2018 SEAL framework: each candidate link is represented by a local enclosing subgraph, then classified by a GNN.

## Upstream reference

The unmodified official Python reference files are stored in `upstream/`:

- `Main.py`: experiment orchestration.
- `util_functions.py`: enclosing-subgraph extraction and structural labeling helpers.
- `README.md`: original installation and usage instructions.

Source: <https://github.com/muhanzhang/SEAL/tree/master/Python>

The original reference depends on an older external DGCNN implementation and does not use this project's fixed splits or shared evaluator. It is retained for attribution and method reference only. Project-native B2 code will be added outside `upstream/` and will use `src.evaluation`.

## Project-native components

- `subgraph.py`: extracts a directed h-hop enclosing subgraph using only visible edges.
- `labeling.py`: computes SEAL's Double-Radius Node Labels (DRNL) and explicit source/target role features.

These components do not receive hidden test-link labels.

- `training.py`: creates internal positive examples from visible links, samples noisy unknown negatives, and fits the local directed subgraph GNN in `model.py`.
- `model.py`: directed message-passing subgraph classifier.

## Reference

M. Zhang and Y. Chen, "Link Prediction Based on Graph Neural Networks," NeurIPS 2018.
