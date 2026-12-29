# ObsCast

Independent NumPy and PyTorch components for structural guidance, topological information encoding (TIE), and mask-conditioned fusion. The package ends at the fused representation. It contains no forecasting backbone, adapters, prediction head, dataset, fitted weights or training loop.

## Install and verify

From this directory, run `python -m pip install .` and `python -m unittest discover -s tests -v`. Tests use small synthetic inputs. No network access or GPU is needed once dependencies are installed.

## Interface

Use a fixed sensor order throughout. B denotes windows, L history steps, N sensors and D hidden width. A one in a mask means observed. Sensor and expert indices start at zero.

| Component | Input | Output |
| --- | --- | --- |
| `reference_graph(distances, k=None)` | All-pairs shortest-path distances [N,N] | Binary symmetric union of nearest-neighbor links. Default k is floor(log2 N) |
| `build_tree(G, height=2)` | Reference adjacency, height 2 or 3 | Fixed TreeLayout |
| `spatial_groups(tree)` | TreeLayout | One root-child index per sensor [N] |
| `tie_scores(G, tree)` | Reference graph and tree | NumPy [N,3] in Tree, Leaf, Path order. Use standardize=False for raw scores |
| `TIEEmbedding(D)` | Three scores per source | Shared embedding [N,D] |
| `WindowGap(G, tree)` | Original-unit readings and mask [B,L,N] | Absolute coding gap in bits [B] |
| `mask_features(mask, neighbors)` | Mask [B,L,N], binary neighborhoods [N,N] | Local missingness and two coverage sequences [B,N,1+2L] |
| `MaskRouter(features)` | Mask features [B,N,features] | Rectified logits [B,N,2], temporal first |
| `guidance_target(logits, gap, strength)` | Rectified logits, gaps and nonnegative strength | Detached target probabilities [B,N,2] |
| `guidance_loss(logits, gap, strength)` | Same inputs | KL(target ‖ router), summed by sensor and averaged by window |
| `ExpertFusion(D, temporal_indices, tree)` | Two aligned [B,N,D] states and rectified logits | Fused states [B,N,D] |

### Fixed topology

Supply a loop-free unweighted reference graph without isolated vertices. For an existing hierarchy, `TreeLayout.from_groups([[[0], [1]], [[2], [3]]], 4)` represents two communities with two leaves each. Automatic construction merges adjacent blocks, contracts eligible blocks by minimum coding loss, and at height three compares savings per leaf and per root child. Ties use index order.

Sparse TIE scoring reuses fixed-tree block statistics. Isolation assigns a unit loop. Tree uses the new volume, Leaf keeps the original denominator and excludes the isolated leaf, and Path uses depth-weighted ancestor changes. Tree and Path use within-community population statistics with network fallback for singletons. Leaf uses network statistics. A constant coordinate centers to zero.

### Window targets and inference

Masked readings are zeroed before nonnegative normalization. Similarity selection counts the diagonal among the two ranked entries. Undirected pairs are included once and only isolated sensors receive unit loops. The dense window computation materializes [B,N,N] tensors.

The adjustment is strength times tanh of the absolute gap. It reduces the spatial target logit down to zero, leaving the temporal logit fixed. At inference only the mask router supplies fusion weights. Neither readings nor the gap are router inputs. WindowGap is a separate, optional target-side module.

### Scope

This is a modular reference implementation. The temporal assignment is supplied as consecutive integer indices, independent of the tree. Spatial assignment is derived from the tree. The included mask feature layout, linear TIE projection and two-layer expert networks are replaceable implementation choices. The package makes no claim to reproduce fitted experimental checkpoints. The tests check mathematical identities and module behavior.

## Related project

[HD-TTS](https://github.com/marshka/hdtts) is maintained separately by Ivan Marisca, Cesare Alippi and Filippo Maria Bianchi. ObsCast Core does not depend on or redistribute its source code.
