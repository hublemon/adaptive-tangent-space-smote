# Comparators re-implemented for the experiments

## Simplicial SMOTE (re-implementation)

`baselines/simplicial.py` re-implements Algorithm 1 of Kachan, Savchenko and
Gusev, "Simplicial SMOTE: Oversampling Solution to the Imbalanced Learning
Problem" (KDD 2025, [arXiv:2503.03418](https://arxiv.org/abs/2503.03418)) from
the paper's text. The authors' repository
(`github.com/oleg-kachan/simplicial-smote-kdd25`) was empty on 2026-11-20, so
there was no reference code to compare with. Results from this module are
labelled "Simplicial SMOTE (re-implementation)" everywhere and must not be read
as results of the authors' implementation.

What the paper specifies and this module follows:

1. a k-nearest-neighbour graph on the minority rows;
2. the p-skeleton of its clique complex and its maximal simplices;
3. simplices drawn uniformly with replacement;
4. barycentric coordinates from Dirichlet(1, …, 1), and the corresponding
   convex combination of the simplex vertices.

Where the paper is silent or inconsistent, this module chooses:

| Point | Paper | Here |
| --- | --- | --- |
| Symmetrisation of the kNN relation | "(symmetrized)", rule not given | union: adjacent if either row is among the other's k nearest |
| Meaning of p | arity, simplex dimension and clique size in different places | simplex dimension (`max_simplex_dim`): a p-simplex has p + 1 vertices |
| Defaults | none; k and p tuned per dataset by nested cross-validation | `k_neighbors=5`, `max_simplex_dim=3`, not tuned |
| Clique enumeration | algorithm not stated | Bron–Kerbosch with pivoting; maximal cliques larger than p + 1 contribute all their (p + 1)-subsets, duplicates removed |
| Very large cliques | not discussed | above 2,000,000 enumerated simplices, subsets of large cliques are drawn lazily and `diagnostics_["exact"]` is `False` |
| Amount | balance the classes | `sampling_strategy` as in the other samplers |
| Variants | Borderline, Safe-level and ADASYN variants | not implemented |

Because the paper tunes k and p per dataset and this module does not, a
difference from the paper's reported numbers is expected and says nothing about
the method itself.

The arms G1 and G2 of this project (ambient simplices around an anchor) are
related but are not Simplicial SMOTE: they draw a random subset of an anchor's
neighbours instead of a clique of the neighbourhood graph.
