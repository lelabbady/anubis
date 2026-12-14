# anubis

Method-agnostic data, evaluation and visualisation for cross-dataset integration of
connectomics morphology (V1DD, MICrONS, ...). Named for the god who weighed hearts:
every integration method is scored on the same scale.

## Scope

| Repo | Holds |
|---|---|
| [polimorph](https://github.com/lelabbady/PoliMorph) and other methods we develop | the model only; depends on anubis |
| **anubis** | shared code: metrics, clustering, data loading, plotting, adapters for published methods |
| paper repos (e.g. v1dd-microns-alignment) | analyses and figures for one manuscript |

The dependency runs one way: methods import anubis, anubis never imports a method.

## Modules

| Module | What it does |
|---|---|
| `anubis.metrics` | integration metrics (iLISI, cLISI, ASW, NMI/ARI, kNN purity), batch-mixing panel, per-label silhouette |
| `anubis.structure_metrics` | structure preservation: kNN recall, trustworthiness, centroid geometry, distance correlation |
| `anubis.effect_size` | one-vs-rest Cohen's d per (feature, cell type), with standard errors and a summary figure |
| `anubis.consensus` | kNN graphs, Leiden co-clustering, consensus labels, agreement scores |

## Setup

```bash
uv sync
poe test
```
