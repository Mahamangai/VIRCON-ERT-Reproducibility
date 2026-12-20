# Nested same-corpus event evaluation

Five canonical-event outer folds yield out-of-fold predictions for 67,243 CrisisBench messages across 50 events. Two inner validation folds per outer fold select a VIRCON-ERT variant by pooled eleven-class macro F1. Each fit excludes the outer evaluation fold. The selected variant is refit using all outer-training messages, then compared on identical outer-fold messages with fine-tuned DistilBERT, CT-M1, and a project adaptation of the [causal comparator](https://aclanthology.org/2025.findings-ijcnlp.2/). The adaptation uses broad disaster-type information and dedicated text processing. The study uses the historical CrisisBench corpus and a candidate family informed by prior development.

| Model | Pooled macro F1 | Accuracy |
| --- | ---: | ---: |
| VIRCON-ERT (nested selection) | 0.4732 | 0.7595 |
| Fine-tuned DistilBERT | 0.4672 | 0.7519 |
| CT-M1 | 0.5012 | 0.7599 |
| Causal comparator adaptation | 0.4721 | 0.7763 |

The full variant was selected for folds 1, 2, 3 and 5. Fold 4 selected the variant without contrastive regularization. Paired event-cluster bootstrap intervals describe event-sampling uncertainty at the recorded seed. The intervals are unadjusted, and all three Holm-adjusted p-values exceed 0.05. CT-M1 had the highest observed macro F1.

- [Protocol](protocol.json) records the label mapping, fold roles, loss weights, model revisions and analysis settings.
- [Inner selection scores](inner_selection_scores.csv) and [chosen variants](chosen_variants.csv) document the fold-level choices.
- [Model comparison](model_comparison.csv), [paired event-cluster statistics](paired_event_cluster_results.csv), and [per-event results](per_event_paired_results.csv) contain the aggregate evidence.
- The [archived fold assignment](../../data_provenance/event_disjoint_fold_assignment.csv) records the event membership used by the protocol.

This supplement contains aggregate evidence. Recomputing the full metrics and intervals from individual predictions requires the underlying run archive. The [external operational evaluation](../external_operational_validation/README.md) reports a separate request-screening task. Cite this supplement by Git commit. The v1.3.0 Zenodo record identifies an earlier archived snapshot.
