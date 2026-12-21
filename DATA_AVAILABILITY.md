# Data and code availability

The repository provides the research code, configuration records, sample-accounting files, event mappings and fold assignments, saved model predictions, statistical outputs, and annotation summaries supporting the VIRCON-ERT study.

**Repository:** https://github.com/Mahamangai/VIRCON-ERT-Reproducibility

**Latest archived software (v1.3.0):** https://doi.org/10.5281/zenodo.25423673

**Archived software (all versions):** https://doi.org/10.5281/zenodo.23752634

## Dataset inputs

CrisisBench and HumAID source datasets are distributed by their original providers and are not included as full raw-message datasets here. The prepared experimental train/test files were filtered inputs rather than necessarily the unmodified publisher partitions. Input hashes are supplied under `data_provenance/` to support matching legally obtained inputs with the experiment records.

The released results include text-free prediction tables and manual-audit result files. Version v1.2.0 additionally includes Turkey–Syria 2023 external-event three-model comparisons, paired bootstrap, inference benchmarks, false-request/error analyses, and cleaned Kaggle notebooks under `results/external_turkey_syria_2023/` and `notebooks/`. Rights to underlying social-media messages and any annotations remain subject to their source conditions.

The [multi-event operational validation supplement](results/external_operational_validation/README.md) contains aggregate tables, figures and analysis metadata. Source messages, row-level scores and annotations, and the companion notebook for this supplement are maintained privately pending review.

The [nested event evaluation supplement](results/nested_event_evaluation/README.md) releases the protocol, fold-level selection evidence and aggregate results. Source messages, row-level predictions and checkpoints for this supplement are maintained in the run archive.

The [validation evidence supplement](results/validation_evidence/README.md) provides aggregate results and protocol records for ablation, retraining, sparse reconciliation and CPU timing.

## Reproducibility scope

`python scripts/verify_saved_results.py` recalculates selected reported numerical metrics from the archived predictions. The continuous-integration workflow also validates the tracked artifact checksums and selected CSV headers. These checks do not constitute independent complete retraining of the neural models from scratch. The notebooks document the historical Colab experiments and may require local data, pretrained-model downloads, and environment updates for a clean retraining attempt.
