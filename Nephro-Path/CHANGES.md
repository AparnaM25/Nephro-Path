# Source audit and cleanup

This package is a cleaned copy of the uploaded Nephro-path ZIP; it is not a verbatim reproduction of the original experiments.

- `mil_model_v6.py`: original V6 model preserved byte-for-byte.
- `feature_extraction.py`: original ResNet50 V1 pretrained backbone, ImageNet normalization, and batch size 32; added CLI paths and basic HDF5 validation.
- `mil_dataset_v6.py`: retained per-slide normalization and 384-patch cap; evaluation sampling is now seeded and repeatable. Non-finite features fail explicitly.
- `split_dataset.py`: generates development and separate holdout manifests. Original `v6.ipynb` linked `all_slide_labels.csv` to `full_slide_labels.csv`; without original manifests, overlap with the test set cannot be ruled out. Training and testing now reject identical slide paths across supplied manifests, and shared patient IDs when provided. Group-stratified splits are used if a patient ID column exists. Duplicate aliases or undetected related slides still require manual provenance checks.
- `mil_train_5fold_v6.py`: preserves V6 training hyperparameters (40 epochs, AdamW, LR 3e-5, weight decay 1e-3, entropy weight 0.01, early stopping 7, gradient clipping 5), now computes weights from the training fold and sets random seeds. These changes and deterministic evaluation may change results.
- `mil_v6_ablation.py`: preserves original component switches; exposes full model and all four variants through a shared CV loop. Original ablation used unnormalized attention entropy, unlike the main V6 training script, and separate feature folder paths. New ablations use normalized entropy and consistent settings. Historical scores are not claimed as outputs of the new loop.
- `mil_test_ensemble_v6.py`: requires all five state-dict checkpoints, averages softmax outputs and saves metrics and plots.
- `mil_demo.py`: imports shared model rather than defining a duplicate; all five checkpoints required. Sharing disabled by default; rejects invalid feature arrays and uses all patches as in the old demo.
- `attention_heatmap.py`: refactored from the original Heatmap notebook. Uses actual V6 fusion and per-slide normalization, and supports ensemble or single-fold attention. Original notebook reconstructed predictions using attention-only pooling, without training normalization. It used one fold and displayed slide identifiers. The updated attention view does not reproduce those precise historical images or probabilities. The original three-class comparison grid is not included verbatim; individual top-K grids can be generated for each slide. Attention is relative weighting, not pathology confirmation.
- `notebooks/`: rewritten as small portable launch notebooks. All original outputs, Drive IDs, slide identifiers and hardcoded personal paths removed. Original notebooks remain in the user's source ZIP.
- Final preprocessing script was not in the uploaded ZIP; see `preprocessing/README.md`.
- No real data, original checkpoints, or real CSV labels are included. No clinical validation or replication claim is made.

## Verification of this package

All Python files and notebook code cells parsed successfully. Five manifest/split unit tests passed (synthetic data only). Two PyTorch-based tests were skipped because PyTorch was unavailable in the review environment. The feature extractor, model training, trained-checkpoint inference, Gradio app, and medical-image heatmaps were not executed. The model source was confirmed byte-identical to the uploaded source. The original reported metrics have not been reproduced.
