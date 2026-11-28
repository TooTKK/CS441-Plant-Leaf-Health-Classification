# Image files are shared separately

The prepared archives are named `training_validation.zip` and `independent_test_candidates.zip`.

Extract both into the same parent folder to obtain `leaf-health-dataset/`, then supply this folder as `--data-root` to the verifier. Archive download links have not yet been hosted online; ask the project team for the files. Do not assume these local filenames are public URLs.

The archives contain actual images and their metadata. This GitHub repository stores only manifests and documentation, not image files. Keep `test_pending_review/` separate from training and validation. Do not train or tune hyperparameters using it.

Check source-specific image licenses before redistribution. Do not commit large archives or unknown-license photos to this repository.
