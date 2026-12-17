# Local configuration

The portable verifier takes a configurable folder and only uses the Python standard library.

    python scripts/verify_results.py --results results

To run the isolated selector unit tests with the pinned dependencies available:

    python -B -m unittest discover -s tests -p "test_*.py"

Select the matching PyTorch distribution for your machine. The full generation pipeline still needs path migration for the pinned model snapshot, benchmark manifests and output logs. No private assets are bundled. See [reproduction](docs/REPRODUCIBILITY.md) and [study settings](configs/public_study.json).
