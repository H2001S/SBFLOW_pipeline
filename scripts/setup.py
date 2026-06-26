"""One-time setup: install dependencies and download ML models."""

import subprocess
import sys


def main():
    print("=== Installing Python dependencies ===")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-e", ".[dev]"])

    print("\n=== Downloading SPLADE sparse embedding model (532 MB, one-time) ===")
    from fastembed import SparseTextEmbedding

    SparseTextEmbedding(model_name="prithivida/Splade_PP_en_v1")
    print("SPLADE model cached successfully.")

    print("\n=== Setup complete ===")
    print("Start the backend with: uvicorn api.main:app --reload")


if __name__ == "__main__":
    main()
