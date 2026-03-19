from __future__ import annotations

import argparse
import os
import sys


THIS_DIR = os.path.dirname(os.path.abspath(__file__))
RL_ROOT = os.path.dirname(THIS_DIR)
if RL_ROOT not in sys.path:
    sys.path.insert(0, RL_ROOT)

from training.hub import download_checkpoint_from_hub


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Resolve a Hugging Face Hub RL checkpoint to a local file path",
    )
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--filename", default="final_model.zip")
    args = parser.parse_args()

    checkpoint = download_checkpoint_from_hub(
        repo_id=args.repo_id,
        filename=args.filename,
        verbose=False,
    )
    print(checkpoint)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
