import os
import tempfile

from sb3_contrib import MaskablePPO

from training.policy import BattleshipCNN


def _generate_model_card(repo_id, training_config: dict | None = None,eval_results: dict | None = None) -> str:
    lines = [
        "---",
        "library_name: stable-baselines3",
        "tags:",
        "  - reinforcement-learning",
        "  - battleship",
        "  - ppo",
        "  - maskable-ppo",
        "  - sb3-contrib",
        "  - custom-environment",
        "---",
        "",
        f"# Battleship PPO Agent — {repo_id}",
        "",
        "A MaskablePPO agent trained on a 10x20 Battleship board with custom",
        "T-shaped and Z-shaped ships using [sb3-contrib](https://sb3-contrib.readthedocs.io/).",
        "",
        "## Environment",
        "",
        "- **Board**: 10 columns x 20 rows",
        "- **Ships**: 10 ships including T-shaped Battleships and Z-shaped Carriers",
        "- **Observation**: 5-channel binary image (5, 20, 10)",
        "- **Action**: Discrete(200) with action masking (no repeat shots)",
        "",
    ]

    if training_config:
        lines.extend([
            "## Training Config",
            "",
            "| Parameter | Value |",
            "|-----------|-------|",
        ])
        for k, v in training_config.items():
            lines.append(f"| `{k}` | `{v}` |")
        lines.append("")

    if eval_results:
        lines.extend([
            "## Evaluation Results",
            "",
            "| Metric | Value |",
            "|--------|-------|",
        ])
        for k, v in eval_results.items():
            val = f"{v:.2f}" if isinstance(v, float) else str(v)
            lines.append(f"| {k} | {val} |")
        lines.append("")

    lines.extend([
        "## Usage",
        "",
        "```python",
        "from training.hub import load_model_from_hub",
        "",
        f'model = load_model_from_hub("{repo_id}")',
        "```",
        "",
    ])

    return "\n".join(lines)


def _inference_custom_objects() -> dict:
    return {
        "_last_obs": None,
        "_last_episode_starts": None,
        "_last_original_obs": None,
        "policy_kwargs": {
            "features_extractor_class": BattleshipCNN,
            "features_extractor_kwargs": {"features_dim": 256},
            "normalize_images": False,
            "net_arch": dict(pi=[128, 64], vf=[128, 64]),
        },
        "ep_info_buffer": None,
        "ep_success_buffer": None,
    }


def load_model_for_inference(model_path: str) -> MaskablePPO:
    return MaskablePPO.load(model_path, custom_objects=_inference_custom_objects())


def push_model_to_hub(
    model_path,
    repo_id,
    training_config: dict | None = None,
    eval_results: dict | None = None,
    vec_normalize_path: str | None = None,
    commit_message: str = "Upload trained Battleship PPO model",
) -> None:
    from huggingface_sb3 import push_to_hub as _hf_push
    from huggingface_hub import HfApi

    zip_path = model_path if model_path.endswith(".zip") else model_path + ".zip"
    if not os.path.exists(zip_path):
        raise FileNotFoundError(f"Model file not found: {zip_path}")

    filename = os.path.basename(zip_path)

    print(f"Pushing {filename} to {repo_id}...")
    _hf_push(
        repo_id=repo_id,
        filename=zip_path,
        commit_message=commit_message,
    )
    print(f"Model pushed to https://huggingface.co/{repo_id}")

    # Upload VecNormalize stats if present
    if vec_normalize_path and os.path.exists(vec_normalize_path):
        api = HfApi()
        api.upload_file(
            path_or_fileobj=vec_normalize_path,
            path_in_repo="vec_normalize.pkl",
            repo_id=repo_id,
            commit_message="Upload VecNormalize stats",
        )
        print("VecNormalize stats uploaded.")

    # Upload model card
    model_card = _generate_model_card(repo_id, training_config, eval_results)
    api = HfApi()
    with tempfile.NamedTemporaryFile(mode="w", suffix=".md", delete=False) as f:
        f.write(model_card)
        card_path = f.name
    try:
        api.upload_file(
            path_or_fileobj=card_path,
            path_in_repo="README.md",
            repo_id=repo_id,
            commit_message="Update model card",
        )
        print("Model card uploaded.")
    finally:
        os.unlink(card_path)


def load_model_from_hub(repo_id: str = "Hanks1234/battleship-ppo",filename: str = "final_model.zip",) -> MaskablePPO:
    from huggingface_sb3 import load_from_hub

    print(f"Loading model from {repo_id}/{filename}...")
    checkpoint = load_from_hub(repo_id=repo_id, filename=filename)
    model = load_model_for_inference(checkpoint)
    print("Model loaded successfully.")
    return model
