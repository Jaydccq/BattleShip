"""Initialize DRQN from DAgger best model's CNN weights, then train with R2D2."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from sb3_contrib import MaskablePPO
from training.drqn_network import DRQN


def transfer_cnn_weights(dagger_path: str, save_path: str, device: str = "cpu"):
    """Transfer CNN weights from DAgger SB3 model to DRQN."""
    print(f"Loading DAgger model from {dagger_path}...")
    sb3_model = MaskablePPO.load(dagger_path, device=device)
    sb3_cnn = sb3_model.policy.features_extractor.state_dict()

    print(f"Creating DRQN...")
    drqn = DRQN()
    drqn_encoder = drqn.encoder.state_dict()

    # Verify all keys match
    sb3_keys = set(sb3_cnn.keys())
    drqn_keys = set(drqn_encoder.keys())
    assert sb3_keys == drqn_keys, f"Key mismatch: SB3={sb3_keys - drqn_keys}, DRQN={drqn_keys - sb3_keys}"

    # Transfer
    drqn.encoder.load_state_dict(sb3_cnn)
    transferred = len(sb3_cnn)
    print(f"  Transferred {transferred} CNN parameter tensors")

    # Save full DRQN checkpoint
    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
    torch.save({
        "model_state_dict": drqn.state_dict(),
        "source": "dagger_cnn_transfer",
        "dagger_path": dagger_path,
    }, save_path)
    print(f"  Saved DRQN to {save_path}")

    # Verify
    drqn2 = DRQN()
    drqn2.load_state_dict(torch.load(save_path, weights_only=True)["model_state_dict"])
    for k in sb3_cnn:
        assert torch.equal(drqn2.encoder.state_dict()[k], sb3_cnn[k]), f"Mismatch at {k}"
    print("  Verification passed")

    return save_path


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--dagger_path", default="/root/autodl-tmp/dagger_finetune/dagger_best")
    p.add_argument("--save_path", default="/root/autodl-tmp/drqn_from_dagger/init_model.pt")
    args = p.parse_args()
    transfer_cnn_weights(args.dagger_path, args.save_path)
