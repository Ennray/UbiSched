"""Load the selected FV037 checkpoint and check only development scenarios."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "FV037_22_Business_Scheduling_20261211"
sys.path.insert(0, str(PACKAGE / "scripts"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--cases", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.cases <= 100:
        parser.error("cases must be between 1 and 100")
    import torch
    from civil_train import CONFIG, CONFIG_HASH, SCHEMA, setup, evaluate, save
    checkpoint = PACKAGE / "model/FV037_selected_best.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state["schema"] != SCHEMA or state["workflow_sha256"] != CONFIG_HASH:
        raise ValueError("Checkpoint and FV037 configuration differ")
    settings, policy, _, _, _ = setup(args.device, state["seed"], state["architecture"], False)
    policy.actor.load_state_dict(state["actor"], strict=True)
    policy.critic.load_state_dict(state["critic"], strict=True)
    start = CONFIG["case_split"]["development_start"] + 100
    seeds = range(start, start + args.cases)
    args.output.mkdir(parents=True, exist_ok=False)
    comparison = {}
    for name, method in [("ubisched_guarded", "guarded_actor"), ("rule_guard", "rule_guard"),
                         ("actor", "actor"), ("edf", "edf"), ("eft", "eft")]:
        result = evaluate(policy, settings, seeds, method)
        comparison[name] = result
        print(name, "on_time=%.4f" % result["deadline_met_rate"],
              "response_s=%.2f" % result["mean_response_s"], flush=True)
    save(args.output / "development_comparison.json", {
        "methods": comparison, "case_start": start, "cases": args.cases,
        "selected_episode": state["adaptation_episodes"],
        "development_only": True, "test_used_for_selection": False,
        "actual_UE_results": False, "device": args.device})


if __name__ == "__main__":
    main()
