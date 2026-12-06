"""Step 4 freeze manifest (artifacts/step3b-stabilisation/FREEZE.md).

Records, BEFORE any held-out evaluation: the SHA-256 of every frozen checkpoint and development unit that
Step 4 evaluates, the code hashes, the chosen configs and the held-out specs. Refuses to overwrite an existing
manifest. Run from the CoHeal folder:  ..\\.venv\\Scripts\\python.exe experiments\\make_step4_freeze.py
"""
from hashlib import sha256
import json
from pathlib import Path

from coheal.scenarios import architecture_c2 as c2
from coheal.scenarios import stabilisation as st

ROOT = Path("artifacts/step3b-stabilisation")
MAIN = ("QMIX", "MATRA_ADAPTED", "COHEAL_QMIX", "GDRR_IMMORTAL", "GDRR_ON_R1")
EIGHT = (7, 19, 31, 43, 59, 71, 83, 97)
SIX = EIGHT[:6]
# (held-out suite, setting, arms, seeds): every chosen-config development unit, nothing else.
PLAN = [("base_h", "R", MAIN + tuple(st.ABLATIONS), EIGHT),
        ("base_h", "A", MAIN, SIX), ("base_h", "B", MAIN, SIX), ("base_h", "C2", MAIN, SIX),
        ("c1_h", "R", MAIN + ("GDRR_REPLICATED", "GDRR_PROTECTED_TL") + tuple(st.ABLATIONS), EIGHT),
        ("d_h", "C2", st.D_ARMS, EIGHT), ("d_h", "R", st.D_ARMS, EIGHT)]


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def main() -> None:
    out = ROOT / "freeze_step4.json"
    if out.exists():
        raise SystemExit(f"{out} exists; the freeze is written once")
    choice = json.loads((ROOT / "stage1_choice.json").read_text(encoding="utf-8"))
    units = []
    for suite, setting, arms, seeds in PLAN:
        parent = st.parent_suite(suite)
        for arm in arms:
            config = st.chosen_config(choice, arm)
            for seed in seeds:
                unit = st.unit_path(ROOT, parent, setting, arm, config, seed)
                checkpoint = ROOT / f"{parent}-{setting}" / "checkpoints" / f"{arm}-{config}-seed{seed}.pt"
                units.append({"heldout_suite": suite, "setting": setting, "arm": arm, "config": config,
                              "seed": seed, "unit_sha256": digest(unit), "checkpoint_sha256": digest(checkpoint)})
    src = Path(st.__file__).resolve().parents[1]
    code = sorted(set(st.CODE_FILES) | set(c2.CODE_FILES) | {"cli.py"})
    manifest = {
        "written_before_any_heldout_evaluation": True,
        "plan": [{"suite": s, "setting": t, "arms": list(a), "seeds": list(n)} for s, t, a, n in PLAN],
        "heldout_suites": {name: {"parent": parent, "scenario_seed": seed,
                                  "evaluation_cases": st.HELDOUT_EVAL_CASES}
                           for name, (parent, seed) in st.HELDOUT.items()},
        "c2_heldout": {"base_seed": c2.HELDOUT_BASE_SEED, "sizes": [12, 24, 48],
                       "placement_policy": json.loads((ROOT / "c2" / "placement_policy.json").read_text()),
                       "placement_policy_sha256": digest(ROOT / "c2" / "placement_policy.json")},
        "evaluation_seed": st.make_spec("d_h", "R").evaluation_seed,
        "chosen_configs": {arm: v["chosen"] for arm, v in choice["arms"].items()},
        "stage1_choice_sha256": digest(ROOT / "stage1_choice.json"),
        "code_sha256": {name: digest(src / name) for name in code},
        "units": units,
    }
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"written": str(out), "units": len(units), "sha256": digest(out)}))


if __name__ == "__main__":
    main()
