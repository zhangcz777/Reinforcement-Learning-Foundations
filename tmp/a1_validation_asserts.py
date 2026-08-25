import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

script = Path(__file__).parents[1] / "PPO/rlfromscratch/scripts/summarize_tb_logs.py"
spec = importlib.util.spec_from_file_location("summary", script)
module = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(module)

base = dict(
    status="ok",
    reward_mean_points=3,
    effective_step=100,
    run_timestamp="t",
    group="ppo_baseline",
    environment="Hopper-v5",
    setting="x",
    reward_mean_final=0.0,
    reward_mean_max=1.0,
    required_metrics_complete=True,
    nonfinite_metrics="",
    run_complete=True,
    formal_config_valid=True,
)
rows = [
    dict(base, seed=0, experiment_name="exp0", run_dir="short0", run_tier="short", reward_mean_final=1.0),
    dict(base, seed=0, experiment_name="exp0", run_dir="formal0", run_tier="formal", effective_step=200, reward_mean_final=3.0),
    dict(base, seed=1, experiment_name="exp1", run_dir="short1", run_tier="short", reward_mean_final=5.0),
    dict(base, seed=1, experiment_name="exp1-formal", run_dir="formal1", run_tier="formal", reward_mean_final=5.0),
    dict(base, seed=2, experiment_name="bad", run_dir="nan", run_tier="formal", status="nonfinite_metrics", nonfinite_metrics="reward_mean"),
]
selected = module.select_analysis_runs(pd.DataFrame(rows))
assert set(selected.run_dir) == {"formal0", "formal1"}
assert set(selected.valid_seed_count) == {2}
assert set(selected.final_reward_mean_across_seeds) == {4.0}
assert np.allclose(selected.final_reward_std_across_seeds, np.sqrt(2.0))
assert set(selected.final_reward_std_ddof) == {1}
assert set(selected.final_reward_std_defined) == {True}

curve0 = pd.DataFrame({"step": [0, 1], "value": [1.0, 3.0]})
curve1 = pd.DataFrame({"step": [0, 1], "value": [3.0, 7.0]})
_, _, single_std = module.aggregate_seed_curves({0: curve0})
assert np.isnan(single_std).all()
_, _, multi_std = module.aggregate_seed_curves({0: curve0, 1: curve1})
assert np.allclose(multi_std, [np.sqrt(2.0), np.sqrt(8.0)])

assert module.choose_metric(
    {"train/reward_mean": [(1, 2.0, 0.0)]},
    module.PPO_METRIC_ALIASES["reward_mean"],
    "test",
) == ("", [])

planned = pd.DataFrame(
    [{"experiment_name": "planned", "environment": "Hopper-v5", "seed": 0, "setting": "x", "source": "x"}]
)
short = pd.DataFrame([dict(base, seed=0, experiment_name="planned", run_dir="r", run_tier="short")])
missing_short = module.build_missing_runs(planned, short, Path("."))
assert "planned" in set(missing_short.experiment_name)
formal = short.copy()
formal.loc[0, "run_tier"] = "formal"
missing_formal = module.build_missing_runs(planned, formal, Path("."))
assert "planned" not in set(missing_formal.experiment_name)

print("ASSERT cell_formal_replacement=PASS")
print("ASSERT strict_test_no_train_fallback=PASS")
print("ASSERT nonfinite_run_excluded=PASS")
print("ASSERT sample_std_ddof1_and_defined_flag=PASS")
print("ASSERT curve_sample_std_and_single_seed_nan=PASS")
print("ASSERT missing_requires_completed_formal_finite_coverage=PASS")
