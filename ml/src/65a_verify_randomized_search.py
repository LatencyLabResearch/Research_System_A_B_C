
import ast
import json
from pathlib import Path

from sklearn.model_selection import ParameterSampler


SCRIPT_PATH = (
    Path(__file__).resolve().parent
    / "65_hyperparameter_tuning_v2.py"
)

# Extract the actual search spaces without
# executing the full training script.

tree = ast.parse(
    SCRIPT_PATH.read_text(encoding="utf-8-sig")
)

search_spaces = None

for node in tree.body:

    if isinstance(node, ast.Assign):

        for target in node.targets:

            if (
                isinstance(target, ast.Name)
                and target.id == "SEARCH_SPACES"
            ):

                search_spaces = ast.literal_eval(
                    node.value
                )

if search_spaces is None:
    raise ValueError("SEARCH_SPACES not found")


BASELINES = {

    "random_forest": {
        "n_estimators": 60,
        "max_depth": 10,
        "min_samples_leaf": 5,
        "min_samples_split": 2,
        "max_features": 1.0,
    },

    "xgboost": {
        "n_estimators": 300,
        "max_depth": 5,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
    },
}


for algorithm, space in search_spaces.items():

    print("\n" + "=" * 70)
    print(algorithm.upper())
    print("=" * 70)

    sampled = ParameterSampler(
        space,
        n_iter=9,
        random_state=42,
    )

    trials = []

    for parameters in sampled:

        if all(
            BASELINES[algorithm].get(key) == value
            for key, value in parameters.items()
        ):
            continue

        trials.append(parameters)

        if len(trials) == 8:
            break

    assert len(trials) == 8

    assert len({
        json.dumps(p, sort_keys=True)
        for p in trials
    }) == 8

    for index, parameters in enumerate(trials, 1):

        print(f"\nT{index:02d}")

        print(
            json.dumps(
                parameters,
                indent=4,
            )
        )

    print("\nHYPERPARAMETER COVERAGE")

    for parameter, possible_values in space.items():

        selected_values = {
            trial[parameter]
            for trial in trials
        }

        print(
            parameter,
            ":",
            len(selected_values),
            "/",
            len(possible_values),
            "|",
            sorted(
                selected_values,
                key=str,
            ),
        )

print("\nRandomized search preview completed.")
