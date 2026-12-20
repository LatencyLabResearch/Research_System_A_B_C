from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd


results = []

for trial, directory in enumerate(sys.argv[1:], start=1):

    root = Path(directory)

    actual = pd.concat(
        [
            pd.read_csv(
                file,
                usecols=[
                    "request_id",
                    "response_time_ms"
                ],
                dtype={"request_id": str}
            )
            for file in root.glob("actual_instance*.csv")
        ],
        ignore_index=True
    )

    predictions = []

    with (root / "predictions.jsonl").open(
        encoding="utf-8-sig"
    ) as handle:

        for line in handle:

            record = json.loads(line)

            if str(record.get("prediction_success")) != "1":
                continue

            predictions.append({
                "request_id": record["request_id"],
                "predicted_ms": float(record["prediction_ms"])
            })

    matched = actual.merge(
        pd.DataFrame(predictions),
        on="request_id",
        how="inner",
        validate="one_to_one"
    )

    y = matched["response_time_ms"].to_numpy(
        dtype=float
    )

    pred = matched["predicted_ms"].to_numpy(
        dtype=float
    )

    error = pred - y

    baseline_rmse = np.std(y, ddof=0)

    rmse = np.sqrt(np.mean(error ** 2))

    r2 = 1 - (
        np.sum(error ** 2) /
        np.sum((y - y.mean()) ** 2)
    )

    results.append({

        "Trial": trial,

        "MatchedRecords": len(matched),

        "ActualMeanMs": y.mean(),

        "PredictedMeanMs": pred.mean(),

        "ActualSDMs": np.std(y, ddof=0),

        "PredictedSDMs": np.std(pred, ddof=0),

        "MeanBiasMs": error.mean(),

        "MAE": np.abs(error).mean(),

        "RMSE": rmse,

        "ConstantMeanBaselineRMSE": baseline_rmse,

        "R2": r2

    })


summary = pd.DataFrame(results)

print(summary.round(4).to_string(index=False))

summary.to_csv(
    Path(sys.argv[2]) / "trial_prediction_diagnostics.csv",
    index=False
)