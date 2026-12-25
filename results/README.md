# Experimental Results

This directory provides an index of the experimental results for *A Proactive Machine Learning Framework for Real-Time Web Application Performance Optimization*. The evaluation compares three containerised architectures: System A (static round-robin load balancing), System B (dynamic round-robin load balancing with reactive autoscaling), and System C (prediction-assisted routing and prediction-informed scaling).

The complete result archives contain request-level records, trial summaries, analysis outputs and figures. This index documents the retained evidence without duplicating large files or changing the original experimental implementation.

## 1. Scope of the evaluation

The research comprises distinct evaluation stages:

| Stage | Scope |
| --- | --- |
| Baseline experimentation | 23 individual- and combined-endpoint workload scenarios used to investigate Systems A and B and support data preparation and model development. |
| Offline model evaluation | Exploratory data analysis, feature selection, training-size and model comparisons, and evaluation of the frozen experimental XGBoost artifact. |
| Primary operational comparison | Nine retained runs: one execution for each architecture and each selected workload. |
| Supplementary steady-workload evaluation | A second System C EXP_19 execution investigating the negative steady-workload coefficient of determination. |
| Final repeatability evaluation | 27 retained operational runs: three architectures, three workloads and three trials per system–workload combination. |

The final 27-run evaluation includes the original nine primary runs, the supplementary System C EXP_19 run and 17 additional runs. The earlier runs are not counted again as independent observations.

## 2. Final experimental design

| Experiment | Workload | Virtual users | Duration | System A | System B | System C | Total runs |
| --- | --- | --- | --- | --- | --- | --- | ---|
| EXP_19 | Steady | 100 | 10 min | 3 | 3 | 3 | 9 |
| EXP_20 | Peak | Up to 500 | 10 min | 3 | 3 | 3 | 9 |
| EXP_21 | Burst | Up to 1,000 | 5 min | 3 | 3 | 3 | 9 |
| **Total** | | | | **9** | **9** | **9** | **27** |

Trial 1 corresponds to the original primary comparison. System C EXP_19 Trial 2 corresponds to the supplementary diagnostic evaluation. Each run used a freshly initialised database with 20 users and 10,000 orders. The executions were sequential, and a randomised run order was not documented. Identical workload scripts do not guarantee identical request sequences or counts.

## 3. Retained results and archive index

| Archived analysis file | Contents |
| --- | --- |
| `final_experiment_inventory.csv` | Inventory of the retained experimental executions. |
| `trial_data_integrity.csv` | Client and backend record counts and integrity observations. |
| `trial_performance.csv` | Individual trial-level client performance metrics for the 27 executions. |
| `performance_statistics.csv` | Descriptive performance statistics by architecture and workload. |
| `trial_ml.csv` | System C runtime prediction, availability and timing metrics across nine trials. |
| `ml_repeatability_statistics.csv` | Descriptive statistics for System C runtime model performance. |

These filenames are documented in Chapter 4 of the final thesis. The consolidated repeatability analysis is retained in the research archive `final_repeatability_analysis_20261221-094952.zip`. The supplementary System C EXP_19 diagnostic analysis is documented in `exp19_replication_analysis_20261219-231136.zip`.

The original experimental evidence also includes k6 summaries and raw metrics where retained, backend request logs, database initial-state records, System C gateway decision logs, accuracy reports and autoscaler records. Backend logs use the documented `system-*/experiment_logs/<EXPERIMENT_ID>/` layout, while k6 outputs are written to the configured results directory under the workload execution environment.

The archived filenames above are references to retained research artifacts, not assertions that the archives or CSVs are physically present in this directory. Files not tracked in the repository may be requested from the research team. See the [main repository README](../README.md) for the original output and reproduction procedures.

## 4. Consolidated record integrity

| Architecture | Client HTTP requests | Backend records | Count difference |
| --- | ---: | ---: | ---: |
| System A | 607,480 | 607,480 | 0 |
| System B | 599,961 | 599,953 | 8 |
| System C | 595,000 | 594,780 | 220 |
| **Total** | **1,802,441** | **1,802,213** | **228** |

The aggregate backend-to-client record count ratio is 99.9874%; it is not a request-by-request matching rate. The count differences are retained transparently and are not imputed as backend response-time observations. The archived System C EXP_20 Trial 2 difference includes 216 gateway HTTP 503 responses recorded with a no-healthy-backend decision reason.

All 27 k6 summaries and initial-state records and all nine System C accuracy and decision-analysis reports were available for the consolidated analysis. Timing information was incomplete for some runs, limiting temporal verification.

## 5. Repeated-trial client performance

The following values are the arithmetic means of three individual trial p95 client latency measurements, with sample standard deviations. They are not pooled request-level percentiles.

| Workload | System A p95 (ms) | System B p95 (ms) | System C p95 (ms) |
| --- | ---: | ---: | ---: |
| EXP_19 | 33.96 ± 6.97 | 33.43 ± 2.68 | 65.96 ± 23.79 |
| EXP_20 | 3,811.71 ± 304.94 | 3,814.06 ± 515.22 | 3,195.09 ± 415.18 |
| EXP_21 | 5,590.77 ± 48.66 | 5,673.62 ± 81.15 | 5,703.92 ± 130.86 |

Under peak traffic, System C recorded the lowest mean trial p95 client latency, representing reductions of 16.18% relative to System A and 16.23% relative to System B. These repeated-trial reductions are distinct from the original Trial 1 reductions.

System C retained a steady-workload latency disadvantage. The primary comparison's peak failure-rate advantage and burst mean-latency and throughput advantages were not sustained in the repeated-trial means. The result therefore supports a workload-specific benefit rather than a universal improvement.

## 6. System C runtime prediction results

The experimental model `CU__xgboost__T00__100000` was trained on 100,000 combined baseline System A and B records using 15 input features. The predicted target is backend response time, not end-to-end k6 latency.

The following metrics are means ± sample standard deviations across three System C trials per workload. Prediction errors are calculated only for valid predictions uniquely matched to measured backend responses.

| Workload | MAE (ms) | RMSE (ms) | R² | Prediction availability (%) |
| --- | ---: | ---: | ---: | ---: |
| EXP_19 | 13.98 ± 1.39 | 40.71 ± 5.53 | −0.9654 ± 0.6526 | 99.19 ± 0.32 |
| EXP_20 | 269.43 ± 23.29 | 431.41 ± 26.25 | 0.8097 ± 0.0406 | 71.48 ± 2.96 |
| EXP_21 | 470.45 ± 98.24 | 637.43 ± 117.75 | 0.8542 ± 0.0454 | 60.67 ± 2.38 |

Across the nine System C runs:

- Gateway decisions: 595,000.
- Valid real-model predictions: 456,699.
- Aggregate prediction availability: 76.76%.
- Uniquely matched predictions: 456,688.
- Matched predictions as a proportion of all gateway decisions: 76.75%.

Prediction matching coverage among valid predictions is distinct from prediction availability among all requests. Pre-routing prediction timing was verifiable in five of the nine System C trials; equivalent verification was unavailable for the other four. Missing predictions are not assigned artificial errors.

The negative steady-workload R² persisted in all three trials. Positive R² under peak and burst conditions was accompanied by larger absolute errors. Prediction availability declined and pre-routing overhead increased under demanding workloads.

## 7. Interpretation and reproducibility

The trial is the observation unit for the architecture comparisons. Reported means and sample standard deviations describe three retained trial-level observations per system–workload combination; they do not establish statistical significance or independent request-level replication.

The evaluation distinguishes offline model accuracy, matched online prediction accuracy, client latency, backend latency, prediction availability and decision overhead. The original capacity comparisons are specific to the primary nine-run comparison and should not be generalised to all 27 runs without corresponding resource measurements.

Reproduction requires the corresponding source revision, workload scripts, runtime configuration, model artifact, feature contract, database initialisation and archived experimental metadata. Future hybrid-architecture experiments should be recorded separately from this submitted-thesis evaluation.

## 8. Related repository materials

- [Main repository documentation and execution procedures](../README.md)
- [Source code index](../src/README.md)
- [Research data index](../data/README.md)
- [Test and workload index](../tests/README.md)
- [Final thesis and research documentation](../docs/)

The detailed results, methodology, limitations and conclusions are presented in Chapters 3–5 and the supplementary materials of the final thesis.
