# Source Code

This directory provides an index of the source code for *A Proactive Machine Learning Framework for Real-Time Web Application Performance Optimization*.

The evaluated implementation is organised by architectural component in the repository root. The original locations are retained to preserve the directory dependencies used in the experimental deployment, including Docker Compose build contexts, volume mounts, environment configuration and execution scripts. The implementation is not duplicated in this directory.

## Implementation components

| Component | Source location | Description |
| --- | --- | --- |
| Shared backend application | [common/app](../common/app/) | Node.js and Express.js REST API, database integration and request telemetry. |
| Shared infrastructure | [common](../common/) | Common application, PostgreSQL and gateway configuration, and the baseline autoscaling implementation. |
| System A | [system-a](../system-a/) | Static Nginx round-robin architecture with three fixed backend instances. |
| System B | [system-b](../system-b/) | OpenResty and Lua dynamic round-robin routing with CPU-based reactive autoscaling. |
| System C | [system-c](../system-c/) | Pre-routing latency inference, prediction-assisted routing and prediction-informed scaling. |
<!-- | Deployment utilities | [scripts](../scripts/) | Shared build, configuration and deployment utilities. | -->

## Machine learning components

The research also includes data engineering, exploratory data analysis, feature preparation, regression model training, offline evaluation, artifact delivery and runtime inference integration. The deployed experimental model is the combined A/B XGBoost candidate `CU__xgboost__T00__100000`, using 15 input features to predict backend response time.

See the data engineering, machine learning development and System C runtime integration sections of the [main repository README](../README.md) for the documented workflow and requirements. The runtime model, feature contract and source revision must correspond to the evaluated configuration. Any separately archived source or fitted artifacts should be obtained from the research team if they are not present in the checkout.

## Execution and reproducibility

The [main repository README](../README.md) provides the prerequisites, deployment configuration, system startup procedures and experimental controls. Commands should be executed from their documented working directories using the appropriate Docker Compose and environment configuration.

Related materials:

- [Dataset index](../data/README.md)
- [Testing and workload index](../tests/README.md)
- [Research documentation](../docs/)
