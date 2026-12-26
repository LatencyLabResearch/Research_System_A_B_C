# Tests and Experimental Workloads

This directory provides an index of the workload generation and performance-testing scripts used in *A Proactive Machine Learning Framework for Real-Time Web Application Performance Optimization*.

The existing test scripts are maintained in [load-tests](../load-tests/) to preserve their original execution paths, configuration and output settings. This directory does not duplicate the scripts.

## Workload protocol

| Experiment range | Endpoint scope | Traffic pattern |
| --- | --- | --- |
| EXP_01–EXP_18 | Individual endpoints L1, L2, M1, M2, H1 and H2 | Steady, peak and burst for each endpoint |
| EXP_19 | Combined endpoints | Steady |
| EXP_20 | Combined endpoints | Peak |
| EXP_21 | Combined endpoints | Burst |
| EXP_22 | Combined endpoints | Mixed dynamic |
| EXP_23 | Combined endpoints | Mixed stress |

The original baseline programme used 23 workload scenarios. The final three-system comparison used the following selected combined-endpoint workloads.

| Experiment | Workload | Configured profile |
| --- | --- | --- |
| [EXP_19](../load-tests/Exp_19.js) | Steady | 100 virtual users, 10 minutes |
| [EXP_20](../load-tests/Exp_20.js) | Peak | Ramp to 500 virtual users, 10 minutes |
| [EXP_21](../load-tests/Exp_21.js) | Burst | Burst to 1,000 virtual users, 5 minutes |

The final evaluation retained 27 runs: three architectures × three workloads × three trials. Consult the workload scripts for the exact stages and the archived trial metadata for the effective configuration.

## Executing the tests

The experiments use k6 and target the selected architecture through its gateway. Follow the documented startup and test execution procedures in the [main repository README](../README.md).

The documented experimental controls include a consistent application and endpoint taxonomy, fresh database state for repeated trials, the appropriate resource configuration, unique trial identifiers and separate retention of k6 and backend telemetry. System C additionally requires the corresponding experimental model and runtime integration configuration.

The k6 scripts are performance workload scripts; their inclusion does not constitute a claim of comprehensive unit or integration test coverage.

## Further references

- [System A](../system-a/)
- [System B](../system-b/)
- [System C](../system-c/)
- [Dataset index](../data/README.md)
- [Research documentation](../docs/)
