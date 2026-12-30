# Data dictionary

**Source:** AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository, 2020.
DOI [10.24432/C5HS5C](https://doi.org/10.24432/C5HS5C). Licence: CC BY 4.0.

The data is synthetic. This folder does not hold a copy. `python -m scripts.get_data` downloads
`ai4i2020.csv` and checks it:

```
SHA-256 dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e
```

## Inputs

| Column in the file | Name in this project | Unit or values |
|---|---|---|
| Type | `type` | L, M or H |
| Air temperature [K] | `air_temperature_k` | Kelvin |
| Process temperature [K] | `process_temperature_k` | Kelvin |
| Rotational speed [rpm] | `rotational_speed_rpm` | rpm |
| Torque [Nm] | `torque_nm` | Nm |
| Tool wear [min] | `tool_wear_min` | minutes |

## Target

| Column in the file | Name in this project | Values |
|---|---|---|
| Machine failure | `failure` | 1 = failure, 0 = no failure |

## Left out of the model inputs

| Column | Reason |
|---|---|
| UDI, Product ID | Identifiers |
| TWF, HDF, PWF, OSF, RNF | Failure modes. They give away the answer |

`record_id` is the row number, starting at 1. It matches predictions to records and is never a
model input.

## Files made by `python -m scripts.prepare_data`

| File | Content |
|---|---|
| `train.csv`, `validation.csv` | Label first, then the 8 model columns, no header (SageMaker format) |
| `train_clean.csv`, `validation_clean.csv` | `record_id`, the six inputs and the target |
| `test_inputs.csv` | `record_id` and the six inputs, no target |
| `test_labels.csv` | `record_id` and the target. Opened only after the settings are frozen |
