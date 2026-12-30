# Model card: equipment failure classifier 1.0.0

## What it does

It reads six values from one machine and returns a score from 0 to 1. The client turns the score
into a class: 1 (failure) when the score is 0.09 or higher, otherwise 0 (no failure).

**The score is not a calibrated probability.** A score of 0.30 does not mean a 30% chance of
failure. It only means the reading looks more like the failures in the training data than a
reading with a lower score.

## Intended use

- For a workshop technician who wants to decide which machine to inspect first.
- The result is advice. It does not replace a safety check, and it must not stop or start a
  machine by itself.
- It was trained on synthetic data, so it is a course prototype and not ready for a real workshop.

## Inputs

`type` (L, M or H), `air_temperature_k`, `process_temperature_k`, `rotational_speed_rpm`,
`torque_nm`, `tool_wear_min`. Units are in [`data/README.md`](../data/README.md). The client warns
when a reading is outside the range seen in training.

## Training

| Item | Value |
|---|---|
| Algorithm | SageMaker built-in XGBoost, container `3.0-5` |
| Data | AI4I 2020, 7,000 training records with 237 failures |
| Settings | 200 rounds, eta 0.1, depth 4, subsample 0.8, seed 42 (all in `versions.json`) |
| Job | One job on `ml.m5.large`, 114 seconds |
| File | `model.tar.gz`, 71,063 bytes |
| SHA-256 | `d501262516c808bdd55a0a3f07add2ebc81e0c142b4d68eca83bce50bda514d6` |

## Threshold

The rule was written before training: take the highest F2 on the validation set, with a precision
of at least 0.50. It chose 0.09. `FROZEN.json` holds the time and the file hashes. The code opens
the test set only when this file exists.

## Results for class 1 (failure)

| Version | Accuracy | Precision | Recall | F1 | F2 |
|---|---|---|---|---|---|
| Validation, baseline (always "no failure") | 0.9660 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Validation, XGBoost at 0.50 | 0.9807 | 0.7895 | 0.5882 | 0.6742 | 0.6198 |
| Validation, XGBoost at 0.09 (chosen) | 0.9720 | 0.5570 | 0.8627 | 0.6769 | 0.7774 |
| **Test**, baseline (always "no failure") | 0.9660 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| **Test, endpoint at 0.09** | 0.9660 | 0.5000 | 0.8431 | 0.6277 | 0.7414 |

The baseline never predicts a failure, so its precision is not defined and is shown as 0.

The test results come from the replies of the deployed endpoint.

## Limits

- The data is synthetic. Real machines can behave differently.
- The split is random. It does not test a new machine or a later period.
- The test set has only 51 failures. One missed failure changes recall by about 2 percentage points.
- Five of the 8 missed test failures are tool-wear failures (TWF). In this dataset the tool fails at
  a random time between about 200 and 240 minutes, so the exact moment is hard to predict.
- Random failures (RNF) happen by chance in this dataset, whatever the readings are, so a model cannot learn them.

## Files in this package

| File | Content |
|---|---|
| `model.tar.gz` | The trained model, exactly as SageMaker wrote it |
| `preprocessing.json` | Encoding of Type and the order of the 8 columns |
| `schema.json` | Inputs, units and training ranges |
| `threshold.json` | The chosen threshold and the rule |
| `versions.json` | Model version, container, settings and package versions |
| `FROZEN.json` | Freeze time and hashes |
