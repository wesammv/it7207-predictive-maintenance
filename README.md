# Predictive maintenance: which machine should the technician inspect first?

Course: IT7207 Cloud Machine Learning Fundamentals, Bahrain Polytechnic
Author: Wesam Husain
Version: 1.0.0

A workshop technician types six readings from one machine. A model on Amazon SageMaker answers
"failure" or "no failure", so the technician can choose which machine to inspect first. The most
serious mistake is a missed failure, because a failing machine keeps running.

![Workflow](docs/architecture.png)

## Results

Failure is class 1. The test results come only from the replies of the deployed endpoint.

| Version | Accuracy | Precision | Recall | F1 | F2 |
|---|---|---|---|---|---|
| Validation, baseline (always "no failure") | 0.9660 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Validation, XGBoost at 0.50 | 0.9807 | 0.7895 | 0.5882 | 0.6742 | 0.6198 |
| Validation, XGBoost at 0.09 (chosen) | 0.9720 | 0.5570 | 0.8627 | 0.6769 | 0.7774 |
| **Test**, baseline (always "no failure") | 0.9660 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| **Test, endpoint at 0.09** | 0.9660 | 0.5000 | 0.8431 | 0.6277 | 0.7414 |

The baseline never predicts a failure, so its precision is not defined and is shown as 0.

On the 1,500 test records the endpoint caught 43 of 51 failures, missed 8, and raised 43 false
alarms. Its accuracy is the same as the baseline (0.9660), because it also made 51 mistakes in
total. They are different mistakes: the baseline misses all 51 failures. This is why accuracy is
not a good measure for this problem.

## Dataset and licence

AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository, 2020.
DOI [10.24432/C5HS5C](https://doi.org/10.24432/C5HS5C). Licence:
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The data is synthetic: 10,000 records,
339 of them failures (3.39%).

The repository does not hold a copy. The download script checks the SHA-256 of the file. All
columns are explained in the [data dictionary](data/README.md).

The code in this repository is under the [MIT licence](LICENSE).

## Setup

You need Python 3.12 and Git. An AWS account is needed only for the cloud steps.

```bash
git clone https://github.com/wesammv/it7207-predictive-maintenance.git
cd it7207-predictive-maintenance
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS or Linux
pip install -r requirements.txt
```

Main packages: xgboost 3.0.5, numpy 2.1.3, pandas 2.2.3, scikit-learn 1.8.0, matplotlib 3.10.9,
boto3 1.45.10. On macOS, XGBoost also needs `libomp`.

## Run it on your computer

Run these commands from the main folder of the repository.

```bash
python -m scripts.get_data        # download the dataset and check its SHA-256
python -m scripts.prepare_data    # checks, split, encoding and plots
python -m pytest                  # tests, no AWS needed
python -m src.evaluate            # metrics from the saved endpoint predictions
```

## Data preparation

1. Keep six inputs: Type, air temperature, process temperature, rotational speed, torque and tool
   wear. Leave out the two ID columns.
2. Leave out the five failure-mode columns (TWF, HDF, PWF, OSF, RNF), because they give away the
   answer.
3. Split 70/15/15 with the same share of failures in each part, seed 42.
4. Turn Type into three columns. The categories are learned from the training set only.
5. Lock the test set. The code refuses to open it until `model/FROZEN.json` exists.

| Split | Records | No failure | Failure |
|---|---|---|---|
| Training | 7,000 | 6,763 | 237 |
| Validation | 1,500 | 1,449 | 51 |
| Test | 1,500 | 1,449 | 51 |

## Training and deployment on AWS

All AWS steps are in `aws/steps.py`. They use `boto3` and create only resources whose names start
with `it7207cap`.

**Placeholders.** Nothing private is stored here. Inside a SageMaker notebook the role and region
are found automatically. To choose them yourself, copy `config/settings.example.json` to
`config/settings.json` (Git ignores this file) and fill in:

| Field | Meaning |
|---|---|
| `region` | For example `us-east-1` |
| `bucket` | An S3 bucket you may write to. Leave the field out to create a new one |
| `role_name` | Your SageMaker execution role. Leave the field out inside a SageMaker notebook |

**Steps**

1. Run `python -m scripts.make_notebook`. It writes `work/aws_bundle.zip` and
   `notebooks/run_aws.ipynb`.
2. Upload both files to the same folder in a SageMaker notebook instance.
3. Open the notebook with the `conda_python3` kernel and run the cells in order.

| Step | What it does |
|---|---|
| `preflight` | Checks versions, files, bucket and the right to delete an endpoint |
| `upload`, `train`, `fetch-model` | One training job with the SageMaker XGBoost container `3.0-5`, then saves `model.tar.gz` |
| `freeze` | Chooses the threshold on validation data and locks all settings |
| `aws.watchdog` | Timer that deletes the project endpoints, even if the session is lost |
| `deploy-a` | Creates the model, the configuration and the real-time endpoint |
| `valid`, `invalid`, `test-set` | Sends the test cases and the 1,500 test records without labels |
| `consistency`, `timing` | Compares the endpoint with the saved model and measures request times |
| `delete-a`, `recreate`, `predict-b` | Deletes the endpoint, builds it again from the saved package, tests it again |
| `cleanup`, `export` | Deletes what is left and packs the results |

## Prediction example

With an active endpoint:

```bash
python -m src.client --endpoint it7207cap-ep-a --region us-east-1 --input examples/valid_reading.json
```

Real output from the first endpoint on 30 December 2026:

```json
{
  "predicted_class": 0,
  "label": "no failure",
  "score": 9.721056267153472e-05,
  "threshold": 0.09,
  "model_version": "1.0.0",
  "endpoint_name": "it7207cap-ep-a",
  "http_status": 200,
  "request_ms": 104.3,
  "request_group": 1,
  "warnings": []
}
```

The endpoint from this project was deleted after the demonstration, so you need to create your own.
Wrong input is stopped before anything is sent. This works without AWS:

```bash
python -m src.client --endpoint it7207cap-ep-a --type X --air-temperature-k 300 --process-temperature-k 310 --rotational-speed-rpm 1500 --torque-nm 40 --tool-wear-min 100
```

```
Input error: type must be L, M or H
Nothing was sent to AWS.
```

**About the score:** it is not a calibrated probability of failure. It only ranks readings. The
class depends on the threshold.

## Clean up

An endpoint uses budget while it is running. Delete it as soon as you finish:

```bash
python -m aws.steps cleanup
```

This deletes the project endpoints, configurations and models. It keeps the model package under
`it7207cap/final/` in the bucket. Some lab roles may not delete model entries or S3 files. The step
then says so. A model entry does not run anything.

## Limits

- The data is synthetic, and the split is random. Real machines, or a later period, can give
  different results.
- The test set has only 51 failures, so each one changes recall by about 2 percentage points.
- The prototype has no login, no monitoring and no automatic retraining.

## Folders

| Folder | Content |
|---|---|
| `src/` | Preparation, checks, client, threshold rule and evaluation |
| `scripts/` | Data download, preparation, figures and notebook builder |
| `aws/` | AWS steps and the auto-delete timer |
| `model/` | Saved model package and [model card](model/MODEL_CARD.md) |
| `results/` | Every table and number used in the report |
| `tests/`, `examples/`, `docs/` | Tests, sample inputs and figures |

## Acknowledgements

The dataset is from the UCI Machine Learning Repository. The project uses XGBoost, pandas, NumPy,
scikit-learn, matplotlib, boto3 and pytest. I learned the SageMaker workflow in the IT7207 labs
3.1 to 3.7.
