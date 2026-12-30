"""Runbook commands for one AWS session. Each command is one step.

    python -m aws.steps preflight
    python -m aws.steps upload
    ...

The order is fixed: train, fetch-model, freeze, deploy-a, then the test set.
Account IDs, role names and the bucket suffix are hidden in everything that is printed.
"""
import argparse
import io
import json
import platform
import re
import secrets
import sys
import tarfile
import time
import traceback
import zipfile
from datetime import datetime, timedelta, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pandas as pd

from aws import watchdog
from src import prep, threshold
from src.client import Client
from src.evaluate import majority_class, metrics, percentile, pick_valid_cases
from src.validate import ReadingError

PREFIX = watchdog.PREFIX
MODEL_VERSION = "1.0.0"
IMAGE_TAG = "3.0-5"
REGISTRY = {"us-east-1": "683313688378", "us-west-2": "246618743249"}
INSTANCES = ["ml.m5.large", "ml.m5.xlarge", "ml.m4.xlarge", "ml.c5.xlarge"]
HYPERPARAMETERS = {
    "objective": "binary:logistic", "num_round": "200", "eta": "0.1", "max_depth": "4",
    "min_child_weight": "1", "subsample": "0.8", "colsample_bytree": "1.0",
    "tree_method": "hist", "eval_metric": "aucpr", "seed": "42",
}
CONFIGS = [f"{PREFIX}-config-{slot}{n}" for slot in "ab" for n in range(1, 5)]
MODELS = [f"{PREFIX}-model-{slot}" for slot in "ab"]
TOLERANCE = 0.00001
REFUSED = {"ResourceLimitExceeded", "AccessDeniedException", "AccessDenied",
           "ValidationException"}

DATA, MODEL, RESULTS = Path("data"), Path("model"), Path("results")
WORK, LOGS, PRIVATE = Path("work"), Path("work/logs"), Path("work/private")
STATE, FROZEN = Path("work/state.json"), Path("model/FROZEN.json")
ARTIFACT = Path("model/model.tar.gz")
BAHRAIN = timezone(timedelta(hours=3))


# ---------- small helpers ----------

def now():
    return datetime.now(BAHRAIN)


def state():
    return prep.read_json(STATE) if STATE.exists() else {}


def remember(**values):
    prep.write_json(STATE, {**state(), **values})


def settings():
    path = Path("config/settings.json")
    return prep.read_json(path) if path.exists() else {}


def mask(text):
    """Hide the bucket name, identities and account IDs."""
    text = str(text)
    bucket = state().get("bucket") or settings().get("bucket")
    if bucket:
        text = text.replace(bucket, "<bucket>")
    text = re.sub(r"arn:aws:(iam|sts)::[^\s\",]+", "<identity>", text)
    public = "|".join(REGISTRY.values())
    return re.sub(rf"(?<![\d.a-f])(?!(?:{public})\b)\d{{12}}(?![\da-f])", "<account>", text)


def log(message):
    """Print a line and keep it, with the time, in the step log."""
    line = mask(message)
    print(line, flush=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    with open(LOGS / "aws_steps.log", "a", encoding="utf-8") as handle:
        for part in line.splitlines():
            handle.write(f"{now():%Y-%m-%d %H:%M:%S} {part}\n")


def save_masked(name, value):
    LOGS.mkdir(parents=True, exist_ok=True)
    text = value if isinstance(value, str) else json.dumps(value, indent=2, default=str)
    (LOGS / name).write_text(mask(text) + "\n", encoding="utf-8")


def region():
    import boto3

    return settings().get("region") or boto3.session.Session().region_name or "us-east-1"


def client(name):
    import boto3

    return boto3.client(name, region_name=region())


def error_code(error):
    return getattr(error, "response", {}).get("Error", {}).get("Code", type(error).__name__)


def role_arn(sagemaker):
    """Use the role of the notebook instance, or the role name in the settings file."""
    metadata = Path("/opt/ml/metadata/resource-metadata.json")
    if metadata.exists():
        name = prep.read_json(metadata)["ResourceName"]
        return sagemaker.describe_notebook_instance(NotebookInstanceName=name)["RoleArn"]
    name = settings().get("role_name")
    if not name:
        raise RuntimeError("Set role_name in config/settings.json")
    if name.startswith("arn:"):
        return name
    account = client("sts").get_caller_identity()["Account"]
    return f"arn:aws:iam::{account}:role/{name}"


def notebook_details(sagemaker):
    """Instance type and platform of the notebook this runs in, if it is one."""
    metadata = Path("/opt/ml/metadata/resource-metadata.json")
    if not metadata.exists():
        return {"instance": "not a SageMaker notebook", "platform": platform.system()}
    info = sagemaker.describe_notebook_instance(
        NotebookInstanceName=prep.read_json(metadata)["ResourceName"])
    return {"instance": info["InstanceType"], "platform": info["PlatformIdentifier"]}


def image_uri():
    return f"{REGISTRY[region()]}.dkr.ecr.{region()}.amazonaws.com/sagemaker-xgboost:{IMAGE_TAG}"


def package_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return "not installed"


def saved_model_scores(features):
    """Score rows with the saved model file, without any training."""
    import xgboost

    with tarfile.open(ARTIFACT) as archive:
        content = archive.extractfile("xgboost-model").read()
    booster = xgboost.Booster(model_file=bytearray(content))
    return booster.predict(xgboost.DMatrix(features.to_numpy(dtype=float))).astype(float)


def readings_from(frame):
    return frame[prep.INPUT_FIELDS].to_dict("records")


def test_inputs():
    return prep.open_test_file(DATA / "test_inputs.csv", FROZEN)


def valid_cases():
    """The 8 cases from the written rule. Labels are only used to choose and to report."""
    labels = prep.open_test_file(DATA / "test_labels.csv", FROZEN)
    return pick_valid_cases(test_inputs().merge(labels, on="record_id"))


def update_resources(**values):
    path = RESULTS / "resources.json"
    current = prep.read_json(path) if path.exists() else {}
    prep.write_json(path, {**current, **values})


def find_bucket(s3):
    """Create a project bucket. If the lab refuses, use the lab's own bucket."""
    name = f"{PREFIX}-{secrets.token_hex(4)}"
    extra = {} if region() == "us-east-1" else {
        "CreateBucketConfiguration": {"LocationConstraint": region()}}
    try:
        s3.create_bucket(Bucket=name, **extra)
        log("Bucket: created (name hidden)")
        return name
    except Exception as error:
        if error_code(error) not in REFUSED:
            raise
        log(f"Creating a bucket was refused ({error_code(error)})")
    names = [b["Name"] for b in s3.list_buckets()["Buckets"]]
    lab = [n for n in names if "lab" in n.lower() or "sandbox" in n.lower()]
    choice = lab or names
    if len(choice) != 1:
        raise RuntimeError(f"{len(names)} buckets found, {len(lab)} of them named as lab "
                           "buckets. Set the bucket in config/settings.json")
    log(f"Bucket: using the lab's own bucket (name hidden), folder {PREFIX}/")
    return choice[0]


# ---------- steps ----------

def preflight(args):
    sagemaker = client("sagemaker")
    log(f"Python {platform.python_version()}, kernel {args.kernel}, region {region()}")
    notebook = notebook_details(sagemaker)
    log(f"Notebook {notebook['instance']}, platform {notebook['platform']}")
    names = ["xgboost", "numpy", "pandas", "scikit-learn", "boto3"]
    versions = {n: package_version(n) for n in names}
    log("Packages: " + ", ".join(f"{k} {v}" for k, v in versions.items()))
    role_arn(sagemaker)
    log("Execution role: found (hidden)")
    expected = prep.read_json("bundle.json")
    for name, digest in expected["files"].items():
        if prep.sha256_file(name) != digest:
            raise RuntimeError(f"Checksum differs: {name}")
    log(f"Checksums of {len(expected['files'])} uploaded files: OK")
    log(f"Dataset SHA-256: {expected['dataset_sha256']}")
    s3 = client("s3")
    bucket = settings().get("bucket") or state().get("bucket") or find_bucket(s3)
    remember(bucket=bucket)
    s3.put_object(Bucket=bucket, Key=f"{PREFIX}/check.txt", Body=b"ok")
    log("Bucket: write allowed")
    try:
        s3.delete_object(Bucket=bucket, Key=f"{PREFIX}/check.txt")
        log("Bucket: delete allowed")
    except Exception as error:
        log(f"Bucket: delete not allowed ({error_code(error)}). Files stay until the lab "
            "removes them.")
    check_delete_rights(sagemaker)
    prep.write_json(RESULTS / "environment.json", {
        "aws_notebook": {
            "python": platform.python_version(), "kernel": args.kernel,
            "notebook_instance": notebook["instance"],
            "notebook_platform": notebook["platform"], "region": region(),
            "packages": versions},
        "training_and_hosting_container": f"sagemaker-xgboost:{IMAGE_TAG}",
    })
    log("PREFLIGHT OK")


def check_delete_rights(sagemaker):
    """Ask to delete names that do not exist. This proves the right without any resource."""
    name = f"{PREFIX}-does-not-exist"
    log(f"Project endpoints now: {watchdog.project_endpoints(sagemaker) or 'none'}")
    for call, argument in (("delete_endpoint", "EndpointName"),
                           ("delete_endpoint_config", "EndpointConfigName"),
                           ("delete_model", "ModelName")):
        try:
            getattr(sagemaker, call)(**{argument: name})
        except Exception as error:
            if not watchdog.denied(error):
                continue
            if call == "delete_model":
                log("Endpoints and configurations: delete allowed")
                log("Models: delete not allowed. A model entry runs nothing and costs nothing.")
                return
            raise RuntimeError(f"{call} is not allowed, so nothing may be deployed")
    log("Endpoints, configurations and models: delete allowed")


def upload(args):
    s3, bucket = client("s3"), state()["bucket"]
    for name in ("train", "validation"):
        s3.upload_file(str(DATA / f"{name}.csv"), bucket, f"{PREFIX}/input/{name}/{name}.csv")
    found = s3.list_objects_v2(Bucket=bucket, Prefix=f"{PREFIX}/input/")["Contents"]
    for item in found:
        log(f"s3://{bucket}/{item['Key']}  {item['Size']:,} bytes")
    log(f"UPLOAD OK: {len(found)} input files. The test set was not uploaded.")


def train(args):
    sagemaker, bucket = client("sagemaker"), state()["bucket"]
    attempts = state().get("training_attempts", [])
    if attempts and (len(attempts) > 1 or attempts[-1]["status"] != "Failed"):
        raise RuntimeError("Only one training job is allowed, or one retry after a failure")

    def channel(name):
        return {"ChannelName": name, "ContentType": "text/csv", "InputMode": "File",
                "DataSource": {"S3DataSource": {
                    "S3DataType": "S3Prefix", "S3DataDistributionType": "FullyReplicated",
                    "S3Uri": f"s3://{bucket}/{PREFIX}/input/{name}/"}}}

    job = f"{PREFIX}-train-{now():%Y%m%d-%H%M%S}"
    for instance in INSTANCES:
        try:
            sagemaker.create_training_job(
                TrainingJobName=job, RoleArn=role_arn(sagemaker),
                AlgorithmSpecification={"TrainingImage": image_uri(),
                                        "TrainingInputMode": "File"},
                HyperParameters=HYPERPARAMETERS,
                InputDataConfig=[channel("train"), channel("validation")],
                OutputDataConfig={"S3OutputPath": f"s3://{bucket}/{PREFIX}/training-output/"},
                ResourceConfig={"InstanceType": instance, "InstanceCount": 1,
                                "VolumeSizeInGB": 5},
                StoppingCondition={"MaxRuntimeInSeconds": 900})
            break
        except Exception as error:
            if error_code(error) not in REFUSED or instance == INSTANCES[-1]:
                raise
            log(f"{instance} refused ({error_code(error)}). {error}")
    log(f"Training job {job} started on {instance}")
    while True:
        job_info = sagemaker.describe_training_job(TrainingJobName=job)
        status = job_info["TrainingJobStatus"]
        if status in ("Completed", "Failed", "Stopped"):
            break
        time.sleep(args.poll)
    remember(training_attempts=attempts + [{"job": job, "status": status}])
    keep = ["TrainingJobName", "TrainingJobStatus", "FailureReason", "HyperParameters",
            "AlgorithmSpecification", "ResourceConfig", "CreationTime", "TrainingStartTime",
            "TrainingEndTime", "TrainingTimeInSeconds", "BillableTimeInSeconds",
            "FinalMetricDataList", "ModelArtifacts"]
    save_masked("training_job.json" if status == "Completed" else "training_job_failed.json",
                {k: job_info[k] for k in keep if k in job_info})
    save_training_log(job)
    if status != "Completed":
        raise RuntimeError(f"Training {status}: {job_info.get('FailureReason')}")
    remember(training_job=job, artifact_uri=job_info["ModelArtifacts"]["S3ModelArtifacts"])
    update_resources(
        training_job=job, training_instance=instance, training_jobs_run=len(attempts) + 1,
        training_seconds=job_info["TrainingTimeInSeconds"],
        billable_training_seconds=job_info["BillableTimeInSeconds"])
    log(f"Image: sagemaker-xgboost:{IMAGE_TAG}")
    log(f"Training time {job_info['TrainingTimeInSeconds']} s, "
        f"billable {job_info['BillableTimeInSeconds']} s")
    log(f"TRAINING JOB STATUS: {status}")


def save_training_log(job):
    """Copy the job log. A refused log request does not stop the work."""
    try:
        logs, group = client("logs"), "/aws/sagemaker/TrainingJobs"
        streams = logs.describe_log_streams(logGroupName=group, logStreamNamePrefix=job)
        lines = []
        for stream in streams["logStreams"]:
            events = logs.get_log_events(logGroupName=group, startFromHead=True,
                                         logStreamName=stream["logStreamName"])
            lines += [e["message"] for e in events["events"]]
        save_masked("training_job.log", "\n".join(lines))
    except Exception as error:
        log(f"Training log not copied: {error_code(error)}")


def fetch_model(args):
    bucket, key = state()["artifact_uri"].removeprefix("s3://").split("/", 1)
    client("s3").download_file(bucket, key, str(ARTIFACT))
    with tarfile.open(ARTIFACT) as archive:
        names = archive.getnames()
    if names != ["xgboost-model"]:
        raise RuntimeError(f"Unexpected files in the model archive: {names}")
    digest, size = prep.sha256_file(ARTIFACT), ARTIFACT.stat().st_size
    remember(model_sha256=digest)
    update_resources(model_size_bytes=size, model_sha256=digest)
    log(f"model.tar.gz holds: {names}")
    log(f"Size {size:,} bytes")
    log(f"SHA-256 {digest}")
    log("MODEL SAVED")


def freeze(args):
    if FROZEN.exists():
        raise RuntimeError("The settings are already frozen")
    rows = pd.read_csv(DATA / "validation_clean.csv")
    package = prep.read_json(MODEL / "preprocessing.json")
    start = time.perf_counter()
    scores = saved_model_scores(prep.transform(rows, package))
    score_ms = (time.perf_counter() - start) * 1000
    labels = rows["failure"].tolist()
    prep.save_csv(pd.DataFrame({"record_id": rows["record_id"], "failure": labels,
                                "score": scores}), RESULTS / "validation_scores.csv")
    table = threshold.sweep(labels, scores)
    prep.save_csv(table, RESULTS / "threshold_sweep.csv")
    chosen = threshold.choose(table)

    train_labels = pd.read_csv(DATA / "train_clean.csv")["failure"]
    common = majority_class(train_labels)
    seconds = prep.read_json(RESULTS / "resources.json")["training_seconds"]
    versions = [
        ("Baseline: most common class", None, [common] * len(labels), 0, 0),
        ("Original: XGBoost at 0.50", threshold.ORIGINAL,
         [int(s >= threshold.ORIGINAL) for s in scores], seconds, score_ms),
        ("Changed: XGBoost at chosen threshold", chosen["threshold"],
         [int(s >= chosen["threshold"]) for s in scores], seconds, score_ms),
    ]
    compared = pd.DataFrame([
        {"version": name, "threshold": value, **metrics(labels, predicted),
         "training_seconds": trained, "validation_scoring_ms": round(ms, 1)}
        for name, value, predicted, trained, ms in versions])
    prep.save_csv(compared.round(4), RESULTS / "validation_comparison.csv")

    prep.write_json(MODEL / "threshold.json", {
        "threshold": chosen["threshold"], "original_threshold": threshold.ORIGINAL,
        "rule": "highest F2 on validation with precision of at least 0.50", **{
            k: chosen[k] for k in ("f2", "precision", "recall", "precision_rule_met",
                                   "candidates", "tied")}})
    prep.write_json(MODEL / "versions.json", {
        "model_version": MODEL_VERSION, "container": f"sagemaker-xgboost:{IMAGE_TAG}",
        "training_job": state()["training_job"], "hyperparameters": HYPERPARAMETERS,
        "python": platform.python_version(),
        "packages": {n: package_version(n) for n in ("xgboost", "numpy", "pandas", "boto3")}})
    prep.write_json(FROZEN, {
        "frozen_at": now().isoformat(timespec="seconds"),
        "threshold": chosen["threshold"], "model_version": MODEL_VERSION,
        "model_sha256": prep.sha256_file(ARTIFACT),
        "validation_table_sha256": prep.sha256_file(RESULTS / "threshold_sweep.csv"),
        "test_set_opened_before_freeze": False})
    columns = ["version", "threshold", "tp", "fp", "fn", "accuracy", "precision", "recall",
               "f1", "f2"]
    log(compared[columns].round(4).to_string(index=False))
    if not chosen["precision_rule_met"]:
        log("No threshold reached precision 0.50, so all 91 were compared.")
    log(f"FROZEN: threshold {chosen['threshold']:.2f} at {now():%H:%M:%S}")


def package(args):
    """One ZIP with the frozen package, to copy off the notebook before deployment."""
    make_zip("frozen_package.zip", [MODEL, RESULTS, LOGS])


def make_zip(name, folders):
    with zipfile.ZipFile(name, "w", zipfile.ZIP_DEFLATED) as archive:
        for folder in folders:
            for path in sorted(p for p in folder.rglob("*") if p.is_file()):
                archive.write(path, path.as_posix())
        count = len(archive.namelist())
    log(f"{name}: {count} files, SHA-256 {prep.sha256_file(name)}")


def deploy(slot, model_uri, poll):
    """Model, endpoint configuration and endpoint. Refuses to start without the timer."""
    frozen = prep.require_frozen(FROZEN)
    if prep.sha256_file(ARTIFACT) != frozen["model_sha256"]:
        raise RuntimeError("model.tar.gz is not the frozen file")
    if not watchdog.timer_is_running():
        raise RuntimeError("Start the auto-delete timer first")
    sagemaker = client("sagemaker")
    model, endpoint = f"{PREFIX}-model-{slot}", f"{PREFIX}-ep-{slot}"
    if watchdog.exists(sagemaker.describe_model, ModelName=model):
        found = sagemaker.describe_model(ModelName=model)["PrimaryContainer"]["ModelDataUrl"]
        if found != model_uri:
            raise RuntimeError(f"{model} exists and uses another file")
    else:
        sagemaker.create_model(
            ModelName=model, ExecutionRoleArn=role_arn(sagemaker),
            PrimaryContainer={"Image": image_uri(), "ModelDataUrl": model_uri})
    save_masked(f"create_model_{slot}.json", {
        "ModelName": model, "Image": image_uri(), "ModelDataUrl": model_uri,
        "ModelSHA256": frozen["model_sha256"]})
    log(f"SageMaker model {model} created from the saved file")
    for number, instance in enumerate(INSTANCES, 1):
        config = f"{PREFIX}-config-{slot}{number}"
        try:
            sagemaker.create_endpoint_config(
                EndpointConfigName=config, ProductionVariants=[{
                    "VariantName": "main", "ModelName": model, "InitialInstanceCount": 1,
                    "InstanceType": instance}])
            sagemaker.create_endpoint(EndpointName=endpoint, EndpointConfigName=config)
            break
        except Exception as error:
            if error_code(error) not in REFUSED or instance == INSTANCES[-1]:
                raise
            log(f"{instance} refused ({error_code(error)}). {error}")
    start = time.time()
    log(f"Endpoint {endpoint} is starting on {instance}")
    while True:
        info = sagemaker.describe_endpoint(EndpointName=endpoint)
        if info["EndpointStatus"] not in ("Creating", "Updating"):
            break
        if time.time() - start > 900:
            raise RuntimeError("The endpoint was not ready after 15 minutes")
        time.sleep(poll)
    if info["EndpointStatus"] != "InService":
        raise RuntimeError(f"Endpoint {info['EndpointStatus']}: {info.get('FailureReason')}")
    seconds = round(time.time() - start)
    remember(**{f"endpoint_{slot}_started": start})
    update_resources(**{f"endpoint_{slot}_startup_seconds": seconds,
                        f"endpoint_{slot}_instance": instance})
    log(f"ENDPOINT {endpoint}: InService after {seconds} s on {instance}")


def deploy_a(args):
    deploy("a", state()["artifact_uri"], args.poll)


def connect(slot):
    return Client(client("sagemaker-runtime"), f"{PREFIX}-ep-{slot}", MODEL)


def keep_private(name, sender):
    PRIVATE.mkdir(parents=True, exist_ok=True)
    prep.write_json(PRIVATE / f"requests_{name}.json", sender.private_log)


def valid(args):
    cases, sender = valid_cases(), connect("a")
    answers = [sender.predict(r) for r in readings_from(cases)]
    package_settings = prep.read_json(MODEL / "preprocessing.json")
    local = saved_model_scores(prep.transform(cases, package_settings))
    table = cases.rename(columns={"failure": "true_label"})
    table.insert(0, "case", [f"V{i}" for i in range(1, len(table) + 1)])
    for column in ("predicted_class", "score", "threshold", "model_version",
                   "endpoint_name", "http_status", "request_ms"):
        table[column] = [a[column] for a in answers]
    table["expected_class_saved_model"] = (local >= sender.threshold).astype(int)
    table["request_worked"] = (table["http_status"] == 200) & (
        table["predicted_class"] == table["expected_class_saved_model"])
    table["against_true_label"] = [
        "correct" if t == p else "model error"
        for t, p in zip(table["true_label"], table["predicted_class"])]
    prep.save_csv(table, RESULTS / "valid_cases.csv")
    keep_private("valid", sender)
    log(table[["case", "record_id", "type", "true_label", "predicted_class", "score",
               "http_status", "request_worked", "against_true_label"]].to_string(index=False))
    log(f"VALID CASES: {int(table['request_worked'].sum())} of {len(table)} worked, "
        f"{sender.requests_sent} requests to {sender.endpoint_name}, "
        f"threshold {sender.threshold}, model {sender.model_version}")


def invalid(args):
    cases = valid_cases()
    base = readings_from(cases[cases["failure"] == 0])[0]
    without_torque = {k: v for k, v in base.items() if k != "torque_nm"}
    tests = [
        ("INV1", "torque_nm removed", without_torque, "Missing field: torque_nm"),
        ("INV2", "type = X", {**base, "type": "X"}, "type must be L, M or H"),
        ("INV3", "rotational_speed_rpm = fast", {**base, "rotational_speed_rpm": "fast"},
         "rotational_speed_rpm must be a number"),
        ("INV4", "air_temperature_k = infinity", {**base, "air_temperature_k": float("inf")},
         "air_temperature_k must be a finite number"),
    ]
    rows = []
    for case, change, reading, expected in tests:
        sender = connect("a")
        try:
            sender.predict(reading)
            actual = "accepted"
        except ReadingError as error:
            actual = str(error)
        rows.append({"case": case, "change": change, "expected": expected, "actual": actual,
                     "stopped_at": "client, before AWS",
                     "requests_sent": sender.requests_sent,
                     "passed": actual == expected and sender.requests_sent == 0})
    table = pd.DataFrame(rows)
    prep.save_csv(table, RESULTS / "invalid_cases.csv")
    log(table[["case", "change", "actual", "requests_sent", "passed"]].to_string(index=False))
    log(f"INVALID CASES: {int(table['passed'].sum())} of {len(table)} stopped in the client, "
        f"{int(table['requests_sent'].sum())} requests sent to AWS")


def test_set(args):
    frozen = prep.require_frozen(FROZEN)
    log(f"Settings frozen at {frozen['frozen_at']}. Test inputs opened now.")
    inputs, sender = test_inputs(), connect("a")
    if "failure" in inputs.columns:
        raise RuntimeError("The test inputs must not hold the label")
    readings, answers = readings_from(inputs), []
    start = time.perf_counter()
    for first in range(0, len(readings), 100):
        group = readings[first:first + 100]
        for attempt in range(3):
            try:
                part = sender.predict_many(group)
                break
            except Exception as error:
                log(f"Group {first // 100 + 1} attempt {attempt + 1}: {error_code(error)}")
                if attempt == 2:
                    raise
                time.sleep(2)
        answers += [{**a, "request_group": first // 100 + 1} for a in part]
    seconds = time.perf_counter() - start
    table = pd.DataFrame({"record_id": inputs["record_id"]})
    for column in ("score", "predicted_class", "threshold", "model_version",
                   "endpoint_name", "request_group"):
        table[column] = [a[column] for a in answers]
    prep.save_csv(table, RESULTS / "test_predictions.csv")
    keep_private("test_set", sender)
    update_resources(test_records_sent=len(inputs), test_requests=sender.requests_sent,
                     test_set_seconds=round(seconds, 2))
    log(f"Sent {len(inputs)} records in {sender.requests_sent} requests, "
        f"{len(sender.settings['feature_order'])} values per record, no label")
    log(f"TEST SET: {len(table)} predictions saved, "
        f"{table['record_id'].nunique()} unique record_id values, {seconds:.1f} s")


def consistency(args):
    inputs = test_inputs()
    saved = pd.read_csv(RESULTS / "test_predictions.csv")
    cases = pd.read_csv(RESULTS / "valid_cases.csv")
    package_settings = prep.read_json(MODEL / "preprocessing.json")
    limit = prep.read_json(MODEL / "threshold.json")["threshold"]

    def compare(records, endpoint_scores, endpoint_classes, group):
        local = saved_model_scores(prep.transform(records, package_settings))
        return pd.DataFrame({
            "group": group, "record_id": records["record_id"].values,
            "endpoint_score": list(endpoint_scores), "saved_model_score": local,
            "difference": abs(pd.Series(list(endpoint_scores)) - local),
            "endpoint_class": list(endpoint_classes),
            "saved_model_class": (local >= limit).astype(int)})

    table = pd.concat([
        compare(cases, cases["score"], cases["predicted_class"], "8 valid cases"),
        compare(inputs, saved["score"], saved["predicted_class"], "whole test set")])
    table["same_class"] = table["endpoint_class"] == table["saved_model_class"]
    table["within_tolerance"] = table["difference"] <= TOLERANCE
    prep.save_csv(table, RESULTS / "consistency.csv")
    for group, part in table.groupby("group", sort=False):
        log(f"{group}: same class {int(part['same_class'].sum())} of {len(part)}, "
            f"score within 0.00001 {int(part['within_tolerance'].sum())} of {len(part)}, "
            f"largest difference {part['difference'].max():.9f}")
    good = bool(table["same_class"].all() and table["within_tolerance"].all())
    log(f"CONSISTENCY: {'OK' if good else 'DIFFERENCES FOUND'}")


def timing(args):
    sender = connect("a")
    reading = prep.read_json("examples/valid_reading.json")
    times = [sender.predict(reading)["request_ms"] for _ in range(args.requests + 1)]
    warm_up, rest = times[0], times[1:]
    prep.save_csv(pd.DataFrame({"request": range(len(times)), "milliseconds": times,
                                "kind": ["warm-up"] + ["timed"] * len(rest)}),
                  RESULTS / "request_times.csv")
    summary = {"warm_up_ms": warm_up, "timed_requests": len(rest),
               "median_ms": round(percentile(rest, 50), 1),
               "p95_ms": round(percentile(rest, 95), 1), "slowest_ms": max(rest)}
    update_resources(request_times=summary, request_times_measured_from=args.measured_from)
    log(f"Warm-up request: {warm_up} ms")
    log(f"TIMING: {len(rest)} single requests, median {summary['median_ms']} ms, "
        f"95th percentile {summary['p95_ms']} ms, slowest {summary['slowest_ms']} ms")


def wait_until_gone(sagemaker, poll):
    for _ in range(60):
        left = watchdog.project_endpoints(sagemaker)
        if not left:
            return
        time.sleep(poll)
    raise RuntimeError(f"Endpoints still exist: {left}")


def delete_all(poll):
    """Delete every endpoint, configuration and model with the project prefix."""
    sagemaker = client("sagemaker")
    for slot in ("a", "b"):
        started = state().get(f"endpoint_{slot}_started")
        if started and f"{PREFIX}-ep-{slot}" in watchdog.project_endpoints(sagemaker):
            update_resources(**{f"endpoint_{slot}_active_minutes":
                                round((time.time() - started) / 60, 1)})
    for name in watchdog.delete_project_endpoints(sagemaker):
        log(f"Deleting endpoint {name}")
    wait_until_gone(sagemaker, poll)
    for name in existing_configs(sagemaker):
        sagemaker.delete_endpoint_config(EndpointConfigName=name)
        log(f"Deleted configuration {name}")
    for name in existing_models(sagemaker):
        try:
            sagemaker.delete_model(ModelName=name)
            log(f"Deleted model {name}")
        except Exception as error:
            if not watchdog.denied(error):
                raise
            log(f"The lab does not allow deleting the model entry {name}. It runs nothing.")
    return sagemaker


def existing_configs(sagemaker):
    return [n for n in CONFIGS
            if watchdog.exists(sagemaker.describe_endpoint_config, EndpointConfigName=n)]


def existing_models(sagemaker):
    return [n for n in MODELS if watchdog.exists(sagemaker.describe_model, ModelName=n)]


def delete_a(args):
    sagemaker = delete_all(args.poll)
    try:
        sagemaker.describe_endpoint(EndpointName=f"{PREFIX}-ep-a")
        raise RuntimeError("The first endpoint still exists")
    except Exception as error:
        if isinstance(error, RuntimeError):
            raise
        log(f"Check: {error}")
    log("ENDPOINT A DELETED")


def recreate(args):
    """Build a second deployment only from the saved package."""
    expected = prep.read_json(FROZEN)["model_sha256"]
    s3, bucket = client("s3"), state()["bucket"]
    key = f"{PREFIX}/final/model.tar.gz"
    s3.upload_file(str(ARTIFACT), bucket, key)
    copy = WORK / "recreate_check.tar.gz"
    s3.download_file(bucket, key, str(copy))
    found = prep.sha256_file(copy)
    copy.unlink()
    log(f"Frozen SHA-256   {expected}")
    log(f"Uploaded SHA-256 {found}")
    if found != expected:
        raise RuntimeError("The uploaded model is not the saved model")
    deploy("b", f"s3://{bucket}/{key}", args.poll)


def predict_b(args):
    first, sender = pd.read_csv(RESULTS / "valid_cases.csv"), connect("b")
    answers = [sender.predict(r) for r in readings_from(first)]
    table = first[["case", "record_id"]].copy()
    table["class_a"], table["score_a"] = first["predicted_class"], first["score"]
    table["class_b"] = [a["predicted_class"] for a in answers]
    table["score_b"] = [a["score"] for a in answers]
    table["http_status_b"] = [a["http_status"] for a in answers]
    table["same_answer"] = (table["class_a"] == table["class_b"]) & (
        (table["score_a"] - table["score_b"]).abs() <= TOLERANCE)
    prep.save_csv(table, RESULTS / "recreation_check.csv")
    keep_private("recreated", sender)
    log(table.to_string(index=False))
    log(f"RECREATED ENDPOINT {sender.endpoint_name}: "
        f"{int(table['same_answer'].sum())} of {len(table)} answers are the same")


def cleanup(args):
    sagemaker = delete_all(args.poll)
    s3, bucket = client("s3"), state()["bucket"]
    for name in ("model.tar.gz", "preprocessing.json", "schema.json", "threshold.json",
                 "versions.json", "FROZEN.json"):
        if (MODEL / name).exists():
            s3.upload_file(str(MODEL / name), bucket, f"{PREFIX}/final/{name}")
    if (RESULTS / "test_predictions.csv").exists():
        s3.upload_file(str(RESULTS / "test_predictions.csv"), bucket,
                       f"{PREFIX}/final/test_predictions.csv")
    for item in s3.list_objects_v2(Bucket=bucket, Prefix=f"{PREFIX}/").get("Contents", []):
        if item["Key"].startswith(f"{PREFIX}/final/"):
            continue
        try:
            s3.delete_object(Bucket=bucket, Key=item["Key"])
        except Exception as error:
            log(f"The lab does not allow deleting S3 files ({error_code(error)})")
            break
    kept = s3.list_objects_v2(Bucket=bucket, Prefix=f"{PREFIX}/").get("Contents", [])
    listing = "\n".join(f"{k['Key']}  {k['Size']:,} bytes" for k in kept)
    save_masked("s3_listing.txt", "Kept in storage after cleanup:\n" + listing)
    counts = {
        "endpoints": len(watchdog.project_endpoints(sagemaker)),
        "endpoint configurations": len(existing_configs(sagemaker)),
        "models": len(existing_models(sagemaker)),
    }
    save_masked("cleanup.json", {"checked_at": now().isoformat(timespec="seconds"), **counts})
    update_resources(kept_in_storage_bytes=sum(k["Size"] for k in kept),
                     kept_in_storage_files=len(kept))
    log("Kept in S3:\n" + listing)
    log("CLEANUP: " + ", ".join(f"{k} {v}" for k, v in counts.items()))


def export(args):
    make_zip("export.zip", [MODEL, RESULTS, LOGS, PRIVATE])


STEPS = {
    "preflight": preflight, "upload": upload, "train": train, "fetch-model": fetch_model,
    "freeze": freeze, "package": package, "deploy-a": deploy_a, "valid": valid,
    "invalid": invalid, "test-set": test_set, "consistency": consistency, "timing": timing,
    "delete-a": delete_a, "recreate": recreate, "predict-b": predict_b,
    "cleanup": cleanup, "export": export,
}
NEEDS_ENDPOINT = {"deploy-a", "valid", "invalid", "test-set", "consistency", "timing",
                  "recreate", "predict-b"}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Runbook steps for the AWS session.")
    parser.add_argument("step", choices=STEPS)
    parser.add_argument("--kernel", default="terminal")
    parser.add_argument("--measured-from", default="notebook in the same region")
    parser.add_argument("--requests", type=int, default=30)
    parser.add_argument("--poll", type=float, default=10)
    args = parser.parse_args(argv)
    log(f"--- {args.step} ---")
    try:
        STEPS[args.step](args)
        return 0
    except Exception as error:
        buffer = io.StringIO()
        traceback.print_exc(file=buffer)
        save_masked(f"error_{args.step}.txt", buffer.getvalue())
        log(f"STEP FAILED: {type(error).__name__}: {error}")
        if args.step in NEEDS_ENDPOINT:
            try:
                gone = watchdog.delete_project_endpoints(client("sagemaker"))
                log(f"Endpoints deleted for safety: {gone or 'none existed'}")
            except Exception as second:
                log(f"Safety delete failed: {error_code(second)}. The timer is still on.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
