"""The whole runbook against a fake AWS, with made-up rows. No AWS account is needed."""
import io
import json
import shutil
import tarfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xgboost

from aws import steps, watchdog
from src import prep
from tests.test_prep import make_raw

REPO = Path(__file__).parents[1]


class NotFound(Exception):
    response = {"Error": {"Code": "ValidationException"}}


class LimitExceeded(Exception):
    response = {"Error": {"Code": "ResourceLimitExceeded"}}


class AccessDenied(Exception):
    response = {"Error": {"Code": "AccessDenied"}}


class FakeAWS:
    """One object that plays S3, SageMaker, the runtime, STS and the log service."""

    def __init__(self):
        self.objects, self.models, self.configs, self.endpoints = {}, {}, {}, {}
        self.jobs, self.refuse, self.invocations, self.urls = {}, set(), 0, {}

    # S3
    def create_bucket(self, Bucket, **_):
        if "bucket" in self.refuse:
            raise LimitExceeded("refused")

    def list_buckets(self): return {"Buckets": [{"Name": "c1-labbucket-x"}]}
    def put_object(self, Bucket, Key, Body): self.objects[Key] = Body
    def delete_object(self, Bucket, Key):
        if "s3-delete" in self.refuse:
            raise AccessDenied("refused")
        self.objects.pop(Key, None)

    def upload_file(self, path, bucket, key): self.objects[key] = Path(path).read_bytes()
    def download_file(self, bucket, key, path): Path(path).write_bytes(self.objects[key])

    def list_objects_v2(self, Bucket, Prefix):
        return {"Contents": [{"Key": k, "Size": len(v)} for k, v in self.objects.items()
                             if k.startswith(Prefix)]}

    # STS and logs
    def get_caller_identity(self): return {"Account": "123456789012"}
    def describe_log_streams(self, **_): return {"logStreams": [{"logStreamName": "x"}]}
    def get_log_events(self, **_): return {"events": [{"message": "[199]#011train-aucpr"}]}

    # Training
    def create_training_job(self, **job):
        instance = job["ResourceConfig"]["InstanceType"]
        if instance in self.refuse:
            raise LimitExceeded(f"limit for arn:aws:iam::123456789012:role/Lab {instance}")
        assert all(isinstance(v, str) for v in job["HyperParameters"].values())
        rows = pd.read_csv(io.BytesIO(self.objects["it7207cap/input/train/train.csv"]),
                           header=None).to_numpy()
        params = {k: v for k, v in job["HyperParameters"].items() if k != "num_round"}
        booster = xgboost.train(params, xgboost.DMatrix(rows[:, 1:], rows[:, 0]), 20)
        content, buffer = bytes(booster.save_raw("ubj")), io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
            info = tarfile.TarInfo("xgboost-model")
            info.size = len(content)
            archive.addfile(info, io.BytesIO(content))
        self.objects["it7207cap/out/model.tar.gz"] = buffer.getvalue()
        self.jobs[job["TrainingJobName"]] = instance

    def describe_training_job(self, TrainingJobName):
        return {"TrainingJobName": TrainingJobName, "TrainingJobStatus": "Completed",
                "TrainingTimeInSeconds": 60, "BillableTimeInSeconds": 60,
                "ModelArtifacts": {"S3ModelArtifacts": "s3://b/it7207cap/out/model.tar.gz"}}

    # Hosting
    def create_model(self, ModelName, ExecutionRoleArn, PrimaryContainer):
        self.models[ModelName] = PrimaryContainer["ModelDataUrl"].split("/", 3)[3]
        self.urls[ModelName] = PrimaryContainer["ModelDataUrl"]

    def create_endpoint_config(self, EndpointConfigName, ProductionVariants):
        self.configs[EndpointConfigName] = ProductionVariants[0]

    def create_endpoint(self, EndpointName, EndpointConfigName):
        if self.configs[EndpointConfigName]["InstanceType"] in self.refuse:
            raise LimitExceeded("limit")
        self.endpoints[EndpointName] = self.configs[EndpointConfigName]["ModelName"]

    def describe_endpoint(self, EndpointName):
        if EndpointName not in self.endpoints:
            raise NotFound(f"Could not find endpoint {EndpointName}")
        return {"EndpointStatus": "InService"}

    def delete_endpoint(self, EndpointName):
        if "endpoint-delete" in self.refuse:
            raise AccessDenied("refused")
        del self.endpoints[EndpointName]

    def describe_endpoint_config(self, EndpointConfigName):
        if EndpointConfigName not in self.configs:
            raise NotFound("Could not find endpoint configuration")

    def describe_model(self, ModelName):
        if ModelName not in self.models:
            raise NotFound("Could not find model")
        return {"PrimaryContainer": {"ModelDataUrl": self.urls[ModelName]}}

    def delete_endpoint_config(self, EndpointConfigName): del self.configs[EndpointConfigName]

    def delete_model(self, ModelName):
        if "model-delete" in self.refuse:
            raise AccessDenied("refused")
        del self.models[ModelName]

    def list_endpoints(self, NameContains, MaxResults=100):
        if "list" in self.refuse:
            raise AccessDenied("refused")
        return {"Endpoints": [{"EndpointName": n} for n in self.endpoints if NameContains in n]}

    def invoke_endpoint(self, EndpointName, ContentType, Accept, Body):
        self.invocations += 1
        with tarfile.open(fileobj=io.BytesIO(
                self.objects[self.models[self.endpoints[EndpointName]]])) as archive:
            model = archive.extractfile("xgboost-model").read()
        rows = np.array([[float(v) for v in line.split(",")] for line in Body.split("\n")])
        assert rows.shape[1] == 8
        scores = xgboost.Booster(model_file=bytearray(model)).predict(xgboost.DMatrix(rows))
        return {"Body": io.BytesIO("\n".join(str(s) for s in scores).encode() + b"\n"),
                "ResponseMetadata": {"HTTPStatusCode": 200, "RequestId": "r"}}


@pytest.fixture
def lab(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    parts = prep.split(prep.select_columns(make_raw(1000)))
    package = prep.fit_preprocessing(parts["train"])
    prep.write_json("model/preprocessing.json", package)
    prep.write_json("model/schema.json", {"training_ranges": {}})
    prep.write_json("config/settings.json", {"region": "us-east-1", "role_name": "LabRole"})
    for name in ("train", "validation"):
        features = prep.transform(parts[name], package)
        features.insert(0, "failure", parts[name]["failure"])
        prep.save_csv(features, f"data/{name}.csv", header=False)
        prep.save_csv(parts[name], f"data/{name}_clean.csv")
    test = parts["test"]
    prep.save_csv(test[["record_id"] + prep.INPUT_FIELDS], "data/test_inputs.csv")
    prep.save_csv(test[["record_id", "failure"]], "data/test_labels.csv")
    prep.write_json("bundle.json", {"dataset_sha256": "x", "files": {
        "data/train.csv": prep.sha256_file("data/train.csv")}})
    shutil.copytree(REPO / "examples", "examples")
    aws = FakeAWS()
    monkeypatch.setattr(steps, "client", lambda name: aws)
    return aws


def run(*names):
    return [steps.main([name, "--poll", "0", "--requests", "5"]) for name in names]


def start_timer():
    prep.write_json(watchdog.TIMER_FILE, {
        "pid": 0, "deadline": time.time() + 600, "last_seen": time.time()})


@pytest.mark.parametrize("refuse", [set(), {"bucket", "list", "s3-delete", "model-delete"}])
def test_whole_runbook(lab, refuse):
    """Once with full rights and once with the limits of a restricted lab role."""
    lab.refuse = refuse
    lab.endpoints["someone-else"] = "other"
    assert run("preflight", "upload", "train", "fetch-model", "freeze", "package") == [0] * 6
    start_timer()
    assert run("deploy-a", "valid", "invalid", "test-set", "consistency", "timing",
               "delete-a") == [0] * 7
    start_timer()
    assert run("recreate", "predict-b", "cleanup", "export") == [0] * 4

    predictions = pd.read_csv("results/test_predictions.csv")
    assert len(predictions) == 150 and predictions["record_id"].is_unique
    assert pd.read_csv("results/invalid_cases.csv")["passed"].all()
    assert pd.read_csv("results/valid_cases.csv")["request_worked"].all()
    assert pd.read_csv("results/consistency.csv")["within_tolerance"].all()
    assert pd.read_csv("results/recreation_check.csv")["same_answer"].all()
    assert lab.endpoints == {"someone-else": "other"} and not lab.configs
    left = prep.read_json("work/logs/cleanup.json")
    assert left["endpoints"] == 0 and left["endpoint configurations"] == 0
    assert left["models"] == len(lab.models) == (2 if refuse else 0)
    if not refuse:
        assert all(key.startswith("it7207cap/final/") for key in lab.objects)
    logs = "".join(p.read_text() for p in Path("work/logs").iterdir())
    assert "123456789012" not in logs and "LabRole" not in logs
    assert steps.state()["bucket"] not in logs


def test_test_set_and_deployment_need_the_freeze(lab):
    run("preflight", "upload", "train", "fetch-model")
    start_timer()
    assert run("test-set", "valid", "deploy-a") == [1, 1, 1]
    assert lab.endpoints == {} and lab.invocations == 0


def test_no_endpoint_without_a_running_timer(lab):
    run("preflight", "upload", "train", "fetch-model", "freeze")
    assert run("deploy-a") == [1]
    assert lab.endpoints == {}


def test_only_one_training_job(lab):
    run("preflight", "upload")
    assert run("train", "train") == [0, 1]
    assert len(lab.jobs) == 1


def test_next_instance_when_one_is_refused(lab):
    lab.refuse = {"ml.m5.large"}
    assert run("preflight", "upload", "train") == [0, 0, 0]
    assert list(lab.jobs.values()) == ["ml.m5.xlarge"]


def test_lab_bucket_is_used_when_creation_is_refused(lab):
    lab.refuse = {"bucket"}
    assert run("preflight") == [0]
    assert steps.state()["bucket"] == "c1-labbucket-x"
    assert "c1-labbucket-x" not in Path("work/logs/aws_steps.log").read_text()


def test_preflight_stops_when_endpoints_cannot_be_deleted(lab):
    lab.refuse = {"endpoint-delete"}
    assert run("preflight") == [1]


def test_cleanup_reports_files_that_the_lab_keeps(lab):
    lab.refuse = {"s3-delete"}
    assert run("preflight", "upload", "train", "fetch-model", "freeze", "cleanup") == [0] * 6
    assert "input/train/train.csv" in Path("work/logs/s3_listing.txt").read_text()


def test_freeze_happens_once(lab):
    run("preflight", "upload", "train", "fetch-model")
    assert run("freeze", "freeze") == [0, 1]


def test_mask_hides_accounts_but_not_scores_or_hashes(lab):
    steps.remember(bucket="it7207cap-abcd1234")
    text = steps.mask("s3://it7207cap-abcd1234/x arn:aws:sts::123456789012:assumed-role/v/u "
                      "123456789012 0.123456789012 a123456789012f 683313688378")
    assert "abcd1234" not in text and "assumed-role" not in text
    assert text.count("<account>") == 1
    assert "0.123456789012" in text and "683313688378" in text


@pytest.mark.parametrize("refuse", [set(), {"list"}])
def test_watchdog_deletes_only_project_endpoints(tmp_path, refuse):
    aws = FakeAWS()
    aws.refuse = refuse
    aws.endpoints = {"it7207cap-ep-a": "m", "other": "m", "my-it7207cap-copy": "m"}
    clock = iter(range(0, 100000, 30))
    watchdog.run(aws, 1, tmp_path / "timer.json", sleep=lambda s: None,
                 clock=lambda: next(clock))
    assert set(aws.endpoints) == {"other", "my-it7207cap-copy"}
    assert json.loads((tmp_path / "timer.json").read_text())["deadline"] == 60
