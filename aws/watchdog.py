"""Auto-delete timer. It runs on its own and deletes every project endpoint at the deadline.

    nohup python -m aws.watchdog --minutes 45 > work/watchdog.log 2>&1 &
"""
import argparse
import json
import os
import signal
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

PREFIX = "it7207cap"
TIMER_FILE = Path("work/timer.json")
BAHRAIN = timezone(timedelta(hours=3))


def project_endpoints(sagemaker):
    """Names of endpoints that start with the project prefix, and no others."""
    names, token = [], None
    while True:
        extra = {"NextToken": token} if token else {}
        page = sagemaker.list_endpoints(NameContains=PREFIX, MaxResults=100, **extra)
        names += [e["EndpointName"] for e in page["Endpoints"]
                  if e["EndpointName"].startswith(PREFIX)]
        token = page.get("NextToken")
        if not token:
            return names


def delete_project_endpoints(sagemaker):
    """Delete the project endpoints. One failure does not stop the others."""
    deleted = []
    for name in project_endpoints(sagemaker):
        try:
            sagemaker.delete_endpoint(EndpointName=name)
            deleted.append(name)
        except Exception as error:  # keep going: the next round tries again
            print(f"Could not delete {name}: {type(error).__name__}", flush=True)
    return deleted


def read_timer(path=TIMER_FILE):
    return json.loads(Path(path).read_text()) if Path(path).exists() else None


def timer_is_running(path=TIMER_FILE, now=None):
    """True when a timer process has checked in lately and its deadline is ahead."""
    timer = read_timer(path)
    now = now or time.time()
    return bool(timer) and timer["deadline"] > now and now - timer["last_seen"] < 90


def stop_older_timer(path=TIMER_FILE):
    timer = read_timer(path)
    if timer and timer["pid"] != os.getpid() and timer_is_running(path):
        try:
            os.kill(timer["pid"], signal.SIGTERM)
        except OSError:
            pass


def run(sagemaker, minutes, path=TIMER_FILE, sleep=time.sleep, clock=time.time, rounds=6):
    """Wait until the deadline, then delete, and check again until nothing is left."""
    deadline = clock() + minutes * 60
    stop_older_timer(path)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    text = datetime.fromtimestamp(deadline, BAHRAIN).strftime("%H:%M:%S")
    print(f"Timer started. All {PREFIX} endpoints are deleted at {text} Bahrain time.",
          flush=True)
    while True:
        Path(path).write_text(json.dumps(
            {"pid": os.getpid(), "deadline": deadline, "last_seen": clock()}))
        left = deadline - clock()
        if left <= 0:
            break
        sleep(min(20, left))
    for _ in range(rounds):
        try:
            deleted = delete_project_endpoints(sagemaker)
            print(f"Deadline reached. Deleted: {deleted or 'nothing to delete'}", flush=True)
            if not deleted:
                return
        except Exception as error:
            print(f"Timer error: {type(error).__name__}", flush=True)
        sleep(30)


def main():
    parser = argparse.ArgumentParser(description="Delete project endpoints after a delay.")
    parser.add_argument("--minutes", type=float, required=True)
    parser.add_argument("--region")
    args = parser.parse_args()
    import boto3

    run(boto3.client("sagemaker", region_name=args.region), args.minutes)


if __name__ == "__main__":
    main()
