"""Single-writer, resumable Colab workflow; defaults to all phases including gated release."""

import argparse
import fcntl
import os
import sys
from pathlib import Path

from common import META, ROOT, ensure, now, read, run, save, sha


def workflow(stop):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    from check_all import audit, write_tables
    from cohort import sample
    from design import checked_split
    from external import external
    from fit import all_fits
    from predict import RELEASE, predict, release
    from reporting import report
    from selfcheck import selfcheck
    from splits import split

    stages = [
        "selfcheck",
        "atlas",
        "split",
        "primary",
        "explore",
        "public",
        "coarse",
        "mdcath",
        "external",
        "prelock_tables",
        "prelock_audit",
        "release",
        "tables",
        "audit",
        "report",
    ]
    ensure(stop in stages, "unknown stop stage")

    def action(stage, info):
        if stage == "selfcheck":
            selfcheck()
        elif stage == "atlas":
            sample()
        elif stage == "split":
            ensure(
                read(META / "atlas.json")["plan"] == sha(META / "sampling.json"),
                "sample plan changed",
            )
            if not (META / "split.json").exists():
                split(read(META / "atlas.json")["entries"])
            checked_split()
        elif stage == "primary":
            all_fits("strict", True)
            predict("open", True)
        elif stage == "explore":
            all_fits("strict")
            predict("open")
        elif stage == "public":
            all_fits("public")
            predict("published")
        elif stage == "coarse":
            all_fits("coarse")
            predict("matched")
        elif stage == "mdcath":
            external()
        elif stage == "external":
            predict("external")
        elif stage == "release":
            release(info)
        elif stage.endswith("tables"):
            write_tables(stage == "tables")
        elif stage.endswith("audit"):
            audit(stage == "audit")
        elif stage == "report":
            report()

    for stage in stages:
        marker = ROOT / "stages" / (stage + ".json")
        if marker.exists():
            doc = read(marker)
            ensure(
                doc["stage"] == stage and doc["complete"], "inconsistent stage receipt"
            )
            print("RESUME — already complete:", stage, flush=True)
        elif stage == "release" and (RELEASE / "completed.json").exists():
            print(
                "Release already sealed. Proceeding to saved-forecast audit.",
                flush=True,
            )
        else:
            with run(stage) as info:
                action(stage, info)
            save(
                marker,
                dict(
                    stage=stage,
                    git=info["git"],
                    utc=now(),
                    complete=True,
                    wall_seconds=info["wall_seconds"],
                    environment=info["environment"],
                ),
            )
        if stage == stop:
            break


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--through", default="report")
    args = p.parse_args()
    ensure(not sys.flags.optimize, "do not use python -O")
    ensure(
        Path("/content/drive/MyDrive").is_dir() and os.path.ismount("/content/drive"),
        "mount Drive in Colab first",
    )
    with open("/content/beat-ma-v2.writer", "a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        workflow(args.through)
