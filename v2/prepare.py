"""Entry point for Colab acquisition. Imports and static checks do not start a run."""

import argparse

from cohort import catalogue, sample
from common import META, ensure, read, run, sha
from splits import split

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["catalogue", "atlas", "split", "mdcath"])
    stage = p.parse_args().stage
    with run(stage):
        if stage == "catalogue":
            catalogue()
        elif stage == "atlas":
            sample()
        elif stage == "split":
            panel = read(META / "atlas.json")
            ensure(
                panel["plan"] == sha(META / "sampling.json"), "sampling plan changed"
            )
            split(panel["entries"])
        else:
            from external import external

            external()
