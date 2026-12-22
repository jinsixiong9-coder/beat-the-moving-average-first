"""Run this cell only inside a trusted, private Colab GPU notebook. No secrets in URLs."""

import os
import subprocess
import tempfile
from pathlib import Path

from google.colab import drive, userdata


def checkout():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("GPU unavailable; do not start the experiment on CPU")
    url = "https://github.com/jinsixiong9-coder/beat-the-moving-average-first.git"
    branch = "v2-jcim"
    repo = Path("/content/beat-ma-v2")
    # The temporary helper contains no credential. Only the git child receives it.
    with tempfile.TemporaryDirectory(dir="/content") as tmp:
        helper = Path(tmp) / "askpass"
        helper.write_text(
            '#!/bin/sh\ncase "$1" in *Username*) echo x-access-token;; *Password*) printf "%s\\n" "$COLAB_PAT";; *) exit 1;; esac\n'
        )
        helper.chmod(0o700)

        def git(*args, cwd="/content"):
            env = dict(
                os.environ,
                LC_ALL="C",
                GIT_ASKPASS=str(helper),
                GIT_TERMINAL_PROMPT="0",
                COLAB_PAT=userdata.get("GITHUB_TOKEN").strip()
                if args[0] in ("clone", "fetch", "ls-remote")
                else "",
            )
            result = subprocess.run(
                [
                    "git",
                    "-c",
                    "credential.helper=",
                    "-c",
                    "http.followRedirects=false",
                    *args,
                ],
                capture_output=True,
                text=True,
                env=env,
                cwd=cwd,
            )
            if result.returncode:
                raise RuntimeError(
                    "Git operation failed: "
                    + args[0]
                    + ". Check repo Contents: read access and checkout state."
                )
            return result.stdout.strip()

        if not repo.exists():
            git("clone", "--single-branch", "--branch", branch, url, str(repo))
        else:
            if git("remote", "get-url", "origin", cwd=repo) != url or git(
                "status", "--porcelain", cwd=repo
            ):
                raise RuntimeError(
                    "Unexpected or dirty checkout; refusing to overwrite"
                )
            git("fetch", "origin", branch, cwd=repo)
            git("merge", "--ff-only", "origin/" + branch, cwd=repo)
        revision = git("rev-parse", "HEAD", cwd=repo)
        if (
            git("ls-remote", "--heads", url, "refs/heads/" + branch, cwd=repo).split()[
                0
            ]
            != revision
        ):
            raise RuntimeError("Execution revision is not the pushed branch tip")
        git(
            "merge-base",
            "--is-ancestor",
            "e1cd3b59422f1a96455c9929e668c8a0b70f5329",
            revision,
            cwd=repo,
        )
    os.chdir(repo)
    print(
        "Pushed revision",
        revision,
        "GPU",
        torch.cuda.get_device_name(),
        "CUDA",
        torch.version.cuda,
        "torch",
        torch.__version__,
    )


checkout()
drive.mount("/content/drive")
