"""Group definitions. Deliberately accepts metadata, never a forecast or error."""

import csv
import itertools
import subprocess
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from cohort import rank
from common import CFG, META, ROOT, ensure, fetch, put, save, sha


def fasta(seqs):
    return "".join(f">{k}\n{seqs[k]}\n" for k in sorted(seqs))


def mmseqs(query, target=None):
    """Run a sensitive pair search alongside single-step connected-component clustering."""
    flags = [
        "--min-seq-id",
        "0.30",
        "-c",
        "0.80",
        "--cov-mode",
        "0",
        "--seq-id-mode",
        "0",
        "--alignment-mode",
        "3",
        "--threads",
        "2",
        "-s",
        "7.5",
        "--max-seqs",
        "10000",
        "-v",
        "1",
    ]
    commands = []
    with tempfile.TemporaryDirectory(dir="/content") as d:

        def cmd(*args):
            command = ["mmseqs", *args]
            commands.append(command)
            subprocess.run(command, cwd=d, check=True)

        base = Path(d)
        (base / "q.fa").write_text(fasta(query))
        (base / "t.fa").write_text(fasta(query if target is None else target))
        groups = []
        if target is None:
            cmd(
                "easy-cluster",
                "q.fa",
                "seq",
                "tmp_c",
                *flags,
                "--cluster-mode",
                "1",
                "--single-step-clustering",
                "1",
            )
            groups = sorted(
                [
                    line.split("\t")
                    for line in (base / "seq_cluster.tsv").read_text().splitlines()
                ]
            )
            ensure(
                Counter(x[1] for x in groups) == Counter(query.keys()),
                "incomplete MMseqs2 clusters",
            )
        cmd(
            "easy-search",
            "q.fa",
            "t.fa",
            "hits.tsv",
            "tmp_s",
            *flags,
            "--format-output",
            "query,target,fident,qcov,tcov",
        )
        hits = sorted(
            [line.split("\t") for line in (base / "hits.tsv").read_text().splitlines()]
        )
        for a, b, i, q, t in hits:
            ensure(
                a in query and b in (query if target is None else target),
                "unexpected MMseqs2 id",
            )
            ensure(
                0.299 <= float(i) <= 1 and min(float(q), float(t)) >= 0.799,
                "identity/coverage convention",
            )
        return dict(
            groups=groups,
            hits=hits,
            commands=commands,
            version=subprocess.check_output(["mmseqs", "version"], text=True).strip(),
        )


def components(entries, match):
    parent = {k: k for k in entries}

    def root(a):
        while a != parent[a]:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        u, v = sorted((root(a), root(b)))
        parent[v] = u

    for a, b, *_ in match["groups"] + match["hits"]:
        union(a, b)
    for field in ("topologies", "uniprot"):
        labels = {}
        for k, item in entries.items():
            for label in item[field]:
                union(k, labels.setdefault(label, k))
    by = defaultdict(list)
    for k in entries:
        by[root(k)].append(k)
    return [sorted(v) for v in by.values()]


def partition(groups, targets, stage):
    bins = [[] for _ in targets]
    loads = [0] * len(targets)
    for g in sorted(groups, key=lambda g: (-len(g), rank(stage, ",".join(sorted(g))))):
        # Increment in the prespecified size-weighted sum of squared deviations.
        j = min(
            range(len(targets)),
            key=lambda i: (
                ((loads[i] + len(g) - targets[i]) ** 2 - (loads[i] - targets[i]) ** 2)
                / targets[i]
            ),
        )
        bins[j].append(g)
        loads[j] += len(g)
    ensure(min(loads) > 0, "empty split bin: " + stage)
    return bins


def audit(entries, match, bins):
    keys = list(itertools.chain.from_iterable(bins.values()))
    ensure(
        len(keys) == len(set(keys)) and set(keys) <= set(entries),
        "duplicate or invalid ID",
    )
    owner = {k: name for name, ids in bins.items() for k in ids}
    leaks = {}
    for field in ("topologies", "uniprot"):
        seen = defaultdict(set)
        for k, name in owner.items():
            for lab in entries[k][field]:
                seen[lab].add(name)
        leaks[field] = sorted(k for k, v in seen.items() if len(v) > 1)
    labels = defaultdict(set)
    for a, b in match["groups"]:
        if b in owner:
            labels[a].add(owner[b])
    leaks["clusters"] = sorted(k for k, v in labels.items() if len(v) > 1)
    leaks["hits"] = [
        [a, b]
        for a, b, *_ in match["hits"]
        if a in owner and b in owner and owner[a] != owner[b]
    ]
    return leaks


def strict_split(entries, match):
    groups = components(entries, match)
    dev, test = partition(groups, [96, 54], "main")
    opened, locked = partition(test, [24, 30], "test")
    bins = {}
    for name, part in [("dev", dev), ("open", opened), ("locked", locked)]:
        size = sum(map(len, part))
        for j, chunks in enumerate(partition(part, [size / 4] * 4, name)):
            bins[f"{name}{j}"] = sorted(itertools.chain.from_iterable(chunks))
    ensure(
        set().union(*map(set, bins.values())) == set(entries), "incomplete partition"
    )
    leaks = audit(entries, match, bins)
    ensure(not any(leaks.values()), "group leakage")
    return dict(
        bins=bins,
        components=sorted(groups),
        leaks=leaks,
        counts={
            b: dict(Counter(entries[k]["stratum"] for k in ids))
            for b, ids in bins.items()
        },
    )


def published(entries, locked, match):
    definitions = {}
    eligible = set(entries) - set(locked)
    for project, ref in CFG["public"].items():
        roles = {}
        for role in ("train", "val", "test"):
            fn = f"atlas_{role}.csv"
            p = ROOT / "sources/public" / project / fn
            receipt = fetch(
                f"https://raw.githubusercontent.com/bjing2016/{project}/{ref}/splits/{fn}",
                p,
            )
            ensure(sha(p) == receipt["sha256"], "public CSV changed")
            with p.open(encoding="utf-8-sig", newline="") as f:
                ids = {r["name"].strip() for r in csv.DictReader(f)}
            roles[role] = sorted(eligible & ids)
        leaks = audit(entries, match, roles)
        definitions[project] = dict(
            roles=roles,
            leaks=leaks,
            usable=all(roles.values()),
            unmatched=sorted(eligible - set().union(*map(set, roles.values()))),
        )
    for role in ("train", "val", "test"):
        ensure(
            len(
                {
                    sha(ROOT / "sources/public" / p / f"atlas_{role}.csv")
                    for p in CFG["public"]
                }
            )
            == 1,
            "pinned public manifests differ; investigate before fitting",
        )
    ensure(
        definitions["mdgen"] == definitions["alphaflow"], "public assignments differ"
    )
    return definitions["mdgen"]


def split(entries):
    seq = {k: r["sequence"] for k, r in entries.items()}
    put(META / "atlas.fa", fasta(seq).encode())
    match = mmseqs(seq)
    save(META / "mmseqs.json", match)
    result = strict_split(entries, match)
    locked = set().union(*(set(result["bins"][f"locked{j}"]) for j in range(4)))
    result["public"] = published(entries, locked, match)
    result["inputs"] = {
        name: sha(META / name)
        for name in ("atlas.json", "mmseqs.json", "atlas.fa", "sampling.json")
    }
    save(META / "split.json", result)
    print(
        "strict sizes",
        {k: len(v) for k, v in result["bins"].items()},
        "leakage",
        result["leaks"],
        flush=True,
    )
    print(
        "public sizes",
        {k: len(v) for k, v in result["public"]["roles"].items()},
        "overlaps",
        {k: len(v) for k, v in result["public"]["leaks"].items()},
        flush=True,
    )
