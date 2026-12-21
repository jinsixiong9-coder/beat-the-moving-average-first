"""Drive-only figures and accounting. Never add a forecast or a plot to Git."""

from collections import Counter
from io import BytesIO

from check_all import csvrows
from common import META, ROOT, ensure, put, read, save, sha


def report():
    import matplotlib.pyplot as plt

    base = ROOT / "tables/final"
    done = read(ROOT / "audit/final.json")
    ensure(
        all(sha(base / n) == h for n, h in done["tables"].items()), "unverified tables"
    )
    logs = [read(p) for p in (ROOT / "logs").glob("*.json")]
    wall = Counter()
    for r in logs:
        if r.get("gpu") and "wall_seconds" in r:
            wall[r["gpu"]] += r["wall_seconds"]
    split = read(META / "split.json")
    sample = read(META / "sampling.json")
    ext = read(META / "mdcath.json")
    result = dict(
        primary=csvrows(base / "primary.csv")[0],
        catalogue=sample["total"],
        strata=sample["quotas"],
        exclusion_counts=dict(Counter(x["reason"] for x in sample["excluded"])),
        qc_failures=len(read(META / "atlas.json")["rejections"]),
        split_sizes={k: len(v) for k, v in split["bins"].items()},
        strict_leaks=split["leaks"],
        public_sizes={k: len(v) for k, v in split["public"]["roles"].items()},
        public_overlap_counts={k: len(v) for k, v in split["public"]["leaks"].items()},
        md_domains=len(ext["entries"]),
        md_topology_status=dict(
            Counter(str(x["overlap"]) for x in ext["entries"].values())
        ),
        gpu_attached_stage_seconds=dict(wall),
        incomplete_logs=sum(
            "wall_seconds" not in r and r["stage"] != "report" for r in logs
        ),
        note="Measured stage wall time on GPU runtimes through the audit, not an invoice, allocation lifetime or active CUDA-kernel time.",
        release=read(ROOT / "release/started.json"),
        finished=read(ROOT / "release/completed.json")["utc"],
    )
    # A crash after this write must not overwrite the original accounting cut.
    if not (ROOT / "report.json").exists():
        save(ROOT / "report.json", result)
    rows = csvrows(base / "native.csv") + csvrows(base / "matched_grid.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for ax, (label, panels) in zip(
        axes,
        [
            ("Native cadence", ["legacy32", "open", "published", "locked"]),
            ("Matched 1 ns cadence", ["matched", "external"]),
        ],
    ):
        ax.axhline(0, color="#88949e", lw=1)
        for panel in panels:
            v = [
                r
                for r in rows
                if r["panel"] == panel
                and r["model"] == "M9_L1"
                and r["reference"] == "W1"
            ]
            if not v:
                continue
            ax.plot(
                [str(int(r["ps"]) / 1000) for r in v],
                [float(r["mean_gain_pct"]) for r in v],
                marker="o",
                label=f"{panel} (n={v[0]['n']})",
            )
        ax.set(
            title=label,
            xlabel="Forecast horizon (ns)",
            ylabel="Mean within-entry MAE reduction (%)",
        )
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Absolute-loss MLP versus W1 · positive favors MLP")
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=180)
    plt.close(fig)
    p = ROOT / "figures/summary.png"
    if not p.exists():
        put(p, buf.getvalue())
    print(read(ROOT / "report.json"), flush=True)
