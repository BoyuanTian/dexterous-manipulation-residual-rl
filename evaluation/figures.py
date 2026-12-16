"""Rebuild the five experiment figures offline with python -m evaluation.figures."""

from itertools import chain
from math import ceil
from pathlib import Path

from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from . import compare
from .compare import DEV_STARTS, GROUPS, METHODS, SEEDS, STEPS, grouped, successes

OUT = Path(__file__).resolve().parents[1] / "assets" / "figures"
INK, MUTED, GRID = "#162B3D", "#4B6372", "#DFE7EE"
NAMES = {
    "scripted": "Script",
    "uniform": "Uniform",
    "success_rate_curriculum": "Success-rate",
    "failure_aware_curriculum": "Failure-aware",
}
COLORS = dict(zip(NAMES, ["#748596", "#416B94", "#00776E", "#B45316"]))
SEED_STYLES = {"31": ("o", "#395D98"), "47": ("s", "#AE4774"), "89": ("^", "#198272")}
GROUP_NAMES = {
    "familiar_training": "Familiar",
    "other_single_factor": "Single factor",
    "reserved_combinations": "Reserved",
}


def canvas(title, subtitle, height=4.2):
    fig = Figure(figsize=(10, height), facecolor="white")
    fig.text(0.04, 1 - 0.40 / height, title, size=18, weight="bold", color=INK)
    fig.text(0.04, 1 - 0.71 / height, subtitle, size=11, color=MUTED)
    return fig


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=200)


def chart(fig, bounds, grid_axis):
    ax = fig.add_axes(bounds)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color=GRID, lw=0.8)
    ax.tick_params(length=0, pad=6, labelsize=10.5, colors=MUTED)
    return ax


def development(runs):
    n = len(DEV_STARTS)
    baseline = next(iter(runs.values())).counts[0]  # Zero residual, checked against the script.
    threshold = ceil(0.9 * n)
    fig = canvas(
        "Development success during training",
        f"Each point counts successes on the same {n} starts. The target is at least 90%.",
        height=4.95,
    )
    for col, method in enumerate(METHODS):
        ax = chart(fig, [0.076 + 0.31 * col, 0.192, 0.254, 0.431], "y")
        ax.set_title(NAMES[method], fontsize=12, color=INK, weight="bold", pad=11)
        ax.set(xlim=(-1600, STEPS[-1] + 1600), ylim=(-0.3, n + 0.45), yticks=range(0, n + 1, 4))
        ax.set_xticks(STEPS[::4], labels=[f"{x:,}" for x in STEPS[::4]])
        ax.tick_params(labelleft=col == 0)
        for seed in SEEDS:
            marker, color = SEED_STYLES[seed]
            ax.plot(STEPS, runs[method, seed].counts, lw=1.8, marker=marker, ms=5.5,
                    color=color, label=f"Seed {seed}", clip_on=False)
        ax.axhline(baseline, color=MUTED, ls="--", lw=1.4, zorder=1, label=f"Script ({baseline})")
        ax.axhline(threshold, color=INK, ls=":", lw=1.6, zorder=1, label=f"Target ({threshold})")
    fig.legend(*ax.get_legend_handles_labels(), ncol=5, frameon=False, loc="center",
               bbox_to_anchor=(0.5, 0.758), labelcolor=INK, fontsize=11, columnspacing=1.6)
    fig.text(0.51, 0.044, "Training control steps", size=11, ha="center", color=MUTED)
    save(fig, "development")


def heldout(rows, policies):
    fig = canvas(
        "Held-out success by controller",
        "Every policy faced the same 200 starts. Overall rates pool three seeds per training method.",
        height=4.05,
    )
    ax = chart(fig, [0.212, 0.168, 0.236, 0.515], "x")
    ax.set(xlim=(0, 100), ylim=(3.5, -0.5), yticks=[], xticks=[0, 50, 100])
    ax.xaxis.set_major_formatter(PercentFormatter(decimals=0))
    seed_positions = dict(zip(SEEDS, (0.768, 0.863, 0.958)))
    headers = [(0.04, "Controller", "left"), (0.212, "Overall success", "left"),
               (0.653, "Successes", "right")]
    headers.extend((x, f"Seed {seed}", "right") for seed, x in seed_positions.items())
    for x, header, align in headers:
        fig.text(x, 0.719, header, color=MUTED, weight="bold", size=10.5, ha=align)
    batches = grouped(rows, "method")
    for i, method in enumerate(NAMES):
        batch = batches[method,]
        rate = successes(batch) / len(batch)
        ax.barh(i, 100 * rate, height=0.47, color=COLORS[method])
        bounds = ax.get_position()
        y = bounds.y1 - bounds.height * (i + 0.5) / len(NAMES)
        fig.text(0.04, y, NAMES[method], color=INK, va="center", size=12)
        fig.text(0.533, y, f"{rate:.1%}", weight="bold", color=INK, size=12,
                 ha="right", va="center")
        fig.text(0.653, y, compare.score(batch), color=MUTED, ha="right", va="center", size=11)
        for seed, x in seed_positions.items():
            policy = policies.get((method, seed))
            label = f"{successes(policy) / len(policy):.1%}" if policy else "—"
            fig.text(x, y, label, ha="right", va="center", color=INK, size=11)
    save(fig, "heldout")


def comparison(name, title, subtitle, sections, limit):
    """Three aligned panels with a common scale and explicit percentages."""
    fig = canvas(title, subtitle, height=4.05)
    for j, (label, values) in enumerate(sections.items()):
        ax = chart(fig, [0.214 + j * 0.258, 0.177, 0.166, 0.502], "x")
        ax.set(xlim=(0, limit), ylim=(3.5, -0.5), xticks=[0, limit / 2, limit])
        ax.set_yticks(range(len(NAMES)), labels=list(NAMES.values()))
        ax.tick_params(axis="y", labelleft=j == 0, labelsize=11.5, colors=INK, pad=12)
        ax.xaxis.set_major_formatter(PercentFormatter(decimals=0))
        ax.set_title(label, loc="left", pad=11, color=INK, size=11.5, weight="bold")
        for i, method in enumerate(NAMES):
            value = values[method]
            ax.barh(i, 100 * value, height=0.47, color=COLORS[method])
            ax.text(1.41, i, f"{value:.1%}", transform=ax.get_yaxis_transform(),
                    color=INK, va="center", ha="right", size=10.8)
    save(fig, name)


def failures(rows):
    batches = grouped(rows, "method")
    sections = {}
    for name, outcome in [("Drop", "drop"), ("Hold failure", "hold_failure"),
                          ("Angular miss", "insufficient_rotation")]:
        sections[name] = {}
        for method in NAMES:
            batch = batches[method,]
            sections[name][method] = sum(r["outcome"] == outcome for r in batch) / len(batch)
    comparison(
        "failures", "Failure rates on held-out starts",
        "Each failure has one label. Rates use all requests per method (200 script, 600 learned).",
        sections, 12,
    )


def generalization(rows):
    batches = grouped(rows, "group", "method")
    sections = {}
    for group, conditions_in_group in GROUPS.items():
        label = f"{GROUP_NAMES[group]} ({len(conditions_in_group)})"
        sections[label] = {}
        for method in NAMES:
            batch = batches[group, method]
            sections[label][method] = successes(batch) / len(batch)
    comparison(
        "generalization", "Held-out success across conditions",
        "Each condition has 20 new starts per policy. The headings give the number of conditions.",
        sections, 100,
    )


CONDITIONS = {
    "nominal": "Nominal",
    "friction_0.6": "Friction 0.6",
    "friction_1.8": "Friction 1.8",
    "combined_0.8": "Pose + μ 0.8",
    "friction_0.8": "Friction 0.8",
    "friction_1.4": "Friction 1.4",
    "translation_0.5mm": "Shift 0.5 mm",
    "tilt_3deg": "Tilt 3°",
    "reserved_combined_0.6": "Pose + μ 0.6",
    "reserved_combined_1.4": "Pose + μ 1.4",
}


def conditions(rows):
    fig = canvas(
        "Held-out successes by condition and policy",
        "Each cell counts successes out of 20 matched starts. Columns identify the training seeds.",
        height=6.95,
    )
    ax = fig.add_axes([0.307, 0.109, 0.656, 0.625])
    ax.set_axis_off()
    batches = grouped(rows, "condition", "method", "learner_seed")
    columns = [("scripted", "")] + [(m, s) for m in METHODS for s in SEEDS]
    ordered = chain.from_iterable(GROUPS.values())
    matrix = [[successes(batches[c, m, s]) for m, s in columns] for c in ordered]
    scale = LinearSegmentedColormap.from_list("success", ["#F3F6FA", "#95D2CC", "#024851"])
    ax.imshow(matrix, cmap=scale, vmin=0, vmax=20, interpolation="nearest", aspect="auto")
    for j, (method, seed) in enumerate(columns):
        ax.text(j, -0.92, seed or "—", color=MUTED, ha="center", va="center", size=11)
        if not seed or seed == SEEDS[1]:
            ax.text(j, -1.66, NAMES[method], color=COLORS[method] if seed else MUTED, ha="center", va="center",
                    weight="bold", size=11)
        if j:
            ax.axvline(j - 0.5, color="white", lw=3 if seed == SEEDS[0] else 0.8)
    offset = 0
    for key, group in GROUPS.items():
        ax.text(-4.57, offset + (len(group) - 1) / 2, GROUP_NAMES[key], ha="left", va="center", size=10.5,
                color=MUTED, weight="bold")
        for i, condition in enumerate(group, start=offset):
            ax.text(-0.72, i, CONDITIONS[condition], color=INK, ha="right", va="center", size=10.5)
            if i:
                ax.axhline(i - 0.5, color="white", lw=3 if i == offset else 0.8)
            for j, count in enumerate(matrix[i]):
                ax.text(j, i, str(count), ha="center", va="center", size=11.5,
                        color="white" if count >= 16 else "#001520")
        offset += len(group)
    fig.text(0.04, 0.045, "Pose + μ combines a 0.5 mm shift bound and a 1° tilt bound with the indicated friction.",
             color=MUTED, size=10.5)
    save(fig, "conditions")


def main():
    runs = compare.development(compare.load_rows("development"))
    rows = compare.load_rows("heldout")
    policies = compare.heldout(rows, runs)
    OUT.mkdir(parents=True, exist_ok=True)
    development(runs)
    heldout(rows, policies)
    failures(rows)
    generalization(rows)
    conditions(rows)


if __name__ == "__main__":
    main()
