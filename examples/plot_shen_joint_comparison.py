#!/Users/yusong/miniforge3/bin/python
"""Plot the two WRMS-ranked full models and the published Shen reference."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

from rayleigh_pso.models import physical_parameters, shen


METHODS = ("nn", "disba")
COLORS = dict(nn="#007A89", disba="#B6501F", shen="#4C5460")
STYLES = dict(nn="-", disba="--", shen="-.")


def exact_curve(parameters):
    sed, crust = parameters[1], parameters[3]
    interfaces = np.array([sed, sed + crust])
    edges = interfaces[(interfaces > 0.) & (interfaces < shen.MAX_DEPTH)]
    depths = np.unique(np.r_[np.linspace(0., shen.MAX_DEPTH, 1601), np.nextafter(edges, 0.), edges])
    return shen.profile(parameters[None], depths)[0], depths


def main(run_dir, selection):
    inputs = run_dir / "inputs"
    result = run_dir / "result"
    output = run_dir / "figures"
    if selection == "best":
        output /= "best-fit"
    output.mkdir(parents=True, exist_ok=True)
    summary = json.loads((result / "comparison.json").read_text())
    obs = np.load(inputs / "observation.npz", allow_pickle=False)
    shen_prediction = np.load(inputs / "shen-prediction.npz", allow_pickle=False)
    scores = np.load(result / "winners.npz", allow_pickle=False)
    truth_depth, truth_vs, truth_sd = obs["depth"], obs["vs"], obs["vs_sigma"]
    depth = np.arange(0., shen.MAX_DEPTH + .5, .5)

    fig = plt.figure(figsize=(12.5, 6.35), layout="constrained")
    grid = fig.add_gridspec(2, 3, width_ratios=(1.20, .90, 1.62))
    ax_vs = fig.add_subplot(grid[:, 0])
    ax_sd = fig.add_subplot(grid[:, 1], sharey=ax_vs)
    ax_phase = fig.add_subplot(grid[0, 2])
    ax_group = fig.add_subplot(grid[1, 2], sharex=ax_phase)
    title = ("Best-fitting models · Rayleigh joint inversion at 112°E, 29°N" if selection == "best"
             else "Rayleigh wave joint inversion at 112°E, 29°N")
    fig.suptitle(title, fontsize=15, weight="semibold")

    ax_vs.fill_betweenx(truth_depth, truth_vs-truth_sd, truth_vs+truth_sd, color=COLORS["shen"], alpha=.12)
    ax_vs.plot(truth_vs, truth_depth, STYLES["shen"], color=COLORS["shen"], lw=1.65, zorder=3)
    ax_sd.plot(truth_sd, truth_depth, STYLES["shen"], color=COLORS["shen"], lw=1.65)
    table = {"depth_km": depth,
             "shen_vs_km_s": np.interp(depth, truth_depth, truth_vs, right=np.nan),
             "shen_sd_km_s": np.interp(depth, truth_depth, truth_sd, right=np.nan)}
    metadata = {}
    selected_rows = {}
    for kind in METHODS:
        group = summary["cohorts"][kind]
        p = physical_parameters(scores[f"{kind}_theta"], shen.PRIOR)
        order = np.argsort(scores[f"{kind}_joint"], kind="stable")
        if selection == "best":
            rank, seed = 1, group["best_seed"]
            expected_wrms = group["best_wrms"]
        else:
            rank, seed = group["selected_rank"], group["selected_seed"]
            expected_wrms = group["selected_wrms"]["joint"]
        selected = int(order[rank - 1])
        selected_rows[kind] = selected
        selected_wrms = {component: float(scores[f"{kind}_{component}"][selected])
                         for component in ("joint", "phase", "group")}
        if selected_wrms["joint"] != expected_wrms:
            raise ValueError(f"{kind} WRMS ranking and comparison summary disagree")
        profiles = shen.profile(p, depth)
        spread = profiles.std(axis=0, ddof=1)
        selected_vs = profiles[selected]
        x, z = exact_curve(p[selected])
        color, style = COLORS[kind], STYLES[kind]
        ax_vs.fill_betweenx(depth, selected_vs-spread, selected_vs+spread, color=color, alpha=.13)
        ax_vs.plot(x, z, style, color=color, lw=2.05, zorder=4)
        ax_sd.plot(spread, depth, style, color=color, lw=2.05)
        table[f"{kind}_vs_km_s"] = selected_vs
        table[f"{kind}_sd_km_s"] = spread
        metadata[kind] = dict(
            rank=rank, count=len(p), seed=seed,
            selected_parameters=dict(zip(shen.PARAMETERS, p[selected].tolist())),
            selected_wrms=selected_wrms, selected_sediment_km=float(p[selected, 1]),
            selected_moho_km=float(p[selected, 1]+p[selected, 3]),
            mean_std_to_199_km=float(spread[depth <= truth_depth[-1]].mean()),
            selected_profile_rmse_to_shen_km_s=float(
                np.sqrt(np.mean((shen.profile(p[selected:selected+1], truth_depth)[0] - truth_vs)**2))),
            wrms_range=np.asarray([scores[f"{kind}_joint"].min(), scores[f"{kind}_joint"].max()]).tolist(),
            moho_mean_km=float((p[:, 1]+p[:, 3]).mean()),
            moho_sd_km=float((p[:, 1]+p[:, 3]).std(ddof=1)),
            vs_and_sd_at_depths_km={str(d): [float(selected_vs[int(2*d)]), float(spread[int(2*d)])]
                                    for d in (0, 5, 10, 20, 30, 40, 60, 100, 150, 199)})

    ax_vs.set(ylabel="Depth (km)", xlabel=r"$V_S$ (km/s)", title=r"$V_S$ and ±1 SD", ylim=(200, 0))
    ax_sd.set(xlabel="SD (km/s)", title=r"$V_S$ standard deviation", xlim=(0., None))
    ax_vs.yaxis.set_major_locator(MultipleLocator(25))
    ax_vs.xaxis.set_major_locator(MultipleLocator(1))
    ax_sd.xaxis.set_major_locator(MultipleLocator(.1))
    ax_sd.tick_params(labelleft=False)
    labels = dict(nn=f"NN guide · {metadata['nn']['count']} runs", disba=f"disba · {metadata['disba']['count']} runs",
                  shen="Shen et al. (2016)")
    handles = [Line2D([0], [0], ls=STYLES[name], color=COLORS[name], lw=2, label=labels[name])
               for name in ("nn", "disba", "shen")]
    ax_vs.legend(handles=handles, loc="lower left", frameon=False, fontsize=8.6, handlelength=2.4)

    dispersion = []
    for ax, name, key in ((ax_phase, "phase", "c"), (ax_group, "group", "u")):
        periods, data, sigma = (obs[f"{name}_{field}"] for field in ("periods", "observed", "sigma"))
        curves = {}
        for kind in METHODS:
            chosen = selected_rows[kind]
            curves[kind] = scores[f"{kind}_{key}"][chosen]
            ax.plot(periods, curves[kind], STYLES[kind], color=COLORS[kind], lw=2.)
        np.testing.assert_array_equal(periods, shen_prediction[f"{name}_periods"])
        curves["shen"] = shen_prediction[f"{name}_km_s"]
        ax.plot(periods, curves["shen"], STYLES["shen"], color=COLORS["shen"],
                lw=1.65, zorder=3, label="Shen et al. (2016) · elastic prediction")
        ax.errorbar(periods, data, yerr=sigma, fmt="o", ms=3.1, capsize=1.5, lw=.7,
                    mfc="white", mec="#25303A", mew=.8, ecolor="#787E85", zorder=4)
        ax.set(title=f"Rayleigh {name} velocity", ylabel="Velocity (km/s)")
        ax.set_xlim(5., 73.)
        ax.xaxis.set_major_locator(MultipleLocator(10.))
        dispersion.extend((name, *row) for row in zip(periods, data, sigma, curves["nn"], curves["disba"], curves["shen"]))
    ax_phase.tick_params(labelbottom=False)
    ax_group.set_xlabel("Period (s)")
    obs_symbol = Line2D([0], [0], linestyle="none", marker="o", markersize=4,
                       markeredgecolor="#25303A", markerfacecolor="white", label="Published observations ± 1 SD")
    predictions, _ = ax_phase.get_legend_handles_labels()
    ax_phase.legend(handles=[obs_symbol, *predictions],
                    loc="lower right", frameon=False, fontsize=8.8)
    for ax in fig.axes:
        ax.grid(alpha=.24, color="#A5ACB4", linewidth=.5)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.title.set_weight("medium")
    fig.savefig(output / "shen-joint-comparison.png", dpi=260)
    fig.savefig(output / "shen-joint-comparison.pdf")
    plt.close(fig)

    np.savetxt(output / "vs-profiles.csv", np.column_stack(list(table.values())), delimiter=",",
               header=",".join(table), comments="", fmt="%.9g")
    with (output / "dispersion-fit.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["kind", "period_s", "observed_km_s", "sigma_km_s", "nn_km_s", "disba_km_s", "shen_km_s"])
        writer.writerows(dispersion)
    (output / "model-comparison.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--selection", choices=("best", "median"), default="best")
    args = parser.parse_args()
    main(args.run_dir, args.selection)
