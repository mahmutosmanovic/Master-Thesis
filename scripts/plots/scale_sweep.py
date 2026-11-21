import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from scipy.interpolate import RBFInterpolator
from box import Box

from config import load_config
from environment.disturbance import disturbance_gain

BASE_CONFIG = "CRW_sac__GSD"
BASE_XY = 80.0
BASE_Z = 60.0
BLACK = "#000000"
GOOGLE_BLUE = "#4285F4"
WHITE_TO_BLUE = LinearSegmentedColormap.from_list("white_to_blue", ["#FFFFFF", GOOGLE_BLUE])
AVOID_THRESHOLD = 0.40
FLEE_THRESHOLD = 0.70
APPROACH_ALTITUDE = 10.0
SMOOTHING = 1.0
K_VALUES = np.round(np.arange(0.2, 1.61, 0.2), 1)

SWEEP_X = {"joint": "XY_scale", "xy": "XY_scale", "z": "Z_scale"}

SWEEPS = {
    "joint": dict(label=r"$S_{xy}$ and $S_z$ ($S_z = 0.75\,S_{xy}$)", color=BLACK, linestyle="-", marker="o", markersize=4),
    "xy": dict(label=r"$S_{xy}$ ($S_z = 60$ m)", color=GOOGLE_BLUE, linestyle="-", marker="o", markersize=4),
    "z": dict(label=r"$S_z$ ($S_{xy} = 80$ m)", color=BLACK, linestyle="--", marker="o", markersize=7, markerfacecolor="none"),
}

METRICS = {
    "ep_p_disturbance": "Mean disturbance",
    "dist_mean_m": "Mean slant distance (m)",
    "gsd_mean_cm": "Mean GSD (cm/px)",
}


def eleven_ticks(vmax):
    raw_step = max(vmax, 1e-9) / 10.0
    magnitude = 10.0 ** np.floor(np.log10(raw_step))
    for factor in (1.0, 1.5, 2.0, 2.5, 5.0, 10.0):
        step = factor * magnitude
        if step >= raw_step - 1e-12:
            return np.round(np.arange(11) * step, 10)


def style_axes(ax, x_ticks, y_ticks):
    ax.set_xticks(x_ticks)
    ax.set_yticks(y_ticks)
    ax.set_xlim(x_ticks[0], x_ticks[-1])
    ax.set_ylim(y_ticks[0], y_ticks[-1])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def save(fig, out_dir, name):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_dir / f"{name}.png", dpi=300, transparent=True, bbox_inches="tight")
    plt.close(fig)


def sweep_memberships(k_xy, k_z):
    memberships = []
    if np.isclose(k_xy, k_z):
        memberships.append(("joint", k_xy))
    if np.isclose(k_z, 1.0):
        memberships.append(("xy", k_xy))
    if np.isclose(k_xy, 1.0):
        memberships.append(("z", k_z))
    return memberships


def load_runs(summary_csvs, policy):
    summary = pd.concat([pd.read_csv(path) for path in summary_csvs])
    team = summary[(summary["level"] == "team") & (summary["policy"] == policy)]

    rows = []
    for _, row in team.iterrows():
        with open(Path("evals") / row["eval_dir"] / "config.yaml") as f:
            run_config = yaml.safe_load(f)
        rows.append({**row.to_dict(), "XY_scale": round(float(run_config["XY_scale"])), "Z_scale": round(float(run_config["Z_scale"]))})

    return pd.DataFrame(rows).groupby(["XY_scale", "Z_scale"], as_index=False).mean(numeric_only=True)


def sweep_lines(runs_df):
    rows = []
    for _, row in runs_df.iterrows():
        for sweep, k in sweep_memberships(row["XY_scale"] / BASE_XY, row["Z_scale"] / BASE_Z):
            rows.append({**row.to_dict(), "sweep": sweep, "k": round(k, 2)})
    return pd.DataFrame(rows)


def plot_lines(series_by_sweep, y_label, out_dir, name, y_max=None):
    fig, ax = plt.subplots(figsize=(5, 4))
    for sweep, (x, values) in series_by_sweep.items():
        ax.plot(x, values, **SWEEPS[sweep])
    if y_max is None:
        y_max = max(np.nanmax(values) for _, values in series_by_sweep.values())

    x_max = max(np.nanmax(x) for x, _ in series_by_sweep.values())
    style_axes(ax, eleven_ticks(x_max), eleven_ticks(y_max))
    ax.set_xlabel("Disturbance scale (m)")
    ax.set_ylabel(y_label)
    ax.legend(frameon=False)
    save(fig, out_dir, name)


def plot_metrics(sweep_df, out_dir):
    for metric, y_label in METRICS.items():
        series_by_sweep = {}
        for sweep in SWEEPS:
            points = sweep_df[sweep_df["sweep"] == sweep].sort_values("k")
            if len(points):
                series_by_sweep[sweep] = (points[SWEEP_X[sweep]].to_numpy(), points[metric].to_numpy())
        y_max = 1.0 if metric == "ep_p_disturbance" else None
        plot_lines(series_by_sweep, y_label, out_dir, metric, y_max)


HEATMAP_METRICS = {
    "gsd_mean_cm": "Mean GSD (cm/px)",
}


def smoothed_field(xy_values, z_values, values):
    points = np.column_stack([xy_values / BASE_XY, z_values / BASE_Z])
    on_axis = (xy_values == 0) | (z_values == 0)
    fit = RBFInterpolator(points, values, kernel="thin_plate_spline", smoothing=np.where(on_axis, 0.0, SMOOTHING))
    xy_fine, z_fine = np.meshgrid(np.linspace(xy_values.min(), xy_values.max(), 200),
                                  np.linspace(z_values.min(), z_values.max(), 200))
    fine_points = np.column_stack([xy_fine.ravel() / BASE_XY, z_fine.ravel() / BASE_Z])
    return xy_fine, z_fine, fit(fine_points).reshape(xy_fine.shape)


def zero_edge_points(runs_df, metric):
    columns = ["XY_scale", "Z_scale", metric]
    corner = runs_df[(runs_df["XY_scale"] == 0) & (runs_df["Z_scale"] == 0)]
    if corner.empty:
        return pd.DataFrame(columns=columns)
    trained = set(zip(runs_df["XY_scale"], runs_df["Z_scale"]))
    edge = [(xy, 0) for xy in np.unique(runs_df["XY_scale"])] + [(0, z) for z in np.unique(runs_df["Z_scale"])]
    value = corner[metric].iloc[0]
    return pd.DataFrame([(xy, z, value) for xy, z in edge if (xy, z) not in trained], columns=columns)


def plot_heatmap(runs_df, metric, label, out_dir):
    edges = zero_edge_points(runs_df, metric)
    field = pd.concat([runs_df[["XY_scale", "Z_scale", metric]], edges]).astype(float)
    xy_values = field["XY_scale"].to_numpy()
    z_values = field["Z_scale"].to_numpy()
    values = field[metric].to_numpy()
    x_ticks = np.unique(xy_values)
    y_ticks = np.unique(z_values)

    v_max = 1.0 if metric == "ep_p_disturbance" else np.ceil(np.nanmax(values))
    levels = eleven_ticks(v_max) if metric == "ep_p_disturbance" else np.arange(v_max + 1)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    mesh = ax.tricontourf(xy_values, z_values, values, levels=levels, cmap=WHITE_TO_BLUE, vmin=0.0, vmax=v_max)
    contours = ax.tricontour(xy_values, z_values, values, levels=levels[1:], colors=BLACK, linewidths=0.8)
    for text in ax.clabel(contours, fmt=lambda value: f"{value:g}", fontsize=7):
        text.set_clip_on(False)
    smooth_contours = ax.contour(*smoothed_field(xy_values, z_values, values), levels=levels[1:],
                                 colors=BLACK, linewidths=0.8, linestyles="--", alpha=0.5)
    ax.clabel(smooth_contours, fmt=lambda value: f"{value:g}", fontsize=7)

    style_axes(ax, x_ticks, y_ticks)
    ax.set_aspect("equal")
    handles = [Line2D([], [], color=BLACK, linewidth=0.8, label="Linear interpolation"),
               Line2D([], [], color=BLACK, linewidth=0.8, linestyle="--", alpha=0.5, label="Smoothed fit")]
    ax.legend(handles=handles, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=8)
    ax.set_xlabel(r"Horizontal scale $S_{xy}$ (m)")
    ax.set_ylabel(r"Vertical scale $S_z$ (m)")
    colorbar = fig.colorbar(mesh, ax=ax, ticks=levels, shrink=0.75)
    colorbar.outline.set_visible(False)
    colorbar.set_label(label)
    save(fig, out_dir, f"heatmap_{metric}")


def plot_heatmaps(runs_df, out_dir):
    for metric, label in HEATMAP_METRICS.items():
        plot_heatmap(runs_df, metric, label, out_dir)


def onset_distance(config, threshold, overhead):
    animal_dir = np.array([1.0, 0.0, 0.0])
    for distance in np.arange(400.0, 0.0, -0.5):
        if overhead:
            gain = disturbance_gain(np.array([0.0, 0.0, distance]), np.array([0.0, 0.0, -1.0]), animal_dir, config)
        else:
            gain = disturbance_gain(np.array([distance, 0.0, APPROACH_ALTITUDE]), np.array([-1.0, 0.0, 0.0]), animal_dir, config)
        if gain > threshold:
            return distance
    return np.nan


def scaled_config(base_config, k_xy, k_z):
    config = Box(base_config.to_dict())
    config.XY_scale = BASE_XY * k_xy
    config.Z_scale = BASE_Z * k_z
    return config


def plot_onsets(out_dir):
    base_config = Box(load_config(BASE_CONFIG))
    scale_pairs = {"joint": lambda k: (k, k), "xy": lambda k: (k, 1.0), "z": lambda k: (1.0, k)}

    for approach, overhead in (("horizontal", False), ("overhead", True)):
        for state, threshold in (("avoid", AVOID_THRESHOLD), ("flee", FLEE_THRESHOLD)):
            series_by_sweep = {}
            for sweep, pair in scale_pairs.items():
                configs = [scaled_config(base_config, *pair(k)) for k in K_VALUES]
                x = np.array([config[SWEEP_X[sweep]] for config in configs])
                distances = np.array([onset_distance(config, threshold, overhead) for config in configs])
                series_by_sweep[sweep] = (x, distances)
            y_label = f"{state.capitalize()} onset, {approach} approach (m)"
            plot_lines(series_by_sweep, y_label, out_dir, f"onset_{state}_{approach}")


def main(summary_csvs, policy, out_dir):
    out_dir = Path(out_dir)
    plot_onsets(out_dir)
    if summary_csvs:
        runs_df = load_runs(summary_csvs, policy)
        runs_df.to_csv(out_dir / "scale_sweep.csv", index=False)
        plot_metrics(sweep_lines(runs_df), out_dir)
        plot_heatmaps(runs_df, out_dir)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("summary_csvs", nargs="*", help="table/scale_sweep_<timestamp>/all.csv, one or more")
    parser.add_argument("--policy", default="sac")
    parser.add_argument("--out-dir", default="figures/scale_sweep")
    args = parser.parse_args()

    main(args.summary_csvs, args.policy, args.out_dir)
