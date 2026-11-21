import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .gsd_analysis import _per_drone_frame

VARIANTS = {
    "control": ("Selected values", ""),
    "w_axis=0": (r"$w_{\mathrm{axis}}$", "0"),
    "w_axis=1.0": (r"$w_{\mathrm{axis}}$", "1.0"),
    "w_heading=0": (r"$w_{\mathrm{head}}$", "0"),
    "w_heading=2.0": (r"$w_{\mathrm{head}}$", "2.0"),
    "w_angle=0": (r"$w_{\angle}$", "0"),
    "w_angle=2.0": (r"$w_{\angle}$", "2.0"),
}
PLAIN = {r"$w_{\mathrm{axis}}$": "w_axis", r"$w_{\mathrm{head}}$": "w_head", r"$w_{\angle}$": "w_angle"}
PAPER_VALUES = {"w_axis": 0.2, "w_heading": 1.0, "w_angle": 1.0}
SEED_EVALS = [
    "CRW_sac_seed42_2026-04-10_18-19-32",
    "CRW_sac_seed126_2026-05-07_21-35-11",
    "CRW_sac_seed168_2026-05-08_15-20-44",
    "CRW_sac_seed210_2026-05-09_01-47-33",
]
TOWARDS_COS = 0.5


def positioning(step_csv):
    steps = pd.read_csv(step_csv, usecols=["episode", "step", "entity_type", "x", "y", "z", "vx", "vy", "vz"])
    animals = steps[steps["entity_type"] == "animal"].set_index(["episode", "step"])
    drones = steps[steps["entity_type"] != "animal"].set_index(["episode", "step"])
    pairs = drones.join(animals, rsuffix="_animal", how="inner")
    rel = pairs[["x", "y", "z"]].to_numpy() - pairs[["x_animal", "y_animal", "z_animal"]].to_numpy()
    drone_vel = pairs[["vx", "vy", "vz"]].to_numpy()
    animal_vel = pairs[["vx_animal", "vy_animal"]].to_numpy()
    dist = np.linalg.norm(rel, axis=1)
    horizontal = np.linalg.norm(rel[:, :2], axis=1)
    drone_speed = np.linalg.norm(drone_vel, axis=1)
    animal_speed = np.linalg.norm(animal_vel, axis=1)
    towards_cos = -(drone_vel * rel).sum(1) / np.maximum(drone_speed * dist, 1e-8)
    axis_cos = np.abs((rel[:, :2] * animal_vel).sum(1)) / np.maximum(horizontal * animal_speed, 1e-8)
    episode = pairs.index.get_level_values("episode")
    towards = pd.Series((drone_speed > 1e-8) & (towards_cos > TOWARDS_COS), index=episode).groupby(level=0).mean()
    alignment = pd.Series(np.where(animal_speed > 1e-8, axis_cos, np.nan), index=episode).groupby(level=0).mean()
    elevation = pd.Series(np.degrees(np.arctan2(rel[:, 2], horizontal)), index=episode).groupby(level=0).mean()
    return {
        "elevation_deg": elevation.mean(),
        "towards_frac": towards.mean(),
        "towards_frac_std": towards.std(ddof=1),
        "axis_alignment": alignment.mean(),
        "axis_alignment_std": alignment.std(ddof=1),
    }


def seed_spread(repo_dir):
    slants = []
    for name in SEED_EVALS:
        eval_dir = repo_dir / "evals" / name
        config = yaml.safe_load(open(eval_dir / "config.yaml"))
        frame = _per_drone_frame(eval_dir / f"{config['agent_type']}.csv", config)
        slants.append(frame.loc[frame["visible"], "dist"].mean())
    return min(slants), max(slants), len(slants)


def summarize(eval_dir):
    config = yaml.safe_load(open(eval_dir / "config.yaml"))
    agent = config["agent_type"]
    episodes = pd.read_csv(eval_dir / f"{agent}_ep.csv")
    frame = _per_drone_frame(eval_dir / f"{agent}.csv", config)
    visible = frame[frame["visible"]]
    return {
        "reward": episodes["reward"].mean(),
        "reward_std": episodes["reward"].std(ddof=1),
        "r_dist": (episodes["r_dist"] + 1.0).mean(),
        "p_disturbance": episodes["p_disturbance"].mean(),
        "p_disturbance_std": episodes["p_disturbance"].std(ddof=1),
        "calm_frac": episodes["calm_frac"].mean(),
        "avoid_frac": episodes["avoid_frac"].mean(),
        "flee_frac": episodes["flee_frac"].mean(),
        "slant_m": visible["dist"].mean(),
        "slant_m_std": visible.groupby("episode")["dist"].mean().std(ddof=1),
        "gsd_cm": visible.groupby("episode")["gsd"].mean().mean() * 100,
        "gsd_cm_std": visible.groupby("episode")["gsd"].mean().std(ddof=1) * 100,
        "visible_frac": frame["visible"].mean(),
        **positioning(eval_dir / f"{agent}.csv"),
        "episodes": len(episodes),
    }


def collect(summary_dir, repo_dir):
    rows = []
    for _, row in pd.read_csv(summary_dir / "runs_manifest.csv").iterrows():
        rows.append({"variant": row["variant"], **summarize(repo_dir / "evals" / Path(row["eval_dir"]).name)})
    own = pd.DataFrame(rows).set_index("variant")
    scored_manifest = summary_dir / "scored_manifest.csv"
    if not scored_manifest.exists():
        return own, None
    rows = []
    for _, row in pd.read_csv(scored_manifest).iterrows():
        rows.append({"variant": row["variant"], **summarize(repo_dir / "evals" / Path(row["eval_dir"]).name)})
    return own, pd.DataFrame(rows).set_index("variant")


def mean_std(mean, std, decimals, latex):
    return f"${mean:.{decimals}f} \\pm {std:.{decimals}f}$" if latex else f"{mean:.{decimals}f} ± {std:.{decimals}f}"


def table_rows(own, scored, latex):
    rows = []
    for variant, (parameter, value) in VARIANTS.items():
        if variant not in own.index:
            continue
        o, s = own.loc[variant], scored.loc[variant]
        name = parameter if latex else PLAIN.get(parameter, parameter)
        rows.append([
            name,
            value,
            f"{100 * o['calm_frac']:.1f}",
            mean_std(o["slant_m"], o["slant_m_std"], 1, latex),
            mean_std(o["gsd_cm"], o["gsd_cm_std"], 2, latex),
            mean_std(100 * o["towards_frac"], 100 * o["towards_frac_std"], 1, latex),
            mean_std(o["axis_alignment"], o["axis_alignment_std"], 2, latex),
            mean_std(s["reward"], s["reward_std"], 3, latex),
            mean_std(s["p_disturbance"], s["p_disturbance_std"], 3, latex),
        ])
    return rows


HEADERS = ["Weight", "Value", "Calm (%)", "Slant range (m)", "GSD (cm/px)", "Towards (%)", "Axis alignment", "Total reward", "Disturbance penalty"]
LATEX_HEADERS = ["Weight", "Value", r"Calm\\(\%)", r"Slant\\range (m)", r"GSD\\(cm/px)", r"Towards\\(\%)", r"Axis\\alignment", r"Total\\reward", r"Disturbance\\penalty"]


def caption(n):
    return rf"Learned behaviour and score under the selected weights of SAC agents retrained with one geometry weight of the disturbance model changed, mean $\pm$ standard deviation over \(N={n}\) episodes."


def setup(spread, elevations):
    low, high, seeds = spread
    return (
        rf"SAC agents were retrained on the CRW prior (seed 42) with one weight removed or increased ($w_{{\angle}}={PAPER_VALUES['w_angle']:g}$, $w_{{\mathrm{{head}}}}={PAPER_VALUES['w_heading']:g}$ and $w_{{\mathrm{{axis}}}}={PAPER_VALUES['w_axis']:g}$ selected) and evaluated with the same protocol as the other experiments. "
        r"Calm, slant range (distance to the target while it is in view), GSD and positioning describe the learned behaviour. "
        rf"Towards is the share of steps in which the drone flies within 60$^\circ$ of the direction to the animal. "
        r"Axis alignment is the mean absolute cosine between the horizontal bearing from the animal to the drone and the animal's direction of travel: 0 beside the animal, 1 directly ahead or behind, and $2/\pi \approx 0.64$ for positions independent of the direction of travel. "
        rf"All agents flew at mean elevation angles of {elevations.min():.0f}--{elevations.max():.0f}$^\circ$, within the 20--60$^\circ$ band where the vertical-angle term is zero, so $w_{{\angle}}$ does not change the disturbance at the learned positions. "
        r"Total reward and disturbance penalty are scored under the selected weights for all agents, so that the policies are compared on the same objective. "
        rf"Each variant is a single training run; with the selected values, the slant range varied between {low:.0f} and {high:.0f}~m across {seeds} training seeds, so slant range and GSD differences within this range are not attributable to the weights."
    )


def latex_table(own, scored, spread):
    lines = [
        setup(spread, own["elevation_deg"]),
        "",
        r"\begin{table*}[!ht]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        rf"\caption{{{caption(int(own['episodes'].min()))}}}",
        r"\label{tab:weight_sensitivity}",
        r"\begin{tabular}{llccccccc}",
        r"\hline \hline",
        r" & & \multicolumn{5}{c}{\textbf{Learned behaviour}} & \multicolumn{2}{c}{\textbf{Selected weights}} \\",
        r"\cmidrule(lr){3-7} \cmidrule(lr){8-9}",
        " & ".join(rf"\textbf{{\shortstack{{{h}}}}}" for h in LATEX_HEADERS) + r" \\",
        r"\hline \hline",
    ]
    rows = table_rows(own, scored, True)
    for i, row in enumerate(rows):
        lines.append(" & ".join(row) + r" \\")
        if i == 0 or (i < len(rows) - 1 and i % 2 == 0):
            lines.append(r"\midrule")
    lines += [r"\hline \hline", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines)


def markdown_table(own, scored):
    lines = ["| " + " | ".join(HEADERS) + " |", "|" + "---|" * len(HEADERS)]
    lines += ["| " + " | ".join(row) + " |" for row in table_rows(own, scored, False)]
    return "\n".join(lines)


def main(args):
    summary_dir, repo_dir = Path(args.summary_dir), Path(args.repo_dir)
    own, scored = collect(summary_dir, repo_dir)
    own.reset_index().to_csv(summary_dir / "summary.csv", index=False)
    print(own.round(3).to_string())
    if scored is None:
        return
    scored.reset_index().to_csv(summary_dir / "summary_scored.csv", index=False)
    print(scored.round(3).to_string())
    (summary_dir / "weight_sensitivity_table.tex").write_text(latex_table(own, scored, seed_spread(repo_dir)) + "\n")
    (summary_dir / "weight_sensitivity_table.md").write_text(markdown_table(own, scored) + "\n")
    print(f"Wrote weight_sensitivity_table.{{tex,md}} to {summary_dir}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--summary-dir", default="table/weight_sensitivity")
    parser.add_argument("--repo-dir", default=".")
    args = parser.parse_args()

    main(args)
