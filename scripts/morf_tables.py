import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .gsd_analysis import _per_drone_frame

SUMMARIES = ["table/morf_gsd_20261117_150421/all.csv"]
JOINT_SUMMARIES = ["table/morf_gsd_20261119_162655/all.csv", "table/morf_gsd_20261119_211028/all.csv"]
INDEPENDENT_SUMMARIES = ["table/independent/CRW_MAPPO__2A_2D_M2x2__GSD_seed42_2026-11-19_21-10-31.csv", "table/independent/CRW_MAPPO__3A_3D_M2x3__GSD_seed42_2026-11-19_21-10-31.csv"]
SINGLE_INIT_SUMMARIES = ["table/frozen_init_20261121_032344/all.csv"]
BUDGET_SUMMARIES = ["table/morf_gsd_20261119_235058/all.csv", "table/morf_gsd_20261120_071139/all.csv"]
NUMBERS = {2: "two", 3: "three", 4: "four", 5: "five"}
JOINT_CONFIGS = ["CRW_MAPPO__2A_2D_M2x2__GSD", "CRW_MAPPO__3A_3D_M2x3__GSD"]
INDEPENDENT_CONFIGS = [f"{name}__independent" for name in JOINT_CONFIGS]
SINGLE_INIT_CONFIGS = [f"{name}__frozen" for name in JOINT_CONFIGS]
POLICY_LABELS = {"": "MAPPO", "frozen": "Single-target init", "independent": "Independent"}
BUDGET_CONFIGS = ["CRW_MAPPO__2A_2D_M2x2__GSD__10M", "CRW_MAPPO__3A_3D_M2x3__GSD__10M", "CRW_MAPPO__3A_3D_M2x3__GSD__30M"]
DRONE_LABELS = {"M1": "D1", "M2": "D2", "M3": "D3"}
TEAM_TYPES = ["Single drone", "Fully homogeneous", "Partially heterogeneous", "Fully heterogeneous"]


def mean_std(series):
    return series.mean(), series.std(ddof=1)


def team_type(counts):
    if sum(counts.values()) == 1:
        return "Single drone"
    if len(counts) == 1:
        return "Fully homogeneous"
    return "Fully heterogeneous" if all(count == 1 for count in counts.values()) else "Partially heterogeneous"


def config_name(eval_name):
    return eval_name.rsplit("_seed", 1)[0]


def policy_variant(eval_name):
    suffix = config_name(eval_name).rsplit("__", 1)[-1]
    return suffix if suffix in POLICY_LABELS else ""


def pooled(eval_dirs, read):
    return pd.concat([read(eval_dir).assign(run=run) for run, eval_dir in enumerate(eval_dirs)], ignore_index=True)


def summarize(eval_dirs, policy):
    with open(eval_dirs[0] / "config.yaml") as f:
        config = yaml.safe_load(f)
    counts = {name: int(drone["count"]) for name, drone in config["drone"].items()}
    frame = pooled(eval_dirs, lambda d: _per_drone_frame(d / f"{policy}.csv", config))
    frame["gsd_cm"] = frame["gsd"] * 100
    visible = frame[frame["visible"]]
    episode = ["run", "episode"]

    steps = pooled(eval_dirs, lambda d: pd.read_csv(d / f"{policy}.csv", usecols=["episode", "step", "entity_type", "angular_separation_score"]))
    separation = steps[steps["entity_type"] != "animal"].groupby([*episode, "step"])["angular_separation_score"].first()
    best_gsd = visible.groupby([*episode, "step"])["gsd_cm"].min()

    team = {
        "team": ", ".join(DRONE_LABELS[name] for name, count in counts.items() for _ in range(count)),
        "drones": sum(counts.values()),
        "animals": int(config["animal"]["env"]["count"]),
        "runs": len(eval_dirs),
        "steps": int(config["model"]["sampling"]["total_timesteps"]),
        "resumed": "resumed_from" in config,
        "variant": policy_variant(eval_dirs[0].name),
        "team_type": team_type(counts),
        "reward": mean_std(pooled(eval_dirs, lambda d: pd.read_csv(d / f"{policy}_ep.csv"))["reward"]),
        "angular_separation": mean_std(separation.groupby(episode).mean()) if sum(counts.values()) > 1 else None,
        "best_gsd": mean_std(best_gsd.groupby(episode).mean()),
        "completed": 100 * (steps.groupby(episode)["step"].max() >= config["max_episode_steps"]).mean(),
    }
    types = []
    for name in counts:
        drone_steps = frame[frame["entity_type"] == name]
        drone_visible = visible[visible["entity_type"] == name]
        types.append({
            "drone": DRONE_LABELS[name],
            "distance": mean_std(drone_steps.groupby(episode)["dist"].mean()),
            "gsd": mean_std(drone_visible.groupby(episode)["gsd_cm"].mean()),
        })
    return team, types


def collect(summary_csvs, evals_root, policy, configs=None):
    runs = {}
    for summary_csv in summary_csvs:
        summary = pd.read_csv(summary_csv)
        for eval_name in summary.loc[(summary["policy"] == policy) & (summary["level"] == "team"), "eval_dir"]:
            if configs is None or config_name(eval_name) in configs:
                runs.setdefault(config_name(eval_name), []).append(Path(evals_root) / eval_name)
    teams = []
    for eval_dirs in runs.values():
        team, types = summarize(eval_dirs, policy)
        teams.append((team, sorted(types, key=lambda t: t["drone"])))
    return sorted(teams, key=lambda t: (t[0]["drones"], TEAM_TYPES.index(t[0]["team_type"]), t[0]["team"]))


def single_animal(teams):
    return [t for t in teams if t[0]["animals"] == 1]


def joint_teams(teams, joint):
    single = [t for t in teams if t[0]["drones"] == 1 and t[0]["team"] == "D2"]
    return sorted(single + joint, key=lambda t: (t[0]["drones"], list(POLICY_LABELS).index(t[0]["variant"]), t[0]["steps"]))


def format_value(value, decimals, latex):
    if value is None:
        return "--"
    text = f"{value[0]:.{decimals}f} \\pm {value[1]:.{decimals}f}" if latex else f"{value[0]:.{decimals}f} ± {value[1]:.{decimals}f}"
    return f"${text}$" if latex else text


def inline_value(value, decimals):
    if value is None:
        return "Undefined"
    return f"{value[0]:.{decimals}f} $\\pm$ {value[1]:.{decimals}f}"


def table_rows(teams, latex):
    rows = []
    for team, types in teams:
        for i, drone in enumerate(types):
            rows.append({
                "drones": team["drones"],
                "first": i == 0,
                "span": len(types),
                "team_type": team["team_type"],
                "team": team["team"],
                "reward": format_value(team["reward"], 3, latex),
                "angular_separation": format_value(team["angular_separation"], 3, latex),
                "best_gsd": format_value(team["best_gsd"], 2, latex),
                "drone": drone["drone"],
                "distance": format_value(drone["distance"], 1, latex),
                "gsd": format_value(drone["gsd"], 2, latex),
            })
    return rows


def numbers_frame(teams):
    records = []
    for team, types in teams:
        for drone in types:
            record = {"drones": team["drones"], "team_type": team["team_type"], "team": team["team"], "drone": drone["drone"]}
            for key, value in [("reward", team["reward"]), ("angular_separation", team["angular_separation"]), ("best_gsd_cm", team["best_gsd"]), ("slant_range_m", drone["distance"]), ("gsd_cm", drone["gsd"])]:
                record[key], record[f"{key}_std"] = value if value is not None else (None, None)
            records.append(record)
    return pd.DataFrame(records)


HOMOGENEOUS = ["Single drone", "Fully homogeneous"]
TRAINING = r"MAPPO is trained with the GSD-based observation quality and evaluated at the final checkpoint."
DEFINITIONS = r"Slant range is the distance from each drone to the animal, averaged over all steps, and GSD is averaged over the steps in which the drone sees the animal. Best GSD is the finest ground sample distance on the animal among the drones that see it, per step. Angular separation varies between 0 (all drones in the same direction from the animal) and 1 (evenly spread)."


def scaling_teams(teams):
    return sorted([t for t in teams if t[0]["team_type"] in HOMOGENEOUS], key=lambda t: (t[1][0]["drone"], t[0]["drones"]))


def morphology_teams(teams, drones):
    return [t for t in teams if t[0]["drones"] == drones]


def scaling_cells(team, types, latex):
    if latex:
        return [
            inline_value(team["reward"], 3),
            inline_value(types[0]["distance"], 1),
            inline_value(types[0]["gsd"], 2),
            inline_value(team["best_gsd"], 2),
            inline_value(team["angular_separation"], 3),
        ]
    return [
        format_value(team["reward"], 3, latex),
        format_value(types[0]["distance"], 1, latex),
        format_value(types[0]["gsd"], 2, latex),
        format_value(team["best_gsd"], 2, latex),
        format_value(team["angular_separation"], 3, latex),
    ]


def markdown_scaling_table(teams):
    header = ["Drone", "# Drones", "Reward", "Slant range (m)", "GSD (cm/px)", "Best GSD (cm/px)", "Mean angular sep."]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    previous = None
    for team, types in scaling_teams(teams):
        drone = types[0]["drone"]
        lines.append("| " + " | ".join([drone if drone != previous else "", str(team["drones"]), *scaling_cells(team, types, False)]) + " |")
        previous = drone
    return "\n".join(lines)


def resized_tabular(columns, header, rows):
    return [
        "",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{" + "c" * columns + "}",
        r"\toprule",
        r"\toprule",
        " & ".join(header) + r" \\",
        r"\midrule",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\bottomrule",
        r"\end{tabular}%",
        "}",
        "",
    ]


def latex_scaling_table(teams, n):
    header = ["Drone", r"\# Drones", "Reward", "Slant range (m)", "GSD (cm/px)", "Best GSD (cm/px)", "Mean angular sep."]
    rows, previous = [], None
    for team, types in scaling_teams(teams):
        drone = types[0]["drone"]
        if previous is not None and drone != previous:
            rows.append(r"\midrule")
        rows.append(" & ".join([drone, str(team["drones"]), *scaling_cells(team, types, True)]) + r" \\")
        previous = drone
    lines = [
        rf"Homogeneous teams of one to three drones of each type observe a single CRW animal; {TRAINING} Reward varies between $-1$ and 1. {DEFINITIONS} Angular separation is undefined for one drone.",
        "",
        r"\begin{table}[!ht]",
        r"\centering",
        rf"\caption{{Reward, slant range, GSD, best GSD and mean angular separation of homogeneous teams observing a single animal, mean $\pm$ standard deviation over \(N={n}\) episodes.}}",
        r"\label{tab:single_target_coordination}",
        *resized_tabular(len(header), header, rows),
        r"\end{table}",
    ]
    return "\n".join(lines)


def policy_label(team):
    return POLICY_LABELS[team["variant"]]


def steps_label(team, latex):
    label = f"{team['steps'] / 1e6:g}M"
    if team["resumed"]:
        return label + (r"$^\dagger$" if latex else "†")
    return label


def joint_cells(team, types, latex, first_column):
    value = (lambda v, d: inline_value(v, d)) if latex else (lambda v, d: format_value(v, d, False))
    return [
        str(team["drones"]),
        str(team["animals"]),
        first_column(team),
        value(team["reward"], 3),
        value(types[0]["distance"], 1),
        value(types[0]["gsd"], 2),
        f"{team['completed']:.1f}",
    ]


JOINT_HEADER = ["# Drones", "# Animals", "Policy", "Reward", "Slant range (m)", "GSD (cm/px)", "Completed episodes (%)"]
BUDGET_HEADER = ["# Drones", "# Animals", "Training steps", "Reward", "Slant range (m)", "GSD (cm/px)", "Completed episodes (%)"]


def markdown_team_table(teams, header, first_column):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for team, types in teams:
        lines.append("| " + " | ".join(joint_cells(team, types, False, first_column)) + " |")
    return "\n".join(lines)


def latex_team_rows(teams, first_column):
    rows = []
    for i, (team, types) in enumerate(teams):
        if i > 0 and team["drones"] != teams[i - 1][0]["drones"]:
            rows.append(r"\midrule")
        rows.append(" & ".join(joint_cells(team, types, True, first_column)) + r" \\")
    return rows


def latex_header(header):
    return [cell.replace("#", r"\#").replace("%", r"\%") for cell in header]


JOINT_DEFINITIONS = r"Reward varies between $-1$ and 1. Slant range is the distance from each drone to its assigned animal, averaged over all steps, GSD is averaged over the steps in which the drone sees its animal, and completed episodes is the share of episodes that run to the time limit; an episode ends early when any drone loses sight of its assigned animal for 50 consecutive steps."
TEAM_REWARD = r"Rewards are comparable within a team size but not with the single-drone row, as the multi-drone monitoring reward adds the all-visible bonus and weights its terms differently."


def latex_joint_table(teams, n):
    runs = max(team["runs"] for team, _ in teams if team["variant"] == "")
    rows = latex_team_rows(teams, policy_label)
    lines = [
        rf"Each D2 drone is assigned one CRW animal. MAPPO rows are trained on the full team with the GSD-based observation quality for 3M steps and evaluated at the final checkpoint; teams with several animals pool {NUMBERS.get(runs, runs)} training runs of the same configuration, because multi-drone training varies between runs. Single-target init rows are single runs with the same budget, a lower actor learning rate and a fixed entropy coefficient; each drone's policy starts from the single-drone policy of the first row, which observes that drone and its assigned animal, plus a cooperation network on the full local observation whose output starts at zero. The single-drone weights are frozen for the first 1M steps and then trained at a reduced learning rate. Independent rows run a copy of the single-drone policy of the first row on each drone, observing only that drone and its assigned animal, and are scored with the same team reward and termination rule. {JOINT_DEFINITIONS} {TEAM_REWARD}",
        "",
        r"\begin{table}[ht!]",
        r"\centering",
        rf"\caption{{Reward, slant range, GSD and completed episodes with one D2 drone per animal, for jointly trained teams, teams initialised from the single-drone policy and independent single-drone policies, mean $\pm$ standard deviation over \(N={n}\) episodes per training run.}}",
        r"\label{tab:scaling}",
        *resized_tabular(len(JOINT_HEADER), latex_header(JOINT_HEADER), rows),
        r"\end{table}",
    ]
    return "\n".join(lines)


def latex_budget_table(teams, n):
    rows = latex_team_rows(teams, lambda team: steps_label(team, True))
    lines = [
        rf"Jointly trained MAPPO teams with one D2 drone per CRW animal, as in Table~\ref{{tab:scaling}}, trained for different numbers of steps; the learning-rate and entropy schedules scale with the number of steps. The 3M rows pool two training runs, the other rows are single runs. $^\dagger$Continued from the final checkpoint of the 10M run; from there the schedules follow the 30M budget, so the learning rate and entropy coefficient increase at the restart. {JOINT_DEFINITIONS}",
        "",
        r"\begin{table}[ht!]",
        r"\centering",
        rf"\caption{{Reward, slant range, GSD and completed episodes of jointly trained teams with one D2 drone per animal, per training budget, mean $\pm$ standard deviation over \(N={n}\) episodes per training run.}}",
        r"\label{tab:scaling_budget}",
        *resized_tabular(len(BUDGET_HEADER), latex_header(BUDGET_HEADER), rows),
        r"\end{table}",
    ]
    return "\n".join(lines)


def transposed_rows(groups, metrics, latex):
    columns = [column for _, group in groups for column in group]
    return [[latex_header([label])[0] if latex else label, *[metric(team, types, latex) for _, team, types in columns]] for label, metric in metrics]


def markdown_transposed_table(groups, metrics, corner):
    header = [corner, *[f"{group} {label}".strip() for group, columns in groups for label, _, _ in columns]]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in transposed_rows(groups, metrics, False)]
    return "\n".join(lines)


def latex_transposed_tabular(groups, metrics, corner):
    widths = [len(columns) for _, columns in groups]
    starts = np.cumsum([2, *widths[:-1]])
    group_row = " & ".join(["", *[rf"\multicolumn{{{w}}}{{c}}{{{group}}}" for (group, _), w in zip(groups, widths)]]) + r" \\"
    rules = " ".join(rf"\cmidrule(lr){{{a}-{a + w - 1}}}" for a, w in zip(starts, widths))
    label_row = " & ".join([corner, *[label for _, columns in groups for label, _, _ in columns]]) + r" \\"
    return [
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l" + "c" * sum(widths) + "}",
        r"\toprule",
        r"\toprule",
        group_row,
        rules,
        label_row,
        r"\midrule",
        r"\midrule",
        *[" & ".join(row) + r" \\" for row in transposed_rows(groups, metrics, True)],
        r"\bottomrule",
        r"\bottomrule",
        r"\end{tabular}%",
        "}",
    ]


def metric_cell(value, decimals, latex):
    return inline_value(value, decimals) if latex else format_value(value, decimals, False)


SCALING_METRICS = [
    ("Reward", lambda team, types, latex: metric_cell(team["reward"], 3, latex)),
    ("Slant range (m)", lambda team, types, latex: metric_cell(types[0]["distance"], 1, latex)),
    ("GSD (cm/px)", lambda team, types, latex: metric_cell(types[0]["gsd"], 2, latex)),
    ("Best GSD (cm/px)", lambda team, types, latex: metric_cell(team["best_gsd"], 2, latex)),
    ("Mean angular sep.", lambda team, types, latex: metric_cell(team["angular_separation"], 3, latex) if team["angular_separation"] else "--"),
]
JOINT_METRICS = [
    ("Reward", lambda team, types, latex: metric_cell(team["reward"], 3, latex)),
    ("Slant range (m)", lambda team, types, latex: metric_cell(types[0]["distance"], 1, latex)),
    ("GSD (cm/px)", lambda team, types, latex: metric_cell(types[0]["gsd"], 2, latex)),
    ("Completed episodes (%)", lambda team, types, latex: f"{team['completed']:.1f}"),
]


def scaling_groups(teams):
    groups = {}
    for team, types in scaling_teams(teams):
        groups.setdefault(types[0]["drone"], []).append((str(team["drones"]), team, types))
    return list(groups.items())


def joint_groups(teams):
    groups = {}
    for team, types in teams:
        label = f"{team['drones']} {'drone' if team['drones'] == 1 else 'drones'}, {team['animals']} {'animal' if team['animals'] == 1 else 'animals'}"
        groups.setdefault(label, []).append((policy_label(team), team, types))
    return list(groups.items())


def latex_scaling_table_transposed(teams, n):
    return "\n".join([
        rf"Homogeneous teams of one to three drones of each type observe a single CRW animal; {TRAINING} Reward varies between $-1$ and 1. {DEFINITIONS} Angular separation is undefined for one drone.",
        "",
        r"\begin{table*}[!ht]",
        r"\centering",
        rf"\caption{{Reward, slant range, GSD, best GSD and mean angular separation of homogeneous teams observing a single animal, mean $\pm$ standard deviation over \(N={n}\) episodes.}}",
        r"\label{tab:single_target_coordination}",
        *latex_transposed_tabular(scaling_groups(teams), SCALING_METRICS, r"\# Drones"),
        r"\end{table*}",
    ])


def latex_joint_table_transposed(teams, n):
    table = latex_joint_table(teams, n).split("\n")
    setup = table[0]
    caption = next(line for line in table if line.startswith(r"\caption"))
    return "\n".join([
        setup,
        "",
        r"\begin{table*}[ht!]",
        r"\centering",
        caption,
        r"\label{tab:scaling}",
        *latex_transposed_tabular(joint_groups(teams), JOINT_METRICS, "Policy"),
        r"\end{table*}",
    ])


def stacked_cells(teams, entity):
    cells = {(entity(team, types), team["drones"]): (team, types) for team, types in teams}
    entities = list(dict.fromkeys(key[0] for key in cells))
    columns = sorted({key[1] for key in cells})
    return cells, entities, columns


def stacked_row(cells, entity, columns, metric, latex):
    return [metric(*cells[(entity, column)], latex) if (entity, column) in cells else "--" for column in columns]


def markdown_stacked_table(cells, entities, columns, metrics, corner):
    lines = ["| " + " | ".join([corner, *map(str, columns)]) + " |", "|" + "---|" * (len(columns) + 1)]
    for label, metric in metrics:
        lines.append("| " + " | ".join([f"**{label}**", *[""] * len(columns)]) + " |")
        lines += ["| " + " | ".join([entity, *stacked_row(cells, entity, columns, metric, False)]) + " |" for entity in entities]
    return "\n".join(lines)


def latex_stacked_tabular(cells, entities, columns, metrics, column_title):
    width = len(columns) + 1
    lines = [
        r"{\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{l" + "c" * len(columns) + "}",
        r"\toprule",
        r"\toprule",
        rf" & \multicolumn{{{len(columns)}}}{{c}}{{{column_title}}} \\",
        rf"\cmidrule(lr){{2-{width}}}",
        " & ".join(["", *map(str, columns)]) + r" \\",
        r"\midrule",
        r"\midrule",
    ]
    for i, (label, metric) in enumerate(metrics):
        if i > 0:
            lines.append(r"\addlinespace")
        lines.append(rf"\multicolumn{{{width}}}{{l}}{{\textit{{{latex_header([label])[0]}}}}} \\")
        lines += [" & ".join([rf"\hspace{{0.5em}}{entity}", *stacked_row(cells, entity, columns, metric, True)]) + r" \\" for entity in entities]
    lines += [r"\bottomrule", r"\bottomrule", r"\end{tabular}", "}"]
    return lines


def scaling_stacked(teams):
    return stacked_cells(scaling_teams(teams), lambda team, types: types[0]["drone"])


def joint_stacked(teams):
    return stacked_cells(teams, lambda team, types: policy_label(team))


def latex_scaling_table_stacked(teams, n):
    return "\n".join([
        rf"Homogeneous teams of one to three drones of each type observe a single CRW animal; {TRAINING} Reward varies between $-1$ and 1. {DEFINITIONS} Angular separation is undefined for one drone.",
        "",
        r"\begin{table}[!ht]",
        r"\centering",
        rf"\caption{{Reward, slant range, GSD, best GSD and mean angular separation of homogeneous teams observing a single animal, mean $\pm$ standard deviation over \(N={n}\) episodes.}}",
        r"\label{tab:single_target_coordination}",
        *latex_stacked_tabular(*scaling_stacked(teams), SCALING_METRICS, r"\# Drones"),
        r"\end{table}",
    ])


def latex_joint_table_stacked(teams, n):
    table = latex_joint_table(teams, n).split("\n")
    caption = next(line for line in table if line.startswith(r"\caption"))
    return "\n".join([
        table[0],
        "",
        r"\begin{table}[ht!]",
        r"\centering",
        caption,
        r"\label{tab:scaling}",
        *latex_stacked_tabular(*joint_stacked(teams), JOINT_METRICS, r"\# Drones and animals"),
        r"\end{table}",
    ])


MORPHOLOGY_TABLES = {
    3: ("three", "tab:morphology_sensitivity", "morf_table_morphology"),
    2: ("two", "tab:morphology_sensitivity_pairs", "morf_table_pairs"),
}


def markdown_morphology_table(teams, drones):
    header = ["Team type", "Team", "Reward", "Mean angular sep.", "Best GSD (cm/px)", "Drone", "Slant range (m)", "GSD (cm/px)"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    previous_type = None
    for row in table_rows(morphology_teams(teams, drones), False):
        team_cells = [row["team"], row["reward"], row["angular_separation"], row["best_gsd"]] if row["first"] else ["", "", "", ""]
        type_cell = row["team_type"] if row["first"] and row["team_type"] != previous_type else ""
        previous_type = row["team_type"]
        lines.append("| " + " | ".join([type_cell, *team_cells, row["drone"], row["distance"], row["gsd"]]) + " |")
    return "\n".join(lines)


def latex_morphology_table(teams, n, drones):
    count_word, label, _ = MORPHOLOGY_TABLES[drones]
    rows = table_rows(morphology_teams(teams, drones), True)
    type_spans = {}
    for row in rows:
        type_spans[row["team_type"]] = type_spans.get(row["team_type"], 0) + 1
    lines = [
        rf"Teams of {count_word} drones with fixed compositions of the three drone types observe a single CRW animal; {TRAINING} Reward varies between $-1$ and 1. {DEFINITIONS}",
        "",
        r"\begin{table*}[ht!]",
        r"\centering",
        r"\renewcommand{\arraystretch}{1.25}",
        r"\setlength{\tabcolsep}{4pt}",
        "",
        rf"\caption{{Reward, mean angular separation and best GSD per team, and slant range and GSD per drone type, for teams of {count_word} drones observing a single animal, mean $\pm$ standard deviation over \(N={n}\) episodes.}}",
        rf"\label{{{label}}}",
        "",
        r"\begin{tabular}{l|l|ccc|cc}",
        r"\hline \hline",
        r"& & \multicolumn{5}{c}{\textbf{Metrics}} \\",
        r"\cline{3-7}",
        r"\textbf{Team type} & \textbf{Morphology}",
        r"& \textbf{Reward} & \textbf{Mean angular sep.} & \textbf{Best GSD (cm/px)} & \textbf{Slant range (m)} & \textbf{GSD (cm/px)} \\",
        r"\hline \hline",
    ]
    for i, row in enumerate(rows):
        team_type = row["team_type"]
        new_type = i == 0 or rows[i - 1]["team_type"] != team_type
        if new_type:
            if i > 0:
                lines += ["", r"\hline", r"\addlinespace[4pt]"]
            heading = team_type.title()
            lines += ["", f"% ---------------- {heading} ----------------"]
            lines.append(rf"\multirow{{{type_spans[team_type]}}}{{*}}{{\shortstack{{{heading.replace(' ', chr(92) * 2)}}}}}")
        span = row["span"]
        if row["first"]:
            team_cells = [rf"\multirow{{{span}}}{{*}}{{{row[key]}}}" if span > 1 else row[key] for key in ["team", "reward", "angular_separation", "best_gsd"]]
        else:
            team_cells = ["", "", "", ""]
        lines.append("& " + " & ".join([*team_cells, f"$(\\mathrm{{{row['drone']}}})\\ {row['distance'][1:-1]}$", row["gsd"]]) + r" \\")
        last_row = i == len(rows) - 1 or rows[i + 1]["team_type"] != team_type
        if not last_row:
            next_first = rows[i + 1]["first"]
            lines.append(r"\cline{2-7}" if next_first and span > 1 else r"\cline{6-7}")
    lines += ["", r"\hline \hline", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines)


DRONE_PARAMETERS = [
    ("Vertical FOV", lambda d, c: f"\\({d['ver_angle']:g}^\\circ\\)", lambda d, c: f"{d['ver_angle']:g}°"),
    ("Horizontal FOV", lambda d, c: f"\\({d['hor_angle']:g}^\\circ\\)", lambda d, c: f"{d['hor_angle']:g}°"),
    ("Sensor width", lambda d, c: f"{c['sensor_px']} px", lambda d, c: f"{c['sensor_px']} px"),
    ("GSD at 100 m", lambda d, c: f"{gsd_cm(d, c, 100.0):.2f} cm/px", lambda d, c: f"{gsd_cm(d, c, 100.0):.2f} cm/px"),
    ("View range", lambda d, c: f"{d['view_range']:g} m", lambda d, c: f"{d['view_range']:g} m"),
    ("Maximum camera rot.", lambda d, c: f"\\({d['max_cam_rot']:g}^\\circ\\)", lambda d, c: f"{d['max_cam_rot']:g}°"),
    ("Maximum altitude", lambda d, c: f"{d['max_altitude']:g} m", lambda d, c: f"{d['max_altitude']:g} m"),
    ("Maximum speed", lambda d, c: f"{d['max_speed']:g} m/s", lambda d, c: f"{d['max_speed']:g} m/s"),
    ("Disturbance mult.", lambda d, c: f"{d['disturbance_mult']:.1f}", lambda d, c: f"{d['disturbance_mult']:.1f}"),
    ("Spawn distance", lambda d, c: f"{d['spawn_dist'][0]:g}--{d['spawn_dist'][1]:g} m", lambda d, c: f"{d['spawn_dist'][0]:g}–{d['spawn_dist'][1]:g} m"),
]


def gsd_cm(drone, camera, distance):
    return 100 * distance * np.deg2rad(drone["hor_angle"]) / camera["sensor_px"]


def drone_config(summary_csvs, evals_root):
    for summary_csv in summary_csvs:
        for eval_name in pd.read_csv(summary_csv)["eval_dir"].unique():
            with open(Path(evals_root) / eval_name / "config.yaml") as f:
                config = yaml.safe_load(f)
            if set(config["drone"]) == set(DRONE_LABELS):
                return config
    raise ValueError("no evaluation with all drone types")


def markdown_drone_table(config):
    drones = [config["drone"][name] for name in DRONE_LABELS]
    lines = ["| Parameter | " + " | ".join(DRONE_LABELS.values()) + " |", "|---|" + "---|" * len(drones)]
    for label, _, text in DRONE_PARAMETERS:
        lines.append("| " + " | ".join([label, *[text(d, config["camera"]) for d in drones]]) + " |")
    return "\n".join(lines)


def latex_drone_table(config):
    drones = [config["drone"][name] for name in DRONE_LABELS]
    camera = config["camera"]
    reference_gsd = gsd_cm(config["drone"]["M2"], camera, config["drone"]["M2"]["view_range"])
    lines = [
        rf"The three cameras share the same sensor width and differ in field of view, so the narrow field of view of D1 gives the finest ground sample distance (GSD) at a given distance. The view range of each camera is the distance at which its GSD reaches the D2 reference of {reference_gsd:.2f} cm/px, so all drones see the animal at the same minimum image quality. The disturbance multiplier scales with speed to reflect larger or more powerful drones inducing stronger disturbance. All drones spawn at the same distance.",
        "",
        r"\begin{table}[!ht]",
        r"\centering",
        r"\setlength{\tabcolsep}{2pt}",
        r"\renewcommand{\arraystretch}{1.15}",
        r"\caption{Parameters of the three drone types.}",
        r"\label{tab:drone_parameterizations}",
        r"\begin{tabular}{llll}",
        r"\hline \hline",
        r"\textbf{Parameter} & " + " & ".join(rf"\textbf{{{label}}}" for label in DRONE_LABELS.values()) + r" \\",
        r"\hline \hline",
    ]
    for label, latex, _ in DRONE_PARAMETERS:
        lines.append(" & ".join([label, *[latex(d, camera) for d in drones]]) + r" \\")
    lines += [r"\hline \hline", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def main(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    teams = single_animal(collect(args.summaries, args.evals_root, args.policy))
    n = int(pd.read_csv(Path(args.evals_root) / pd.read_csv(args.summaries[0])["eval_dir"].iloc[0] / f"{args.policy}_ep.csv").shape[0])
    numbers_frame(teams).to_csv(out_dir / "morf_table.csv", index=False)
    (out_dir / "morf_table_scaling.md").write_text(markdown_scaling_table(teams) + "\n")
    (out_dir / "morf_table_scaling.tex").write_text(latex_scaling_table(teams, n) + "\n")
    (out_dir / "morf_table_scaling_transposed.md").write_text(markdown_transposed_table(scaling_groups(teams), SCALING_METRICS, "# Drones") + "\n")
    (out_dir / "morf_table_scaling_transposed.tex").write_text(latex_scaling_table_transposed(teams, n) + "\n")
    (out_dir / "morf_table_scaling_stacked.md").write_text(markdown_stacked_table(*scaling_stacked(teams), SCALING_METRICS, "# Drones") + "\n")
    (out_dir / "morf_table_scaling_stacked.tex").write_text(latex_scaling_table_stacked(teams, n) + "\n")
    for drones, (_, _, name) in MORPHOLOGY_TABLES.items():
        (out_dir / f"{name}.md").write_text(markdown_morphology_table(teams, drones) + "\n")
        (out_dir / f"{name}.tex").write_text(latex_morphology_table(teams, n, drones) + "\n")
    if all(Path(path).exists() for path in args.joint_summaries):
        joint = collect(args.joint_summaries, args.evals_root, args.policy, JOINT_CONFIGS)
        independent = collect(args.independent_summaries, args.evals_root, args.policy, INDEPENDENT_CONFIGS)
        single_init = collect(args.single_init_summaries, args.evals_root, args.policy, SINGLE_INIT_CONFIGS)
        scaling = joint_teams(teams, joint + single_init + independent)
        (out_dir / "morf_table_joint.md").write_text(markdown_team_table(scaling, JOINT_HEADER, policy_label) + "\n")
        (out_dir / "morf_table_joint.tex").write_text(latex_joint_table(scaling, n) + "\n")
        (out_dir / "morf_table_joint_transposed.md").write_text(markdown_transposed_table(joint_groups(scaling), JOINT_METRICS, "Policy") + "\n")
        (out_dir / "morf_table_joint_transposed.tex").write_text(latex_joint_table_transposed(scaling, n) + "\n")
        (out_dir / "morf_table_joint_stacked.md").write_text(markdown_stacked_table(*joint_stacked(scaling), JOINT_METRICS, "# Drones and animals") + "\n")
        (out_dir / "morf_table_joint_stacked.tex").write_text(latex_joint_table_stacked(scaling, n) + "\n")
        budget = sorted(joint + collect(args.budget_summaries, args.evals_root, args.policy, BUDGET_CONFIGS), key=lambda t: (t[0]["drones"], t[0]["steps"]))
        (out_dir / "morf_table_joint_budget.md").write_text(markdown_team_table(budget, BUDGET_HEADER, lambda team: steps_label(team, False)) + "\n")
        (out_dir / "morf_table_joint_budget.tex").write_text(latex_budget_table(budget, n) + "\n")
    config = drone_config(args.summaries, args.evals_root)
    (out_dir / "morf_table_drones.md").write_text(markdown_drone_table(config) + "\n")
    (out_dir / "morf_table_drones.tex").write_text(latex_drone_table(config) + "\n")
    print(f"Wrote morf_table.csv, morf_table_scaling, morf_table_morphology, morf_table_pairs, morf_table_joint, morf_table_joint_budget and morf_table_drones (.md, .tex) to {out_dir}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--summaries", nargs="+", default=SUMMARIES)
    parser.add_argument("--joint-summaries", nargs="+", default=JOINT_SUMMARIES)
    parser.add_argument("--independent-summaries", nargs="+", default=INDEPENDENT_SUMMARIES)
    parser.add_argument("--single-init-summaries", nargs="+", default=SINGLE_INIT_SUMMARIES)
    parser.add_argument("--budget-summaries", nargs="+", default=BUDGET_SUMMARIES)
    parser.add_argument("--evals-root", default="evals")
    parser.add_argument("--policy", default="mappo")
    parser.add_argument("--out-dir", default="table/morf_tables")
    args = parser.parse_args()

    main(args)
