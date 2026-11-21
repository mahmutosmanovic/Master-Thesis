import argparse
from pathlib import Path

import pandas as pd
import yaml

from .gsd_analysis import _per_drone_frame

COLUMNS = ["CRW", "EE", "POI", "LPOI"]
ANIMALS = {"JACKALS": "Jackals", "PIGEONS": "Pigeons", "SPUR": "Spur-winged lapwings", "ZEBRAS": "Grevy's zebras"}
MODELS = {
    "centroid": "Rule-based",
    "wildwing": "WildWing",
    "wildwing_yaw": "WildWing + yaw",
    "kline2024": "Kline 2024",
    "kline2024_yaw": "Kline 2024 + yaw",
    "bennitt2019": "Bennitt 2019",
    "duporge2021": "Duporge 2021",
    "cinewild": "CineWild",
    "mpc_oracle": "MPC oracle",
    "dqn": "DQN",
    "ppo": "PPO",
    "sac": "SAC",
}
SYNTHETIC_METRICS = ["Total reward", "Distance reward", "Disturbance penalty", "Slant range (m)", "GSD (cm/px)", "Target loss (%)"]
ANIMAL_METRICS = ["Rtot", "Rdist", "Pdisturb", "Slant range (m)", "GSD (cm/px)", "Target loss (%)"]
MAIN_MODELS = ["centroid", "wildwing_yaw", "kline2024_yaw", "bennitt2019", "duporge2021", "cinewild", "mpc_oracle", "dqn", "ppo", "sac"]
MAIN_METRICS = ["Total reward", "Disturbance penalty", "Slant range (m)", "GSD (cm/px)"]
LEARNED_MODELS = ["dqn", "ppo", "sac"]
METRIC_DECIMALS = {"Slant range (m)": 1, "GSD (cm/px)": 2}
TARGET_LOSS_NOTE = r"Target loss is the percentage of episodes terminated because the target was out of view for the grace period."
GSD_NOTE = r"Slant range is the distance from the drone to the target, averaged over all steps. GSD is the ground sample distance on the target (cm per pixel; 3840 px across the $140^\circ$ horizontal field of view), averaged over the steps in which the target is in view; lower values mean finer detail."
ORACLE_NOTE = r"The MPC oracle plans with the true future animal trajectory and serves as an upper reference."
VARIANT_NOTE = r"WildWing and Kline 2024 follow the published rules; the + yaw variants add proportional camera yaw and a retreat rule against overflight."
ANIMAL_STACKS = {"Spur-winged lapwings": r"\shortstack{Spur-\\winged\\lapwings}"}
HEADER_STACKS = {"Spur-winged lapwings": r"\shortstack{Spur-winged\\lapwings}", "Grevy's zebras": r"\shortstack{Grevy's\\zebras}"}
LATEX_LABELS = {
    "Rtot": r"$R_{\text{tot}}$",
    "Rdist": r"$R_{\text{dist}}$",
    "Pdisturb": r"$P_{\text{disturb}}$",
    "Target loss (%)": r"Target loss (\%)",
}


def mean_std(series):
    return series.mean(), series.std(ddof=1)


def target_loss_percent(eval_dir, policy, config):
    max_steps = int(config["max_episode_steps"])
    grace = int(config["track_loss_grace"])

    steps = pd.read_csv(Path(eval_dir) / f"{policy}.csv", usecols=["episode", "step", "entity_type", "r_vis"])
    drones = steps[steps["entity_type"] != "animal"].sort_values(["episode", "step"])

    lost = 0
    episodes = drones.groupby("episode")
    for _, episode in episodes:
        ended_early = episode["step"].max() < max_steps
        if ended_early and (episode["r_vis"].tail(grace) == 0).all():
            lost += 1
    return 100.0 * lost / episodes.ngroups


def image_metrics(eval_dir, policy, config):
    frame = _per_drone_frame(Path(eval_dir) / f"{policy}.csv", config)
    return mean_std(frame.groupby("episode")["dist"].mean()), mean_std(frame[frame["visible"]].groupby("episode")["gsd"].mean() * 100)


def summarize(eval_dir, policy):
    with open(Path(eval_dir) / "config.yaml") as f:
        config = yaml.safe_load(f)
    episodes = pd.read_csv(Path(eval_dir) / f"{policy}_ep.csv")
    slant_range, gsd = image_metrics(eval_dir, policy, config)
    return {
        "reward": mean_std(episodes["reward"]),
        "r_dist": mean_std(episodes["r_dist"] + 1.0),
        "p_disturbance": mean_std(episodes["p_disturbance"]),
        "slant_range": slant_range,
        "gsd": gsd,
        "target_loss": target_loss_percent(eval_dir, policy, config),
    }


def cell_values(summary):
    return [summary["reward"], summary["r_dist"], summary["p_disturbance"], summary["slant_range"], summary["gsd"], summary["target_loss"]]


def format_cell(value, latex, decimals=3):
    if isinstance(value, tuple):
        text = f"{value[0]:.{decimals}f} \\pm {value[1]:.{decimals}f}" if latex else f"{value[0]:.{decimals}f} ± {value[1]:.{decimals}f}"
    else:
        text = f"{value:.0f}"
    return f"${text}$" if latex else text


def collect(manifest):
    cache = {}
    results = {}
    for _, row in manifest.iterrows():
        key = (row["eval_dir"], row["policy"])
        if key not in cache:
            cache[key] = summarize(*key)
        results[(row["table"], row["animal"] if isinstance(row["animal"], str) else "", row["model"], row["column"])] = cell_values(cache[key])
    return results


def synthetic_rows(results, latex, models=MODELS, metrics=SYNTHETIC_METRICS):
    blocks = []
    for model in models:
        block = []
        for i, metric in enumerate(metrics):
            cells = [format_cell(results[("synthetic", "", model, column)][SYNTHETIC_METRICS.index(metric)], latex, METRIC_DECIMALS.get(metric, 3)) for column in COLUMNS]
            block.append([MODELS[model] if i == 0 else "", LATEX_LABELS.get(metric, metric) if latex else metric, *cells])
        blocks.append(block)
    return blocks


def best_columns(results):
    return {
        (animal, model): max(COLUMNS, key=lambda column: results[("animals", animal, model, column)][0][0])
        for animal in ANIMALS for model in LEARNED_MODELS
    }


def transfer_rows(results, latex):
    best = best_columns(results)
    blocks = []
    for model in MAIN_MODELS:
        block = []
        for i, metric in enumerate(MAIN_METRICS):
            cells = []
            for animal in ANIMALS:
                column = best.get((animal, model), COLUMNS[0])
                cell = format_cell(results[("animals", animal, model, column)][SYNTHETIC_METRICS.index(metric)], latex, METRIC_DECIMALS.get(metric, 3))
                cells.append(f"{cell} ({column})" if model in LEARNED_MODELS else cell)
            block.append([MODELS[model] if i == 0 else "", LATEX_LABELS.get(metric, metric) if latex else metric, *cells])
        blocks.append(block)
    return blocks


def animal_rows(results, latex):
    animals = []
    for animal, animal_label in ANIMALS.items():
        blocks = []
        for model, label in MODELS.items():
            block = []
            for i, metric in enumerate(ANIMAL_METRICS):
                cells = [format_cell(results[("animals", animal, model, column)][i], latex, METRIC_DECIMALS.get(metric, 3)) for column in COLUMNS]
                block.append([label if i == 0 else "", LATEX_LABELS.get(metric, metric) if latex else metric, *cells])
            blocks.append(block)
        animals.append((animal_label, blocks))
    return animals


CSV_METRICS = [("total_reward", 3), ("distance_reward", 3), ("disturbance_penalty", 3), ("slant_range_m", 1), ("gsd_cm_per_px", 2)]


def animal_frame(results):
    records = []
    for animal, animal_label in ANIMALS.items():
        for model, label in MODELS.items():
            for column in COLUMNS:
                values = results[("animals", animal, model, column)]
                record = {"animal": animal_label, "model": label, "movement_prior": column}
                for (name, decimals), value in zip(CSV_METRICS, values):
                    record[name], record[f"{name}_std"] = round(value[0], decimals), round(value[1], decimals)
                record["target_loss_pct"] = round(values[-1])
                records.append(record)
    return pd.DataFrame(records)


def markdown_block_table(blocks, columns):
    lines = ["| Model | Metric | " + " | ".join(columns) + " |", "|---|---|" + "---|" * len(columns)]
    for block in blocks:
        lines += ["| " + " | ".join(row) + " |" for row in block]
    return "\n".join(lines)


def markdown_animal_table(results):
    lines = ["| Animal | Model | Metric | " + " | ".join(COLUMNS) + " |", "|---|---|---|" + "---|" * len(COLUMNS)]
    for animal_label, blocks in animal_rows(results, False):
        for b, block in enumerate(blocks):
            for r, row in enumerate(block):
                lines.append("| " + " | ".join([animal_label if b == 0 and r == 0 else "", *row]) + " |")
    return "\n".join(lines)


def latex_block_table(blocks, columns, caption, label, setup, placement="!ht", column_spec="p{3cm}p{4.5cm}", column_sep="4pt"):
    lines = [
        setup,
        "",
        rf"\begin{{table*}}[{placement}]",
        r"\centering",
        rf"\setlength{{\tabcolsep}}{{{column_sep}}}",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\begin{tabular}{" + column_spec + "c" * len(columns) + "}",
        r"\hline \hline",
        r"\textbf{Model} & \textbf{Metric} & " + " & ".join(rf"\textbf{{{HEADER_STACKS.get(c, c)}}}" for c in columns) + r" \\",
        r"\hline \hline",
    ]
    for b, block in enumerate(blocks):
        lines += [" & ".join(row) + r" \\" for row in block]
        lines.append(r"\midrule" if b < len(blocks) - 1 else r"\hline \hline")
    lines += [r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines)


def latex_main_synthetic(results):
    caption = r"Total reward, disturbance penalty, slant range (m) and GSD (cm/px) on the four synthetic behaviours, mean $\pm$ standard deviation over \(N=100\) episodes."
    setup = r"All methods are evaluated on unseen synthetically generated episodes with a D2 drone and no wind. " + ORACLE_NOTE + " " + GSD_NOTE
    return latex_block_table(synthetic_rows(results, True, MAIN_MODELS, MAIN_METRICS), COLUMNS, caption, "tab:behavior_results_full", setup)


def latex_main_transfer(results):
    caption = r"Total reward, disturbance penalty, slant range (m) and GSD (cm/px) on the recorded tracks of each animal, best movement prior per learned agent, mean $\pm$ standard deviation over \(N=100\) episodes."
    setup = r"All methods are evaluated on replayed recorded tracks (GPS for jackals, pigeons and lapwings; drone video for zebras) with a D2 drone and no wind. For each learned agent, the movement prior (CRW, EE, POI or LPOI, unfitted parameters) with the highest mean total reward is shown; baselines are not trained, so no prior is selected for them."
    return latex_block_table(transfer_rows(results, True), list(ANIMALS.values()), caption, "tab:behavior_results_selected_animals", setup, "pos=h!", "ll", "2pt")


def latex_synthetic(results):
    caption = r"Total reward, distance reward, disturbance penalty, slant range (m), GSD (cm/px) and target loss of all methods on the four synthetic behaviours, mean $\pm$ standard deviation over \(N=100\) episodes."
    setup = r"Same evaluation as Table~\ref{tab:behavior_results_full}, with all baseline variants. " + VARIANT_NOTE + " " + TARGET_LOSS_NOTE
    return latex_block_table(synthetic_rows(results, True), COLUMNS, caption, "tab:behavior_results_full_baselines", setup, "pos=h")


def latex_animals(results):
    rows_per_animal = len(MODELS) * len(ANIMAL_METRICS)
    lines = [
        r"Same evaluation as Table~\ref{tab:behavior_results_selected_animals}, for every movement prior. Baselines are not trained, so their values are identical across priors.",
        "",
        r"\begin{table}[pos=h]",
        r"\centering",
        r"\setlength{\tabcolsep}{4pt}",
        r"\caption{Total reward, distance reward, disturbance penalty, slant range (m), GSD (cm/px) and target loss on the recorded tracks of each animal for every movement prior, mean $\pm$ standard deviation over \(N=100\) episodes.}",
        r"\label{tab:behavior_results_full_animals}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}p{1.0cm}cp{1.3cm}cccc}",
        r"\hline \hline",
        r"\textbf{Animal} & \textbf{Model} & \textbf{Metric} & " + " & ".join(rf"\textbf{{{c}}}" for c in COLUMNS) + r" \\",
        r"\hline \hline",
    ]
    animals = animal_rows(results, True)
    for a, (animal_label, blocks) in enumerate(animals):
        lines.append("")
        for b, block in enumerate(blocks):
            for r, row in enumerate(block):
                animal_cell = rf"\multirow{{{rows_per_animal}}}{{*}}{{{ANIMAL_STACKS.get(animal_label, animal_label)}}}" if b == 0 and r == 0 else ""
                model_cell = rf"\multirow{{{len(block)}}}{{*}}{{{row[0]}}}" if r == 0 else ""
                lines.append(" & ".join([animal_cell, model_cell, *row[1:]]) + r" \\")
            if b < len(blocks) - 1:
                lines.append(r"\cmidrule(lr){2-7}")
        if a < len(animals) - 1:
            lines += ["", r"\midrule"]
    lines += [r"\hline \hline", r"\end{tabular*}", r"\end{table}"]
    return "\n".join(lines)


def main(manifest_csv, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = collect(pd.read_csv(manifest_csv))
    main_md = markdown_block_table(synthetic_rows(results, False, MAIN_MODELS, MAIN_METRICS), COLUMNS) + "\n\n" + markdown_block_table(transfer_rows(results, False), list(ANIMALS.values()))
    supplementary_md = markdown_block_table(synthetic_rows(results, False), COLUMNS) + "\n\n" + markdown_animal_table(results)
    (out_dir / "paper_tables_main.md").write_text(main_md + "\n")
    (out_dir / "paper_tables_main.tex").write_text(latex_main_synthetic(results) + "\n\n" + latex_main_transfer(results) + "\n")
    (out_dir / "paper_tables_supplementary.md").write_text(supplementary_md + "\n")
    (out_dir / "paper_tables_supplementary.tex").write_text(latex_synthetic(results) + "\n\n" + latex_animals(results) + "\n")
    animal_frame(results).to_csv(out_dir / "paper_tables_supplementary_animals.csv", index=False)
    print(f"Wrote paper_tables_main.{{md,tex}}, paper_tables_supplementary.{{md,tex}} and paper_tables_supplementary_animals.csv to {out_dir}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="table/paper_eval_manifest.csv")
    parser.add_argument("--out-dir", default="table/paper_tables")
    args = parser.parse_args()

    main(args.manifest, args.out_dir)
