import argparse
from pathlib import Path

import pandas as pd

from .paper_tables import COLUMNS, MODELS

BASELINES = ["centroid", "wildwing_yaw", "kline2024_yaw", "bennitt2019", "duporge2021", "cinewild"]
AGENTS = ["sac", "ppo", "dqn"]
CONDITIONS = {
    "clean": ("Clean", "", ""),
    "miss_p10": ("Missed", "p = 0.10", r"$p=0.10$"),
    "miss_p25": ("Missed", "p = 0.25", r"$p=0.25$"),
    "miss_p50": ("Missed", "p = 0.50", r"$p=0.50$"),
    "burst_p10": ("Bursty missed", "p = 0.10", r"$p=0.10$"),
    "burst_p25": ("Bursty missed", "p = 0.25", r"$p=0.25$"),
    "burst_p50": ("Bursty missed", "p = 0.50", r"$p=0.50$"),
    "pos_2m": ("Position", "σ = 2 m", r"$\sigma=2$ m"),
    "pos_5m": ("Position", "σ = 5 m", r"$\sigma=5$ m"),
    "pos_10m": ("Position", "σ = 10 m", r"$\sigma=10$ m"),
    "vel_1ms": ("Velocity", "σ = 1 m/s", r"$\sigma=1$ m/s"),
    "vel_2ms": ("Velocity", "σ = 2 m/s", r"$\sigma=2$ m/s"),
    "vel_4ms": ("Velocity", "σ = 4 m/s", r"$\sigma=4$ m/s"),
    "vel_none": ("Velocity", "removed", "removed"),
}
GROUP_BREAKS = ["clean", "miss_p50", "burst_p50", "pos_10m"]
FAMILIES = {"clean": "Clean", "miss": "Missed", "burst": "Bursty missed", "pos": "Position", "vel": "Velocity"}
TRAINING_GROUPS = {
    "none": ("Baselines", BASELINES),
    "clean": ("Clean-trained", AGENTS),
    "noise": ("Noise-trained", AGENTS),
    "predict": ("Clean-trained + prediction", AGENTS),
}
TRAINING_SUFFIX = {"none": "", "clean": "", "noise": " (noise-trained)", "predict": " (+ prediction)"}
SUPPLEMENTARY_PARTS = {"baselines": ["none"], "agents": ["clean", "noise", "predict"]}
SETUP = r"Only the policy input is perturbed; environment, disturbance and reward use the true state. Missed detections replace the animal's observation with the out-of-view observation, independently per step or in bursts (1 s mean), at \(p=0.10, 0.25, 0.50\); position errors (\(\sigma=2, 5, 10\) m) and velocity errors (\(\sigma=1, 2, 4\) m/s, or velocity removed) are zero-mean Gaussian. Clean-trained agents are those of Table~\ref{tab:behavior_results_full}; noise-trained agents draw zero, one or two perturbation types at a random listed level in each training episode; with prediction, the clean-trained agents receive a constant-velocity prediction of the animal whenever no detection is available, without retraining. All agents use the final checkpoint. Per-behaviour and per-level results are given in Tables~\ref{tab:perception_reward_baselines}--\ref{tab:perception_target_loss_agents}."
SUPPLEMENTARY_SETUP = r"Per-behaviour and per-level results of the perturbation experiment in Table~\ref{tab:perception_summary}. Target loss is the percentage of episodes terminated because the target was out of view for the grace period."


def summarize(episodes_csv, methods, training):
    episodes = pd.read_csv(episodes_csv)
    episodes = episodes[episodes["method"].isin(methods)]
    summary = episodes.groupby(["setting", "method", "condition"]).agg(
        reward=("reward", "mean"),
        reward_std=("reward", lambda x: x.std(ddof=1)),
        target_loss=("target_lost", "mean"),
        n=("reward", "size"),
    ).reset_index()
    summary["target_loss"] *= 100
    summary.insert(2, "training", training)
    return summary


def collect(baselines_csv, original_csv, noise_trained_csv, predict_csv):
    summary = pd.concat([
        summarize(baselines_csv, BASELINES, "none"),
        summarize(original_csv, AGENTS, "clean"),
        summarize(noise_trained_csv, AGENTS, "noise"),
        summarize(predict_csv, AGENTS, "predict"),
    ], ignore_index=True)
    expected = len(COLUMNS) * len(CONDITIONS) * (len(BASELINES) + 3 * len(AGENTS))
    if len(summary) != expected or (summary["n"] != summary["n"].max()).any():
        raise ValueError(f"expected {expected} cells with equal episode counts, got {len(summary)}")
    return summary


def table_columns(trainings=tuple(TRAINING_GROUPS)):
    return [(model, training) for training in trainings for model in TRAINING_GROUPS[training][1]]


LATEX_METRICS = {
    "reward": ("Mean total reward", "tab:perception_reward", lambda row: f"{row['reward']:.2f}"),
    "target_loss": ("Target loss (\\%)", "tab:perception_target_loss", lambda row: f"{row['target_loss']:.0f}"),
}
PART_TITLES = {"baselines": "baselines", "agents": "learned agents"}


def format_cell(row):
    return f"{row['reward']:.2f} ({row['target_loss']:.0f})"


def cells(summary, formatter=format_cell):
    return {(r["setting"], r["method"], r["training"], r["condition"]): formatter(r) for _, r in summary.iterrows()}


def condense(summary):
    families = summary.assign(family=summary["condition"].str.split("_").str[0])
    return families.groupby(["training", "method", "family"])[["reward", "target_loss"]].mean().reset_index()


def main_cells(condensed):
    return {(r["method"], r["training"], r["family"]): format_cell(r) for _, r in condensed.iterrows()}


def markdown_main_table(condensed):
    values = main_cells(condensed)
    lines = ["| Training | Model | " + " | ".join(FAMILIES.values()) + " |", "|---|---|" + "---|" * len(FAMILIES)]
    for training, (group_label, models) in TRAINING_GROUPS.items():
        for i, model in enumerate(models):
            row = [values[(model, training, family)] for family in FAMILIES]
            lines.append("| " + " | ".join([group_label if i == 0 else "", MODELS[model], *row]) + " |")
    return "\n".join(lines)


def latex_main_table(condensed, n):
    values = main_cells(condensed)
    lines = [
        SETUP,
        "",
        r"\begin{table}[!ht]",
        r"\centering",
        r"\setlength{\tabcolsep}{4pt}",
        rf"\caption{{Mean total reward and target loss (\%, in parentheses) under perturbed animal observations, averaged over the four synthetic behaviours and over the levels of each perturbation type, \(N={n}\) episodes per condition.}}",
        r"\label{tab:perception_summary}",
        "",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{l" + "c" * len(FAMILIES) + "}",
        r"\hline \hline",
        r"\textbf{Model} & " + " & ".join(r"\textbf{\shortstack{" + label.replace(" ", r"\\") + "}}" for label in FAMILIES.values()) + r" \\",
        r"\hline \hline",
    ]
    for g, (training, (group_label, models)) in enumerate(TRAINING_GROUPS.items()):
        lines.append(rf"\multicolumn{{{1 + len(FAMILIES)}}}{{l}}{{\textit{{{group_label}}}}} \\")
        for model in models:
            row = [values[(model, training, family)] for family in FAMILIES]
            lines.append(" & ".join([MODELS[model], *row]) + r" \\")
        lines.append(r"\midrule" if g < len(TRAINING_GROUPS) - 1 else r"\hline \hline")
    lines += [r"\end{tabular}%", "}", "", r"\end{table}"]
    return "\n".join(lines)


def markdown_table(summary):
    values = cells(summary)
    header = [MODELS[model] + TRAINING_SUFFIX[training] for model, training in table_columns()]
    lines = ["| Setting | Perturbation | Level | " + " | ".join(header) + " |", "|---|---|---|" + "---|" * len(header)]
    for setting in COLUMNS:
        family = None
        for i, (condition, (label, level, _)) in enumerate(CONDITIONS.items()):
            row = [values[(setting, model, training, condition)] for model, training in table_columns()]
            lines.append("| " + " | ".join([setting if i == 0 else "", label if label != family else "", level, *row]) + " |")
            family = label
    return "\n".join(lines)


def latex_table(summary, metric, part):
    title, label, formatter = LATEX_METRICS[metric]
    trainings = SUPPLEMENTARY_PARTS[part]
    columns = table_columns(trainings)
    values = cells(summary, formatter)
    n = int(summary["n"].max())
    model_headers = [r"\textbf{\shortstack{" + MODELS[model].replace(" + ", r"\\+ ").replace(" 20", r"\\20").replace("-", r"-\\") + "}}" for model, _ in columns]
    group_header, rules, start = [], [], 3
    for training in trainings:
        group_label, models = TRAINING_GROUPS[training]
        stacked = group_label.replace(" + ", r"\\+ ")
        group_header.append(rf"\multicolumn{{{len(models)}}}{{c}}{{\textbf{{\shortstack{{{stacked}}}}}}}")
        rules.append(rf"\cmidrule(lr){{{start}-{start + len(models) - 1}}}")
        start += len(models)
    lines = [
        r"\begin{table}[pos=h]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\renewcommand{\arraystretch}{0.92}",
        rf"\caption{{{title} of the {PART_TITLES[part]} under perturbed animal observations, per behaviour and perturbation level, \(N={n}\) episodes per cell.}}",
        rf"\label{{{label}_{part}}}",
        r"\begin{tabular}{ll" + "c" * len(columns) + "}",
        r"\hline \hline",
        " & & " + " & ".join(group_header) + r" \\",
        " ".join(rules),
        r"\textbf{Perturbation} & \textbf{Level} & " + " & ".join(model_headers) + r" \\",
        r"\hline \hline",
    ]
    for s, setting in enumerate(COLUMNS):
        lines.append(rf"\multicolumn{{{2 + len(columns)}}}{{l}}{{\textbf{{{setting}}}}} \\")
        lines.append(r"\midrule")
        family = None
        for condition, (family_label, _, level) in CONDITIONS.items():
            row = [values[(setting, model, training, condition)] for model, training in columns]
            lines.append(" & ".join([family_label if family_label != family else "", level, *row]) + r" \\")
            family = family_label
            if condition in GROUP_BREAKS:
                lines[-1] += r"[2pt]"
        lines.append(r"\midrule" if s < len(COLUMNS) - 1 else r"\hline \hline")
    lines += [r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def main(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = collect(args.baselines, args.original, args.noise_trained, args.predict)
    condensed = condense(summary)
    n = int(summary["n"].max())
    order = {condition: i for i, condition in enumerate(CONDITIONS)}
    summary.sort_values(["setting", "training", "method", "condition"], key=lambda c: c.map(order) if c.name == "condition" else c).to_csv(out_dir / "perception_table.csv", index=False)
    condensed.to_csv(out_dir / "perception_table_main.csv", index=False)
    (out_dir / "perception_table_main.md").write_text(markdown_main_table(condensed) + "\n")
    (out_dir / "perception_table_main.tex").write_text(latex_main_table(condensed, n) + "\n")
    (out_dir / "perception_table_supplementary.md").write_text(markdown_table(summary) + "\n")
    (out_dir / "perception_table_supplementary.tex").write_text("\n\n".join([SUPPLEMENTARY_SETUP, *(latex_table(summary, metric, part) for metric in LATEX_METRICS for part in SUPPLEMENTARY_PARTS)]) + "\n")
    print(f"Wrote perception_table_main.{{csv,md,tex}}, perception_table_supplementary.{{md,tex}} and perception_table.csv to {out_dir}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--baselines", default="table/perception_seed42/episodes.csv")
    parser.add_argument("--original", default="table/perception_seed42_last/episodes.csv")
    parser.add_argument("--noise-trained", default="table/perception_trained_seed42/episodes.csv")
    parser.add_argument("--predict", default="table/perception_seed42_last_predict/episodes.csv")
    parser.add_argument("--out-dir", default="table/perception_tables")
    args = parser.parse_args()

    main(args)
