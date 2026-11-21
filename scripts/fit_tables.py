import argparse
from pathlib import Path

import pandas as pd

SPECIES = {"jackals": ("JACKALS", "Jackals"), "pigeons": ("PIGEONS", "Pigeons"), "spur_winged_lapwings": ("SPUR", "Spur-winged lapwings"), "zebras": ("ZEBRAS", "Grevy's zebras")}
MODELS = ["CRW", "EE", "POI", "LPOI"]
METRICS = ["speed", "turn", "tortuosity", "revisitation", "mean"]
HEADERS = ["Speed", "Turn", "Tortuosity", "Revisit", "Mean"]
LEARNED = ["dqn", "ppo", "sac"]
CAPTION = r"Fit of the movement priors to the recorded tracks of held-out animals (mean $\pm$ standard deviation over five folds; lower is better) and mean total reward of the learned agents on the recorded tracks."
SETUP = (
    r"Each prior is fitted to the training animals and evaluated on the held-out animals in a five-fold cross-validation grouped by individual animal (mean $\pm$ standard deviation over folds); "
    r"all priors are scored on the pooled distributions of the held-out animals, and simulated tracks are subsampled at the observed sampling intervals. "
    r"Lower values indicate better agreement; 0 means that the simulated and observed distributions are identical. "
    r"Speed and tortuosity (path length divided by net displacement over six sampling intervals) are Wasserstein-1 distances between simulated and observed values, divided by the standard deviation of the observed values; "
    r"turn is the circular Wasserstein-1 distance between turning-angle histograms (72 bins), divided by the mean absolute circular deviation of the observed turning angles; "
    r"revisit is the absolute difference between simulated and observed fractions of point-of-interest entries that return to a previously visited point after at least 30~s, with points of interest inferred from the training animals. "
    r"Mean is the average of the four values. "
    r"Between animals: the real tracks of the training animals evaluated against those of the held-out animals, i.e. the variability between individuals that no population-level prior can remove. "
    r"Learned performance is the mean total reward of DQN, PPO and SAC trained with each movement prior and evaluated on the animal's recorded tracks."
)


def held_out(scores_path):
    scores = pd.read_csv(scores_path)
    grouped = scores.groupby("model")[METRICS]
    return grouped.mean(), grouped.std(ddof=1)


def learned_rewards(manifest_path):
    manifest = pd.read_csv(manifest_path)
    manifest = manifest[(manifest["table"] == "animals") & manifest["model"].isin(LEARNED)]
    rewards = {}
    for _, row in manifest.iterrows():
        reward = pd.read_csv(Path(row["eval_dir"]) / f"{row['policy']}_ep.csv")["reward"].mean()
        rewards.setdefault((row["animal"], row["column"]), []).append(reward)
    return {key: sum(values) / len(values) for key, values in rewards.items()}


def collect(args):
    rewards = learned_rewards(args.manifest)
    tables = {}
    for species, (animal, label) in SPECIES.items():
        mean, std = held_out(Path(args.holdout_dir) / species / args.scores)
        tables[species] = {"label": label, "mean": mean, "std": std, "reward": {model: rewards[(animal, model)] for model in MODELS}}
    return tables


def numbers_frame(tables):
    records = []
    for species, t in tables.items():
        for model in MODELS + ["Floor"]:
            records.append({
                "species": species,
                "model": model,
                **t["mean"].loc[model].to_dict(),
                **{f"{m}_std": t["std"].loc[model, m] for m in METRICS},
                "learned_reward": t["reward"].get(model),
            })
    return pd.DataFrame(records)


def bold(text, flag, latex):
    if not flag:
        return text
    if not latex:
        return f"**{text}**"
    return rf"{{\boldmath{text}}}" if text.startswith("$") else rf"\textbf{{{text}}}"


def pm_cell(mean, std, latex):
    return f"${mean:.3f} \\pm {std:.3f}$" if latex else f"{mean:.3f} ± {std:.3f}"


def rows_for(t, latex):
    best_fit = t["mean"].loc[MODELS, "mean"].idxmin()
    best_reward = max(t["reward"], key=t["reward"].get)
    rows = []
    for model in MODELS:
        cells = [pm_cell(t["mean"].loc[model, m], t["std"].loc[model, m], latex) for m in METRICS]
        cells[-1] = bold(cells[-1], model == best_fit, latex)
        rows.append([model, *cells, bold(f"{t['reward'][model]:.3f}", model == best_reward, latex)])
    rows.append(["Between animals", *[pm_cell(t["mean"].loc["Floor", m], t["std"].loc["Floor", m], latex) for m in METRICS], ""])
    return rows


def markdown_table(tables):
    lines = ["| Species | Model | " + " | ".join(HEADERS) + " | Avg. total reward |", "|---|---|" + "---|" * (len(HEADERS) + 1)]
    for t in tables.values():
        for i, row in enumerate(rows_for(t, False)):
            lines.append("| " + " | ".join([t["label"] if i == 0 else "", *row]) + " |")
    return "\n".join(lines)


SPECIES_CELLS = {"Spur-winged lapwings": r"\makecell[c]{Spur-winged\\lapwings}"}


def latex_table(tables):
    n_cols = 3 + len(HEADERS)
    lines = [
        SETUP,
        "",
        r"\begin{table}[pos=h]",
        r"\centering",
        r"\renewcommand\theadfont{\bfseries}",
        r"\renewcommand\theadalign{cc}",
        r"\setlength{\tabcolsep}{4pt}",
        rf"\caption{{{CAPTION}}}",
        r"\label{tab:model_fit_all_species}",
        "",
        r"\begin{tabular}{l|l|" + "c" * len(HEADERS) + "|c}",
        r"\hline \hline",
        r"\rule{0pt}{4.2ex}",
        "&",
        "&",
        r"\multicolumn{" + str(len(HEADERS)) + r"}{c|}{\textbf{Behaviour fit (held-out)}}",
        "&",
        r"\makecell[c]{\textbf{Learned}\\[2pt]\textbf{performance}} \\",
        rf"\cline{{3-{n_cols}}}",
        r"\rule{0pt}{4.2ex}",
        r"\textbf{Species}",
        "&",
        r"\textbf{Model}",
        *[line for h in HEADERS for line in ["&", rf"\textbf{{{h}}}"]],
        "&",
        r"\makecell[c]{\textbf{Avg. total}\\[2pt]\textbf{reward}} \\",
        r"\hline \hline",
    ]
    for s, t in enumerate(tables.values()):
        rows = rows_for(t, True)
        lines.append("")
        for i, row in enumerate(rows):
            if i == len(rows) - 1:
                lines.append(rf"\cline{{2-{n_cols}}}")
            species = rf"\multirow{{{len(rows)}}}{{*}}{{{SPECIES_CELLS.get(t['label'], t['label'])}}}" if i == 0 else ""
            if species:
                lines.append(species)
            lines.append("& " + " & ".join(row) + r" \\")
        if s < len(tables) - 1:
            lines += ["", r"\hline"]
    lines += ["", r"\hline \hline", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def main(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = collect(args)
    numbers_frame(tables).to_csv(out_dir / "fit_table.csv", index=False)
    (out_dir / "fit_table.md").write_text(markdown_table(tables) + "\n")
    (out_dir / "fit_table.tex").write_text(latex_table(tables) + "\n")
    print(f"Wrote fit_table.{{csv,md,tex}} to {out_dir}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--holdout-dir", default="table/fit_holdout")
    parser.add_argument("--scores", default="holdout_global_scores.csv")
    parser.add_argument("--manifest", default="table/paper_eval_manifest.csv")
    parser.add_argument("--out-dir", default="table/fit_tables")
    args = parser.parse_args()

    main(args)
