import argparse
from pathlib import Path

HEADERS = ["Study", "Task", "Control", "Drones", "Disturbance handling", "Animal response", "Animal movement", "Evaluation", "Observation quality"]
WIDTHS = ["1.6cm", "1.8cm", "1.8cm", "1.0cm", "2.3cm", "1.5cm", "2.2cm", "1.5cm", "1.7cm"]

NAMES = {
    "cliff2018robotic": "Cliff et al. 2018",
    "Nguyen2019": "Nguyen et al. 2019",
    "tallamraju2020": "Tallamraju et al. 2020",
    "Li2022": "Li et al. 2022",
    "chen2023": "Chen et al. 2024",
    "Grushchak2024": "Grushchak et al. 2024",
    "kline2024imageomics": "Kline et al. 2024",
    "Kline2025": "Kline et al. 2026",
    "kline2025edge": "Kline et al. 2025",
    "pueyo2025cinewild": "Pueyo et al. 2025",
    "schultz2025": "Schultz et al. 2025",
}

ROWS = [
    ("cliff2018robotic", "Radio localisation of tagged birds", "Information-based planning", "1",
     "Not modelled (constant 75 m altitude to clear the canopy)", "Real animals; none observed", "Real birds", "Field", "Localisation accuracy"),
    ("Nguyen2019", "Radio localisation of multiple tags", "POMDP, information gain", "1",
     "Not modelled", "No", "Random walk (sim.); tags carried by volunteers (field)", "Sim. + field", "Localisation error"),
    ("tallamraju2020", "Human motion capture (non-animal)", "Learned (PPO, decentralised)", "2",
     "Not modelled (inter-drone collision only)", "No", "Simulated walking human; real human", "Sim. + real", "Pose error, image centring"),
    ("Li2022", "Observing a group of animals", "Geometric guidance (motion camouflage)", "1",
     "Visual disturbance reduced by motion camouflage", "No", "Fixed habitat point", "Sim.", "--"),
    ("chen2023", "Radio localisation of tagged animals", "POMDP, information-theoretic", "1",
     "Constraint: 50 m void region, constant altitude", "Real animals in field trials", "Wandering model (sim.); mostly stationary wombats (field)", "Sim. + field", "Localisation error"),
    ("Grushchak2024", "Video of herds", "Decentralised k-coverage", "1--3 per herd",
     "Drone noise reported as a metric", "No", "Synthetic herd model (KABR-based)", "Sim.", "k-coverage, centrality, viewing angles"),
    ("kline2024imageomics", "Behaviour video of herds", "Rule-based (bounding box)", "1",
     "Preferred altitude range", "Recorded footage", "Recorded flights (KABR)", "Offline field data", "Bounding-box size"),
    ("Kline2025", "Behaviour video of herds", "Rule-based (herd centroid)", "1",
     "Not modelled", "Real animals", "Real animals", "Field", "--"),
    ("kline2025edge", "Vigilance monitoring for the operator", "Human pilot with automated alerts", "1",
     "Animal vigilance detected and reported to the operator", "Recorded footage", "Recorded field video", "Offline field data", "Usable frames"),
    ("pueyo2025cinewild", "Filming a focal animal", "MPC", "1",
     "Costs for distance zones, animal field of view and smooth, low-noise motion", "No", "Single slow or static animal (scripted)", "Sim. + lab", "Framing, zoom"),
    ("schultz2025", "Population counts", "Fixed flight patterns", "1",
     "Not modelled", "No", "Random and correlated random walks, stationary", "Sim. (agent-based)", "Count error"),
]

THIS_WORK = ("This work", "Monitoring a focal animal (viewpoint control)", "Learned (DQN, PPO, SAC; MAPPO)", "1--3, heterogeneous",
             "Literature-calibrated disturbance model in the reward", "Yes (avoidance, flight)", "Four movement priors fitted to GPS (held-out validated); GPS replay of three species", "Sim.", "GSD")

YES, PARTIAL, NO, NOT_APPLICABLE = "yes", "partial", "no", "na"
SYMBOLS = {
    YES: (r"$\checkmark$", "✓"),
    PARTIAL: (r"($\checkmark$)", "(✓)"),
    NO: (r"$\times$", "✗"),
    NOT_APPLICABLE: ("--", "–"),
}
MAIN_HEADERS = ["Approach", "Learned control", "Multi-drone", "Disturbance in control", "Animals react", "Real or validated movement", "Setting"]
MAIN_LATEX_HEADERS = ["Approach", r"Learned\\control", r"Multi-\\drone", r"Disturbance\\in control", r"Animals\\react", r"Real or\\validated\\movement", "Setting"]
MAIN_WIDTHS = ["5.1cm", "1.3cm", "1.2cm", "1.9cm", "1.3cm", "1.6cm", "1.8cm"]

MAIN_ROWS = [
    ("Radio-tag localisation", ["cliff2018robotic", "Nguyen2019", "chen2023"], NO, NO, (PARTIAL, "a"), PARTIAL, PARTIAL, "Sim. + field"),
    ("Population counts with fixed flight patterns", ["schultz2025"], NO, NO, NO, NO, NO, "Sim."),
    ("Rule-based behaviour video", ["kline2024imageomics", "Kline2025"], NO, NO, NO, PARTIAL, PARTIAL, "Field, offline"),
    ("Vigilance alerts for a human pilot", ["kline2025edge"], NO, NO, (PARTIAL, "b"), PARTIAL, PARTIAL, "Offline"),
    ("Low-disturbance group observation", ["Li2022"], NO, NO, YES, NO, NO, "Sim."),
    ("Decentralised herd coverage", ["Grushchak2024"], NO, YES, (PARTIAL, "c"), NO, NO, "Sim."),
    ("Wildlife filming with MPC", ["pueyo2025cinewild"], NO, NO, YES, NO, NO, "Sim. + lab"),
    ("Human motion capture", ["tallamraju2020"], YES, YES, NO, NOT_APPLICABLE, NOT_APPLICABLE, "Sim. + lab"),
]
MAIN_THIS_WORK = ("This work", [], YES, YES, YES, YES, YES, "Sim.")
FOOTNOTES = {
    "a": (r"Only \cite{chen2023}: a 50~m no-fly region around the animal.", "Only Chen et al. 2024: a 50 m no-fly region around the animal."),
    "b": ("Animal vigilance is detected and reported to the pilot.", "Animal vigilance is detected and reported to the pilot."),
    "c": ("Drone noise is reported as a metric, not used for control.", "Drone noise is reported as a metric, not used for control."),
}
MAIN_CAPTION = r"Comparison with autonomous drone systems for observing animals and the closest learned viewpoint controller (details in Table~\ref{tab:related_work_detailed}). $\checkmark$: yes; ($\checkmark$): partly. --: not applicable. Sim.: simulation."
MAIN_SETUP = (
    r"Disturbance in control: $\checkmark$ the disturbance of the animals enters the control objective; ($\checkmark$) it is handled by a constraint or only measured. "
    r"Animals react: $\checkmark$ the simulated animals respond to the drone; ($\checkmark$) evaluated with real animals, in the field or in recorded footage. "
    r"Real or validated movement: $\checkmark$ movement models fitted to and validated against tracking data; ($\checkmark$) real or recorded animal movement. "
    r"Not applicable marks a human subject."
)


def symbol(value, latex):
    mark, note = value if isinstance(value, tuple) else (value, None)
    text = SYMBOLS[mark][0 if latex else 1]
    if note:
        text += rf"$^{{\mathrm{{{note}}}}}$" if latex else f"^{note}"
    return text


def main_cells(row, latex):
    approach, keys, *marks, setting = row
    if not keys:
        approach_cell = r"\textbf{This work}" if latex else "**This work**"
    elif latex:
        approach_cell = rf"{approach} \citep{{{','.join(keys)}}}"
    else:
        approach_cell = f"{approach} (" + "; ".join(NAMES[k] for k in keys) + ")"
    return [approach_cell, *[symbol(m, latex) for m in marks], setting]


def latex_main_table():
    lines = [
        MAIN_SETUP,
        "",
        r"\begin{table*}[!ht]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\renewcommand{\arraystretch}{1.2}",
        rf"\caption{{{MAIN_CAPTION}}}",
        r"\label{tab:related_work}",
        r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{" + MAIN_WIDTHS[0] + "}" + "".join(rf">{{\centering\arraybackslash}}p{{{w}}}" for w in MAIN_WIDTHS[1:-1]) + rf">{{\raggedright\arraybackslash}}p{{{MAIN_WIDTHS[-1]}}}" + "@{}}",
        r"\hline \hline",
        " & ".join(rf"\textbf{{\shortstack{{{h}}}}}" for h in MAIN_LATEX_HEADERS) + r" \\",
        r"\midrule",
    ]
    lines += [" & ".join(main_cells(row, True)) + r" \\" for row in MAIN_ROWS]
    lines += [r"\midrule", " & ".join(main_cells(MAIN_THIS_WORK, True)) + r" \\", r"\hline \hline", r"\end{tabular}"]
    lines += [r"\par\smallskip", r"\begin{minipage}{\linewidth}\scriptsize " + " ".join(rf"$^{{\mathrm{{{k}}}}}${v[0]}" for k, v in FOOTNOTES.items()) + r"\end{minipage}", r"\end{table*}"]
    return "\n".join(lines)


def markdown_main_table():
    lines = ["| " + " | ".join(MAIN_HEADERS) + " |", "|" + "---|" * len(MAIN_HEADERS)]
    lines += ["| " + " | ".join(main_cells(row, False)) + " |" for row in [*MAIN_ROWS, MAIN_THIS_WORK]]
    lines += ["", *[f"{k}: {v[1]}" for k, v in FOOTNOTES.items()]]
    return "\n".join(lines)


CAPTION = r"Detailed comparison with autonomous drone systems for observing animals and the closest learned viewpoint controller. Sim.: simulation. --: not reported."
SETUP = (
    r"Disturbance handling: how the method accounts for its effect on the animals. "
    r"Animal response: whether the animals in the evaluation react to the drone (``Real animals'' and ``Recorded footage'' indicate field data rather than a modelled response). "
    r"Animal movement: how the animals move in the evaluation."
)


def cells(row, latex):
    key, *rest = row
    if key == "This work":
        study = r"\textbf{This work}" if latex else "**This work**"
        rest = [rf"\textbf{{{c}}}" if latex else c for c in rest]
    else:
        study = rf"\cite{{{key}}}" if latex else NAMES[key]
    if not latex:
        rest = [c.replace("--", "–") for c in rest]
    return [study, *rest]


def latex_table():
    lines = [
        SETUP,
        "",
        r"\begin{table*}[!ht]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.5pt}",
        r"\renewcommand{\arraystretch}{1.15}",
        rf"\caption{{{CAPTION}}}",
        r"\label{tab:related_work_detailed}",
        r"\begin{tabular}{@{}" + "".join(rf">{{\raggedright\arraybackslash}}p{{{w}}}" for w in WIDTHS) + "@{}}",
        r"\hline \hline",
        " & ".join(rf"\textbf{{{h}}}" for h in HEADERS) + r" \\",
        r"\midrule",
    ]
    lines += [" & ".join(cells(row, True)) + r" \\" for row in ROWS]
    lines += [r"\midrule", " & ".join(cells(THIS_WORK, True)) + r" \\", r"\hline \hline", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines)


def markdown_table():
    lines = ["| " + " | ".join(HEADERS) + " |", "|" + "---|" * len(HEADERS)]
    lines += ["| " + " | ".join(cells(row, False)) + " |" for row in [*ROWS, THIS_WORK]]
    return "\n".join(lines)


def main(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "related_work_table_main.tex").write_text(latex_main_table() + "\n")
    (out_dir / "related_work_table_main.md").write_text(markdown_main_table() + "\n")
    (out_dir / "related_work_table_supplementary.tex").write_text(latex_table() + "\n")
    (out_dir / "related_work_table_supplementary.md").write_text(markdown_table() + "\n")
    print(f"Wrote related_work_table_{{main,supplementary}}.{{tex,md}} to {out_dir}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="table/related_work")
    args = parser.parse_args()

    main(args)
