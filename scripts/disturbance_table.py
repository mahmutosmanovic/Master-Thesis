import argparse
from pathlib import Path

import numpy as np
from box import Box

from environment.disturbance import disturbance_gain

CONFIG = Box(XY_scale=80.0, Z_scale=60.0, w_angle=1.0, w_heading=1.0, w_axis=0.2)
THRESHOLDS = {"avoid": 0.50, "flee": 0.70}
SCALE_RANGE = (16.0 / 80.0, 128.0 / 80.0)


def horizontal_range(altitude, threshold):
    distances = np.arange(0.0, 400.0, 0.25)
    inside = [r for r in distances if disturbance_gain(np.array([r, 0.0, altitude]), np.array([-1.0, 0.0, 0.0]), np.zeros(3), CONFIG) > threshold]
    return max(inside) if inside else 0.0


def overhead_range(threshold):
    altitudes = np.arange(1.0, 300.0, 0.25)
    inside = [z for z in altitudes if disturbance_gain(np.array([0.0, 0.0, z]), np.array([0.0, 0.0, -1.0]), np.zeros(3), CONFIG) > threshold]
    return max(inside) if inside else 0.0


def response_distances():
    values = {f"{state}_{z}": horizontal_range(z, t) for state, t in THRESHOLDS.items() for z in (10, 20, 30, 60)}
    values.update({f"{state}_overhead": overhead_range(t) for state, t in THRESHOLDS.items()})
    low, high = SCALE_RANGE
    values.update({f"{state}_equivalent": (t ** high, t ** low) for state, t in THRESHOLDS.items()})
    return values


def retrained(values, latex):
    return f"Retrained at {values}" + (" (Table~\\ref{tab:weight_sensitivity})" if latex else "")


def rows(v, latex):
    def cite(*keys):
        if latex:
            return rf"\citep{{{','.join(keys)}}}"
        return "(" + "; ".join(NAMES[key] for key in keys) + ")"
    pm = r"$\pm$" if latex else "±"
    tau = r"$\tau$" if latex else "τ"
    def m(x):
        return f"{x:.0f}~m" if latex else f"{x:.0f} m"
    dash = "--" if latex else "–"
    deg = "$^\\circ$" if latex else "°"
    return [
        ("Distance", "Horizontal scale $S_{xy}$" if latex else "Horizontal scale S_xy", m(80), "Calibrated",
         f"Approach at 10/20/30 m above ground: avoidance at {v['avoid_10']:.0f}/{v['avoid_20']:.0f}/{v['avoid_30']:.0f} m and fleeing at {v['flee_10']:.0f}/{v['flee_20']:.0f}/{v['flee_30']:.0f} m horizontally. Field: responses at 66.8 {pm} 60.0 m, most species within 100 m, for approaches at 10{dash}30 m {cite('bennitt2019')}.",
         f"Scale sweep, 16{dash}128 m" + (" (Fig.~\\ref{fig:scale_sweep_heatmap})" if latex else "")),
        ("", "Vertical scale $S_z$" if latex else "Vertical scale S_z", m(60), "Calibrated",
         f"Descent over the animal: avoidance below {v['avoid_overhead']:.0f} m, fleeing below {v['flee_overhead']:.0f} m; at 60 m above ground, avoidance only within {v['avoid_60']:.0f} m. Field: most species responded below 60 m, zebra became vigilant above 100 m, several species moved away at 50{dash}60 m {cite('bennitt2019')}.",
         f"Scale sweep, 12{dash}96 m" + (" (Fig.~\\ref{fig:scale_sweep_heatmap})" if latex else "")),
        ("Response", (r"Avoidance and flee thresholds $\tau_{\mathrm{avoid}}$, $\tau_{\mathrm{flee}}$" if latex else "Avoidance and flee thresholds τ_avoid, τ_flee"), "0.50, 0.70", "Calibrated",
         (f"Set with the distance scales to reproduce the response distances above. Scaling both distance scales by $k$ is equivalent to {tau}$\\to${tau}$^k$, so the scale sweep also covers thresholds of {v['avoid_equivalent'][0]:.2f}{dash}{v['avoid_equivalent'][1]:.2f} (avoidance) and {v['flee_equivalent'][0]:.2f}{dash}{v['flee_equivalent'][1]:.2f} (fleeing)." if latex else
          f"Set with the distance scales to reproduce the response distances above. Scaling both distance scales by k is equivalent to τ → τ^k, so the scale sweep also covers thresholds of {v['avoid_equivalent'][0]:.2f}–{v['avoid_equivalent'][1]:.2f} (avoidance) and {v['flee_equivalent'][0]:.2f}–{v['flee_equivalent'][1]:.2f} (fleeing)."),
         "Scale sweep" + (" (Fig.~\\ref{fig:scale_sweep_heatmap})" if latex else "")),
        ("", (r"Avoidance blend $\eta$" if latex else "Avoidance blend η"), "0.5", "Chosen", "Avoiding animals move halfway between their heading and the escape direction.", "Not varied"),
        ("", "Flee speed", ("12~m\\,s$^{-1}$" if latex else "12 m/s"), "Chosen", "Maximum speed of the synthetic animals.", "Not varied"),
        ("Geometry", (r"Vertical-angle weight $w_{\angle}$" if latex else "Vertical-angle weight w_∠"), "1.0", "Literature-motivated",
         f"Highest for drones overhead (vertical angle 60{dash}120{deg}); elephant and giraffe appeared more sensitive to vertical approaches {cite('bennitt2019')}, and birds reacted most to vertical approaches {cite('Vas2015')}.",
         retrained("0 and 2.0", latex)),
        ("", (r"Heading weight $w_{\mathrm{head}}$" if latex else "Heading weight w_head"), "1.0", "Literature-motivated",
         f"Highest when the drone flies towards the animal; target-oriented flights provoke stronger responses than survey patterns {cite('mulero2017')}, and birds fled earlier or more often from direct than tangential approaches {cite('moller2014', 'blackwell2019')}.", retrained("0 and 2.0", latex)),
        ("", (r"Axis weight $w_{\mathrm{axis}}$" if latex else "Axis weight w_axis"), "0.2", "Chosen (partial support)",
         f"Highest ahead of or behind the animal's direction of travel, penalising target-oriented positioning {cite('mulero2017')}; positions on the line of travel can steer movement {cite('grandin1989', 'hahn2017')}. No study has tested drone position relative to the direction of travel, hence the low weight.", retrained("0 and 1.0", latex)),
        ("Drones", (r"Drone multiplier $m_d$" if latex else "Drone multiplier m_d"), "1.0, 1.1, 1.2", "Chosen",
         f"Mild increase with size and speed (D1{dash}D3) in the MAPPO experiments; the single-agent experiments use 1.0. No clear drone-type effect in the field {cite('bennitt2019')}.",
         "Not varied"),
        ("Reward", (r"Trade-off $\alpha$" if latex else "Trade-off α"), "0.55", "Chosen", "Weight of the disturbance penalty relative to the distance reward, chosen on the Pareto front of monitoring reward and disturbance.", "Pareto sweep" + (" (Fig.~\\ref{fig:pareto})" if latex else " over α")),
    ]


NAMES = {
    "bennitt2019": "Bennitt et al. 2019",
    "Vas2015": "Vas et al. 2015",
    "moller2014": "Møller & Tryjanowski 2014",
    "blackwell2019": "Blackwell et al. 2019",
    "grandin1989": "Grandin 1989",
    "hahn2017": "Hahn et al. 2017",
    "mulero2017": "Mulero-Pázmány et al. 2017",
}

CAPTION = r"Parameters of the disturbance model, their values and how each value was set."
SETUP = (
    r"Calibrated values reproduce the field responses of \citet{bennitt2019} without a formal fit; the response distances in the Evidence column are computed from the model. "
    r"Literature-motivated terms take their form from reported findings, while their weights are chosen. Chosen values are modelling choices without direct empirical calibration."
)


def latex_table(v):
    lines = [
        SETUP,
        "",
        r"\begin{table*}[!ht]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\renewcommand{\arraystretch}{1.15}",
        rf"\caption{{{CAPTION}}}",
        r"\label{tab:disturbance_parameters}",
        r"\begin{tabular}{@{}" + "".join(rf">{{\raggedright\arraybackslash}}p{{{w}}}" for w in ["1.4cm", "2.3cm", "1.5cm", "1.8cm", "6.6cm", "2.1cm"]) + "@{}}",
        r"\hline \hline",
        r"\textbf{Term} & \textbf{Parameter} & \textbf{Value} & \textbf{Basis} & \textbf{Evidence and role} & \textbf{Sensitivity} \\",
        r"\hline \hline",
    ]
    previous = None
    for component, parameter, value, basis, evidence, sensitivity in rows(v, True):
        if component and previous is not None:
            lines.append(r"\midrule")
        lines.append(" & ".join([component, parameter, value, basis, evidence, sensitivity]) + r" \\")
        previous = component or previous
    lines += [r"\hline \hline", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines)


def markdown_table(v):
    lines = ["| Term | Parameter | Value | Basis | Evidence and role | Sensitivity |", "|---|---|---|---|---|---|"]
    for row in rows(v, False):
        lines.append("| " + " | ".join(row).replace("--", "–") + " |")
    return "\n".join(lines)


def main(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    values = response_distances()
    (out_dir / "disturbance_table.tex").write_text(latex_table(values) + "\n")
    (out_dir / "disturbance_table.md").write_text(markdown_table(values) + "\n")
    print({k: (round(x, 1) if not isinstance(x, tuple) else tuple(round(y, 2) for y in x)) for k, x in values.items()})
    print(f"Wrote disturbance_table.{{tex,md}} to {out_dir}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="table/disturbance_tables")
    args = parser.parse_args()

    main(args)
