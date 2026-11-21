import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from environment.behaviors import CorrelatedRandomWalk, ExploreExploit, PointOfInterest, LearningPointOfInterest
from .gps_fit import (
    load_segments_df,
    compute_step_turn,
    compute_tortuosity,
    fit_CRW,
    fit_EE,
    fit_POI,
    fit_LPOI,
    evaluate_fit_distribution,
    compute_distribution_scores,
    compute_poi_revisitation_score,
    make_random_encounter_factory,
    make_fixed_poi_factory,
)

GROUP_COLUMNS = ["TAG", "file_id", "tag-local-identifier", "individual"]
FEATURES = ["speed", "abs_turn", "tortuosity"]
METRICS = ["speed", "turn", "tortuosity", "revisitation"]


def load_tracks(manifest_path):
    manifest, df = load_segments_df(manifest_path)
    group_col = next(c for c in GROUP_COLUMNS if c in manifest.columns)
    df["group"] = df["segment"].map(dict(zip(manifest["segment"], manifest[group_col].astype(str))))
    df = compute_step_turn(df)
    return compute_tortuosity(df, half_window=3), group_col


def assign_states(df, scaler, km, exploit_cluster, smooth_window):
    df = df.copy()
    features = df[FEATURES].dropna()
    clusters = km.predict(scaler.transform(features))
    df["state"] = pd.Series(index=df.index, dtype="object")
    df.loc[features.index, "state"] = np.where(clusters == exploit_cluster, "exploit", "explore")
    mask = df["state"].notna()
    is_exploit = (df.loc[mask, "state"] == "exploit").astype(float)
    smoothed = is_exploit.groupby(df.loc[mask, "segment"], sort=False).transform(
        lambda s: s.rolling(window=smooth_window, center=True, min_periods=1).median()
    )
    df.loc[mask, "state"] = np.where(smoothed >= 0.5, "exploit", "explore")
    return df


def label_states(train, test, random_state=0, smooth_window=5):
    features = train[FEATURES].dropna()
    scaler = StandardScaler().fit(features)
    km = KMeans(n_clusters=2, random_state=random_state, n_init="auto").fit(scaler.transform(features))
    exploit_cluster = int(features["abs_turn"].groupby(km.labels_).mean().idxmax())
    return (
        assign_states(train, scaler, km, exploit_cluster, smooth_window),
        assign_states(test, scaler, km, exploit_cluster, smooth_window),
    )


def fit_models(train, args):
    crw_cfg = fit_CRW(train, dt_sim=args.dt_sim)
    ee_fit = fit_EE(train, random_state=args.random_state, dt_sim=args.dt_sim)
    ee_cfg, ttl_trigger, _ = ee_fit
    poi_fit = fit_POI(ee_fit, random_state=args.random_state, bias_gain=args.poi_bias_gain, arrive_dist=args.poi_arrive_dist, poi_eps=args.poi_eps, poi_min_samples=args.poi_min_samples)
    poi_cfg, pois, _, _ = poi_fit
    lpoi_cfg, lpois, poi_weights, _ = fit_LPOI(poi_fit, random_state=args.random_state, bias_gain=args.poi_bias_gain, arrive_dist=args.poi_arrive_dist, poi_eps=args.poi_eps, poi_min_samples=args.poi_min_samples)
    lpoi = LearningPointOfInterest(lpoi_cfg)
    lpoi.poi_values = {tuple(map(float, poi)): float(w) for poi, w in zip(lpois, poi_weights)}
    models = {
        "CRW": (CorrelatedRandomWalk(crw_cfg), None),
        "EE": (ExploreExploit(ee_cfg), make_random_encounter_factory(lambda_enter=ttl_trigger["lambda_enter"], dt=args.dt_sim)),
        "POI": (PointOfInterest(poi_cfg), make_fixed_poi_factory(pois=pois, arrive_dist=poi_cfg.arrive_dist)),
        "LPOI": (lpoi, make_fixed_poi_factory(pois=lpois, arrive_dist=lpoi_cfg.arrive_dist)),
    }
    return models, pois


def null_walk(train, test, n_tracks, duration_s, seed):
    rng = np.random.default_rng(seed)
    steps = train[["speed", "state"]].dropna()
    dts = test["dt"].dropna().to_numpy()
    dts = dts[dts > 0]
    frames = []
    for track in range(n_tracks):
        n = max(int(duration_s / dts.mean()), 2)
        dt = rng.choice(dts, size=n)
        rows = steps.iloc[rng.integers(len(steps), size=n)]
        heading = rng.uniform(-np.pi, np.pi, size=n)
        step = rows["speed"].to_numpy() * dt
        x = np.r_[0.0, np.cumsum(step * np.cos(heading))][:-1]
        y = np.r_[0.0, np.cumsum(step * np.sin(heading))][:-1]
        frames.append(pd.DataFrame({
            "segment": track,
            "t": np.r_[0.0, np.cumsum(dt)][:-1],
            "x": x + train["x"].mean(),
            "y": y + train["y"].mean(),
            "state": rows["state"].to_numpy(),
        }))
    walk = compute_step_turn(pd.concat(frames, ignore_index=True))
    return compute_tortuosity(walk, half_window=3)


def score(test, other, pois, args):
    scores = compute_distribution_scores(test, other)
    revisit_kwargs = {"pois": pois, "radius": args.poi_arrive_dist, "min_return_time": 30.0}
    real = compute_poi_revisitation_score(test, **revisit_kwargs)["revisitation_score"]
    scores["revisitation"] = abs(compute_poi_revisitation_score(other, **revisit_kwargs)["revisitation_score"] - real)
    return {metric: scores[metric] for metric in METRICS}


def evaluate_split(train, test, args):
    train, test = label_states(train, test, random_state=args.random_state)
    models, pois = fit_models(train, args)
    x0, y0 = float(train["x"].mean()), float(train["y"].mean())
    rows = []
    for name, (behavior, factory) in models.items():
        observed = test.drop(columns=["state"]) if name == "CRW" or args.global_eval else test
        _, sim = evaluate_fit_distribution(behavior, observed, n_steps=args.n_steps, dt_sim=args.dt_sim, n_seeds=args.n_seeds, resource_map_factory=factory, x0=x0, y0=y0)
        rows.append({"model": name, **score(observed, sim, pois, args)})
    walk = null_walk(train, test, args.n_seeds, args.n_steps * args.dt_sim, args.random_state)
    reference = test.drop(columns=["state"]) if args.global_eval else test
    rows.append({"model": "Null", **score(reference, walk, pois, args)})
    rows.append({"model": "Floor", **score(reference, train, pois, args)})
    return rows


def main(args):
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    df, group_col = load_tracks(args.manifest)
    groups = df["group"].to_numpy()
    rows = []
    if args.in_sample:
        for row in evaluate_split(df, df, args):
            rows.append({"fold": "all", "n_train_groups": len(np.unique(groups)), "n_test_groups": len(np.unique(groups)), **row})
    else:
        splitter = GroupKFold(n_splits=args.folds)
        for fold, (train_idx, test_idx) in enumerate(splitter.split(df, groups=groups)):
            train, test = df.iloc[train_idx], df.iloc[test_idx]
            for row in evaluate_split(train, test, args):
                rows.append({"fold": fold, "n_train_groups": train["group"].nunique(), "n_test_groups": test["group"].nunique(), **row})
            print(f"fold {fold}: train {train['group'].nunique()} / test {test['group'].nunique()} {group_col}", flush=True)
    scores = pd.DataFrame(rows)
    scores["mean"] = scores[METRICS].mean(axis=1)
    name = ("in_sample" if args.in_sample else "holdout") + ("_global" if args.global_eval else "")
    scores.to_csv(out_dir / f"{name}_scores.csv", index=False)
    print(scores.groupby("model", sort=False)[METRICS + ["mean"]].agg(["mean", "std"]).round(3).to_string())


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--in-sample", action="store_true")
    parser.add_argument("--global-eval", action="store_true")
    parser.add_argument("--n_steps", type=int, default=50_000)
    parser.add_argument("--n_seeds", type=int, default=20)
    parser.add_argument("--dt_sim", type=float, default=0.1)
    parser.add_argument("--random_state", type=int, default=0)
    parser.add_argument("--poi_bias_gain", type=float, default=0.2)
    parser.add_argument("--poi_arrive_dist", type=float, default=10.0)
    parser.add_argument("--poi_eps", type=float, default=25.0)
    parser.add_argument("--poi_min_samples", type=int, default=20)
    args = parser.parse_args()

    main(args)
