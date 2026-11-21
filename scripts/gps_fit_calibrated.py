import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit
from scipy import ndimage
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold

from .gps_fit import compute_step_turn, compute_tortuosity, fit_CRW, fit_EE, fit_ttl_trigger, circular_scale, wrap_pi
from .gps_holdout import load_tracks, label_states

MODELS = {"CRW": 0, "EE": 1, "POI": 2, "LPOI": 3}
CRW_KEYS = ["persistence", "turn_sigma", "target_speed", "speed_sigma", "speed_smooth", "bias_gain"]
VERSIONS = {
    "V1": ["speed", "turn", "tortuosity", "revisitation"],
    "V2": ["speed", "turn", "tortuosity", "revisitation", "displacement", "speed_acf"],
    "V3": ["log_speed", "turn", "straightness", "revisitation", "displacement", "speed_acf"],
}
OBJECTIVE = sorted(set(sum(VERSIONS.values(), [])))
STATE_METRICS = ["speed", "log_speed", "turn", "tortuosity", "straightness"]
QUANTILES = (np.arange(1000) + 0.5) / 1000
DISPLACEMENT_LAG = 10
TURN_BINS = 72


@njit(cache=True)
def nearest_order(pois, x, y):
    d = np.sqrt((pois[:, 0] - x) ** 2 + (pois[:, 1] - y) ** 2)
    return np.argsort(d)[:min(10, len(pois))]


@njit(cache=True)
def simulate(model, explore, exploit, time_to_leave, p_encounter, arrive_dist, epsilon, learning_rate, pois, n_tracks, n_steps, dt, seed, x0, y0):
    np.random.seed(seed)
    xs = np.empty((n_tracks, n_steps + 1), dtype=np.float32)
    ys = np.empty((n_tracks, n_steps + 1), dtype=np.float32)
    states = np.zeros((n_tracks, n_steps + 1), dtype=np.int8)
    n_pois = pois.shape[0]
    for track in range(n_tracks):
        x, y, hx, hy, speed = x0, y0, 1.0, 0.0, 0.0
        state, timer, target, reward = 0, 0.0, -1, 0.0
        values = np.zeros(max(n_pois, 1))
        xs[track, 0], ys[track, 0] = x, y
        for step in range(n_steps):
            bx, by, biased = 0.0, 0.0, False
            if model == 1:
                if np.random.random() < p_encounter:
                    state, timer = 1, 0.0
                elif state == 1:
                    timer += dt
                    if timer > time_to_leave:
                        state = 0
            elif model == 2 and n_pois > 0:
                if state == 0:
                    if target < 0:
                        order = nearest_order(pois, x, y)
                        target = order[np.random.randint(len(order))]
                    bx, by = pois[target, 0] - x, pois[target, 1] - y
                    biased = True
                    if np.sqrt(bx * bx + by * by) < arrive_dist:
                        target, state, timer = -1, 1, 0.0
                else:
                    timer += dt
                    if timer > time_to_leave:
                        state = 0
            elif model == 3 and n_pois > 0:
                encounter = False
                for p in range(n_pois):
                    if (pois[p, 0] - x) ** 2 + (pois[p, 1] - y) ** 2 <= arrive_dist * arrive_dist:
                        encounter = True
                        break
                if state == 0:
                    if target < 0:
                        order = nearest_order(pois, x, y)
                        if np.random.random() < epsilon:
                            target = order[np.random.randint(len(order))]
                        else:
                            best = 0
                            for i in range(1, len(order)):
                                if values[order[i]] > values[order[best]]:
                                    best = i
                            target = order[best]
                    bx, by = pois[target, 0] - x, pois[target, 1] - y
                    biased = True
                    if np.sqrt(bx * bx + by * by) < arrive_dist:
                        state, timer, reward = 1, 0.0, 0.0
                else:
                    timer += dt
                    if encounter:
                        reward += 1.0
                    if timer > time_to_leave:
                        values[target] += learning_rate * (reward - values[target])
                        state, timer, target, reward = 0, 0.0, -1, 0.0
            cfg = explore if state == 0 else exploit
            nx = np.random.normal(0.0, cfg[1])
            ny = np.random.normal(0.0, cfg[1])
            np.random.normal(0.0, cfg[1])
            vx, vy = cfg[0] * hx + nx, cfg[0] * hy + ny
            if biased and state == 0:
                norm = np.sqrt(bx * bx + by * by)
                if norm > 1e-12:
                    vx += cfg[5] * bx / norm
                    vy += cfg[5] * by / norm
            norm = np.sqrt(vx * vx + vy * vy)
            if norm > 1e-12:
                hx, hy = vx / norm, vy / norm
            speed = (1.0 - cfg[4]) * speed + cfg[4] * cfg[2] + np.random.normal(0.0, cfg[3])
            x += hx * speed * dt
            y += hy * speed * dt
            xs[track, step + 1], ys[track, step + 1], states[track, step + 1] = x, y, state
    return xs, ys, states


def gps_sample(xs, ys, states, dts, dt_sim, seed):
    rng = np.random.default_rng(seed)
    max_t = (xs.shape[1] - 1) * dt_sim
    tracks = []
    for track in range(xs.shape[0]):
        n = int(max_t / dts.mean() * 1.5) + 100
        times = np.cumsum(np.r_[0.0, rng.choice(dts, size=n)])
        times = times[times <= max_t]
        idx = np.clip(np.round(times / dt_sim).astype(int), 0, xs.shape[1] - 1)
        tracks.append((times, xs[track, idx].astype(float), ys[track, idx].astype(float), states[track, idx]))
    return tracks


def track_features(t, x, y, state):
    dx, dy, dt = np.diff(x), np.diff(y), np.diff(t)
    step = np.hypot(dx, dy)
    speed = np.where(dt > 0, step / np.where(dt > 0, dt, 1.0), np.nan)
    heading = np.arctan2(dy, dx)
    turn = wrap_pi(heading[1:] - heading[:-1])
    n = len(x)
    path = np.full(n, np.nan)
    net = np.full(n, np.nan)
    if n > 6:
        csum = np.r_[0.0, np.cumsum(step)]
        i = np.arange(3, n - 3)
        path[i] = csum[i + 3] - csum[i - 3]
        net[i] = np.hypot(x[i + 3] - x[i - 3], y[i + 3] - y[i - 3])
    with np.errstate(divide="ignore", invalid="ignore"):
        tortuosity = path / net
        straightness = net / path
    tortuosity[~np.isfinite(tortuosity)] = np.nan
    straightness[~np.isfinite(straightness)] = np.nan
    displacement = np.hypot(x[DISPLACEMENT_LAG:] - x[:-DISPLACEMENT_LAG], y[DISPLACEMENT_LAG:] - y[:-DISPLACEMENT_LAG]) if n > DISPLACEMENT_LAG else np.empty(0)
    return {
        "state": state[:-1],
        "speed": speed,
        "log_speed": np.log10(speed + 1e-2),
        "turn": np.r_[turn, np.nan],
        "tortuosity": tortuosity[:-1],
        "straightness": straightness[:-1],
        "displacement": np.log10(displacement + 1.0),
        "acf_pairs": np.c_[speed[:-1], speed[1:]] if n > 2 else np.empty((0, 2)),
    }


def frame_tracks(df):
    for _, part in df.sort_values(["segment", "t"]).groupby("segment", sort=False):
        state = part["state"].map({"explore": 0, "exploit": 1}).fillna(-1).to_numpy() if "state" in part else np.zeros(len(part))
        yield part["t"].to_numpy(float), part["x"].to_numpy(float), part["y"].to_numpy(float), state


def pooled_features(tracks):
    parts = [track_features(*track) for track in tracks]
    pooled = {key: np.concatenate([p[key] for p in parts]) for key in parts[0] if key != "acf_pairs"}
    pooled["acf_pairs"] = np.concatenate([p["acf_pairs"] for p in parts])
    return pooled


def revisit_fraction(tracks, pois, radius, min_return_time=30.0):
    total = repeat = 0
    if len(pois) == 0:
        return 0.0
    for t, x, y, _ in tracks:
        d2 = (x[:, None] - pois[None, :, 0]) ** 2 + (y[:, None] - pois[None, :, 1]) ** 2
        pid = d2.argmin(axis=1)
        pid[d2[np.arange(len(x)), pid] > radius * radius] = -1
        entry = (pid != -1) & np.r_[True, pid[1:] != pid[:-1]]
        last = {}
        for p, tt in zip(pid[entry], t[entry]):
            total += 1
            if p in last and tt - last[p] >= min_return_time:
                repeat += 1
            last[p] = tt
    return repeat / total if total else 0.0


def speed_acf(pairs):
    pairs = pairs[np.isfinite(pairs).all(axis=1)]
    if len(pairs) < 3 or pairs[:, 0].std() == 0 or pairs[:, 1].std() == 0:
        return 0.0
    return float(np.corrcoef(pairs[:, 0], pairs[:, 1])[0, 1])


def finite(values):
    values = np.asarray(values, dtype=float)
    return values[np.isfinite(values)]


def circular_w1(p, q):
    s = np.cumsum(p - q)
    return 2.0 * np.pi / TURN_BINS * np.abs(s - np.median(s)).sum()


def turn_histogram(values):
    h, _ = np.histogram(wrap_pi(values), bins=TURN_BINS, range=(-np.pi, np.pi))
    return h / max(h.sum(), 1)


class Reference:
    def __init__(self, features, pois, radius, use_states):
        self.use_states = use_states
        self.pois = pois
        self.radius = radius
        self.scales = {}
        for metric in STATE_METRICS + ["displacement"]:
            values = finite(features[metric])
            if metric == "turn":
                self.scales[metric] = circular_scale(values)
            else:
                sd = values.std(ddof=1) if len(values) > 1 else 1.0
                self.scales[metric] = sd if sd > 1e-8 else 1.0
        self.groups = {}
        for metric in STATE_METRICS:
            for state in self.state_keys():
                values = finite(features[metric][self.state_mask(features, state)])
                if len(values) == 0:
                    continue
                self.groups[(metric, state)] = turn_histogram(values) if metric == "turn" else np.quantile(values, QUANTILES)
        self.displacement = np.quantile(finite(features["displacement"]), QUANTILES)
        self.acf = speed_acf(features["acf_pairs"])

    def state_keys(self):
        return [0, 1] if self.use_states else [None]

    @staticmethod
    def state_mask(features, state):
        return np.ones(len(features["state"]), dtype=bool) if state is None else features["state"] == state

    def score(self, features, revisit_sim, revisit_real):
        scores = {}
        for metric in STATE_METRICS:
            dists = []
            for state in self.state_keys():
                if (metric, state) not in self.groups:
                    continue
                values = finite(features[metric][self.state_mask(features, state)])
                if len(values) == 0:
                    continue
                if metric == "turn":
                    dists.append(circular_w1(self.groups[(metric, state)], turn_histogram(values)) / self.scales[metric])
                else:
                    dists.append(np.abs(np.quantile(values, QUANTILES) - self.groups[(metric, state)]).mean() / self.scales[metric])
            scores[metric] = float(np.mean(dists)) if dists else np.nan
        scores["displacement"] = float(np.abs(np.quantile(finite(features["displacement"]), QUANTILES) - self.displacement).mean() / self.scales["displacement"])
        scores["speed_acf"] = abs(speed_acf(features["acf_pairs"]) - self.acf)
        scores["revisitation"] = abs(revisit_sim - revisit_real)
        return scores


def grid_pois(df, eps, min_samples):
    pts = df.loc[df["state"] == "exploit", ["x", "y"]].dropna().to_numpy(float)
    if len(pts) == 0:
        return np.empty((0, 2))
    origin = pts.min(axis=0)
    cells = np.floor((pts - origin) / eps).astype(np.int64)
    shape = cells.max(axis=0) + 1
    counts = np.zeros(shape, dtype=np.int64)
    np.add.at(counts, (cells[:, 0], cells[:, 1]), 1)
    labels, n = ndimage.label(counts >= min_samples)
    if n == 0:
        return pts.mean(axis=0)[None, :]
    point_labels = labels[cells[:, 0], cells[:, 1]]
    keep = point_labels > 0
    sums = np.zeros((n + 1, 2))
    np.add.at(sums, point_labels[keep], pts[keep])
    sizes = np.bincount(point_labels[keep], minlength=n + 1)
    return sums[1:] / sizes[1:, None]


def crw_vector(cfg, bias_gain=0.0):
    return np.array([cfg.persistence, cfg.turn_sigma, cfg.target_speed, cfg.speed_sigma, cfg.speed_smooth, bias_gain], dtype=float)


def original_params(train, args):
    crw = fit_CRW(train, dt_sim=args.dt_sim)
    ee_cfg, ttl, _ = fit_EE(train, random_state=args.random_state, dt_sim=args.dt_sim)
    explore, exploit = crw_vector(ee_cfg.explore_cfg), crw_vector(ee_cfg.exploit_cfg)
    p_encounter = 1.0 - np.exp(-ttl["lambda_enter"] * args.dt_sim)
    poi_explore = explore.copy()
    poi_explore[5] = args.poi_bias_gain
    base = dict(time_to_leave=ee_cfg.time_to_leave, p_encounter=0.0, arrive_dist=args.poi_arrive_dist, epsilon=0.2, learning_rate=0.3)
    return {
        "CRW": dict(base, explore=crw_vector(crw), exploit=crw_vector(crw)),
        "EE": dict(base, explore=explore, exploit=exploit, p_encounter=p_encounter),
        "POI": dict(base, explore=poi_explore, exploit=exploit),
        "LPOI": dict(base, explore=poi_explore, exploit=exploit),
    }


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def crw_free(model):
    return 6 if model in ("POI", "LPOI") else 5


def pack(model, params):
    def crw(v, n):
        return [np.log(max(v[0], 1e-4)), np.log(max(v[1], 1e-4)), np.log(max(v[2], 1e-3)), np.log(max(v[3], 1e-4)), logit(v[4])] + ([np.log(max(v[5], 1e-4))] if n == 6 else [])
    vec = crw(params["explore"], crw_free(model))
    if model == "CRW":
        return np.array(vec)
    vec += crw(params["exploit"], 5) + [np.log(max(params["time_to_leave"], 1e-2))]
    if model == "EE":
        vec += [logit(params["p_encounter"])]
    else:
        vec += [np.log(params["arrive_dist"])]
    if model == "LPOI":
        vec += [logit(params["epsilon"]), logit(params["learning_rate"])]
    return np.array(vec)


def unpack(model, vec, template):
    def crw(z, n):
        return np.array([np.exp(z[0]), np.exp(z[1]), np.exp(z[2]), np.exp(z[3]), sigmoid(z[4]), np.exp(z[5]) if n == 6 else 0.0])
    params = dict(template)
    n = crw_free(model)
    params["explore"] = crw(vec[:n], n)
    if model == "CRW":
        params["exploit"] = params["explore"]
        return params
    params["exploit"] = crw(vec[n:n + 5], 5)
    params["time_to_leave"] = float(np.exp(vec[n + 5]))
    if model == "EE":
        params["p_encounter"] = float(sigmoid(vec[n + 6]))
    else:
        params["arrive_dist"] = float(np.exp(vec[n + 6]))
    if model == "LPOI":
        params["epsilon"], params["learning_rate"] = float(sigmoid(vec[n + 7])), float(sigmoid(vec[n + 8]))
    return params


def simulate_tracks(model, params, pois, n_tracks, n_steps, dts, args, x0, y0, seed):
    xs, ys, states = simulate(
        MODELS[model], np.asarray(params["explore"], float), np.asarray(params["exploit"], float),
        float(params["time_to_leave"]), float(params["p_encounter"]), float(params["arrive_dist"]),
        float(params["epsilon"]), float(params["learning_rate"]), np.asarray(pois, float).reshape(-1, 2),
        n_tracks, n_steps, args.dt_sim, seed, x0, y0,
    )
    return gps_sample(xs, ys, states, dts, args.dt_sim, seed)


def evaluate_tracks(tracks, reference, pois, radius, revisit_real):
    features = pooled_features(tracks)
    return reference.score(features, revisit_fraction(tracks, pois, radius), revisit_real)


def objective_value(scores):
    values = [scores[m] for m in OBJECTIVE]
    if not all(np.isfinite(values)):
        return 1e3
    return float(np.mean(values))


def calibrate(model, start, pois, train_ctx, args):
    def objective(vec):
        params = unpack(model, vec, start)
        if max(abs(params["explore"][2]), abs(params["exploit"][2])) > 200:
            return 1e3
        tracks = simulate_tracks(model, params, pois, args.obj_tracks, args.obj_steps, train_ctx["dts"], args, train_ctx["x0"], train_ctx["y0"], args.random_state + 7)
        return objective_value(evaluate_tracks(tracks, train_ctx["ref"][model], pois, args.poi_arrive_dist, train_ctx["revisit"]))
    x0 = pack(model, start)
    best = minimize(objective, x0, method="Nelder-Mead", options={"maxfev": args.maxfev * len(x0), "xatol": 1e-3, "fatol": 1e-4, "adaptive": True})
    return unpack(model, best.x, start), float(objective(x0)), float(best.fun)


def context(df, pois, args, use_states_for):
    tracks = list(frame_tracks(df))
    features = pooled_features(tracks)
    refs = {model: Reference(features, pois, args.poi_arrive_dist, use_states=use_states_for(model)) for model in list(MODELS) + ["Null", "Floor"]}
    dts = df["dt"].dropna().to_numpy()
    return {"tracks": tracks, "ref": refs, "dts": dts[dts > 0], "revisit": revisit_fraction(tracks, pois, args.poi_arrive_dist)}


def evaluate_fold(train, test, args):
    from .gps_holdout import null_walk
    train, test = label_states(train, test, random_state=args.random_state)
    pois = grid_pois(train, args.poi_eps, args.poi_min_samples)
    use_states = lambda model: model != "CRW"
    train_ctx = context(train, pois, args, use_states)
    train_ctx["x0"], train_ctx["y0"] = float(train["x"].mean()), float(train["y"].mean())
    test_ctx = context(test, pois, args, use_states)
    starts = original_params(train, args)
    rows, fitted = [], {}
    for model in MODELS:
        improved, obj_start, obj_end = calibrate(model, starts[model], pois, train_ctx, args)
        fitted[model] = {"original": starts[model], "improved": improved, "train_objective": [obj_start, obj_end]}
        for fit, params in [("original", starts[model]), ("improved", improved)]:
            tracks = simulate_tracks(model, params, pois, args.n_seeds, args.n_steps, test_ctx["dts"], args, train_ctx["x0"], train_ctx["y0"], 42)
            rows.append({"model": model, "fit": fit, **evaluate_tracks(tracks, test_ctx["ref"][model], pois, args.poi_arrive_dist, test_ctx["revisit"])})
        print(f"  {model}: train objective {obj_start:.3f} -> {obj_end:.3f}", flush=True)
    walk = null_walk(train, test, args.n_seeds, args.n_steps * args.dt_sim, args.random_state)
    rows.append({"model": "Null", "fit": "reference", **evaluate_tracks(list(frame_tracks(walk)), test_ctx["ref"]["Null"], pois, args.poi_arrive_dist, test_ctx["revisit"])})
    rows.append({"model": "Floor", "fit": "reference", **evaluate_tracks(train_ctx["tracks"], test_ctx["ref"]["Floor"], pois, args.poi_arrive_dist, test_ctx["revisit"])})
    return rows, fitted, len(pois)


def to_builtin(obj):
    if isinstance(obj, dict):
        return {k: to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (np.ndarray, list, tuple)):
        return [to_builtin(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


def main(args):
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    df, group_col = load_tracks(args.manifest)
    groups = df["group"].to_numpy()
    rows, params = [], {}
    for fold, (train_idx, test_idx) in enumerate(GroupKFold(n_splits=args.folds).split(df, groups=groups)):
        train, test = df.iloc[train_idx], df.iloc[test_idx]
        print(f"fold {fold}: train {train['group'].nunique()} / test {test['group'].nunique()} {group_col}", flush=True)
        fold_rows, fitted, n_pois = evaluate_fold(train, test, args)
        rows += [{"fold": fold, "n_pois": n_pois, **row} for row in fold_rows]
        params[fold] = fitted
    scores = pd.DataFrame(rows)
    for version, metrics in VERSIONS.items():
        scores[version] = scores[metrics].mean(axis=1)
    scores.to_csv(out_dir / "calibrated_scores.csv", index=False)
    (out_dir / "calibrated_params.json").write_text(json.dumps(to_builtin(params), indent=1))
    summary = scores.groupby(["model", "fit"], sort=False)[list(VERSIONS) + OBJECTIVE].mean().round(3)
    print(summary.to_string())


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--n_steps", type=int, default=50_000)
    parser.add_argument("--n_seeds", type=int, default=20)
    parser.add_argument("--obj_steps", type=int, default=30_000)
    parser.add_argument("--obj_tracks", type=int, default=10)
    parser.add_argument("--maxfev", type=int, default=60)
    parser.add_argument("--dt_sim", type=float, default=0.1)
    parser.add_argument("--random_state", type=int, default=0)
    parser.add_argument("--poi_bias_gain", type=float, default=0.2)
    parser.add_argument("--poi_arrive_dist", type=float, default=10.0)
    parser.add_argument("--poi_eps", type=float, default=25.0)
    parser.add_argument("--poi_min_samples", type=int, default=20)
    args = parser.parse_args()

    main(args)
