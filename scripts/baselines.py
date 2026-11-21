import copy

import numpy as np

from environment.disturbance import disturbance_gain, analytic_upper_bound

WORLD_UP = np.array([0.0, 0.0, 1.0])


def expand_drone_specs(config):
    specs = []
    for drone_type in config.drone:
        drone = config.drone[drone_type]
        for _ in range(int(drone.count)):
            specs.append(drone)
    return specs


def camera_basis(view_dir):
    x = np.asarray(view_dir, dtype=np.float64)
    x = x / (np.linalg.norm(x) + 1e-8)
    y = np.cross(WORLD_UP, x)
    y = y / (np.linalg.norm(y) + 1e-8)
    z = np.cross(x, y)
    z = z / (np.linalg.norm(z) + 1e-8)
    return x, y, z


def horizontal_unit(vec):
    flat = np.array([vec[0], vec[1], 0.0])
    return flat / (np.linalg.norm(flat) + 1e-8)


class ObservationBaseline:
    def __init__(self, config, body_length_m=2.5):
        self.config = config
        self.dt = float(config.dt)
        self.specs = expand_drone_specs(config)
        self.drone_count = len(self.specs)
        self.body_length_m = body_length_m
        self.sensor_px = float(config.get("camera", {}).get("sensor_px", 3840))

        space = config.model.space
        self.drone_feats = int(space.drone_features)
        self.other_feats = int(space.get("other_drone_features", 0))
        self.animal_feats = int(space.animal_features)
        self.animal_count = int(config.animal.env.count)
        self.reset()

    def reset(self):
        self.step_count = 0

    def parse(self, obs_d, spec):
        basis = camera_basis(obs_d[:3])
        altitude = float(obs_d[3]) * float(spec.max_altitude)
        start = self.drone_feats + (self.drone_count - 1) * self.other_feats
        rows = obs_d[start:start + self.animal_count * self.animal_feats].reshape(self.animal_count, self.animal_feats)
        visible = rows[(rows[:, 0] > 0.5)]
        return basis, altitude, visible

    def target_rows(self, visible):
        return visible[visible[:, self.animal_feats - 1] > 0.5]

    def relative_position(self, row, basis, spec):
        x, y, z = basis
        v_angle = row[2] * np.deg2rad(float(spec.ver_angle) / 2.0)
        h_angle = row[3] * np.deg2rad(float(spec.hor_angle) / 2.0)
        cam = np.array([1.0, np.tan(h_angle), np.tan(v_angle)])
        cam = cam / np.linalg.norm(cam)
        distance = row[1] * float(spec.view_range)
        return distance * (cam[0] * x + cam[1] * y + cam[2] * z)

    def image_box(self, row, spec):
        distance = max(row[1] * float(spec.view_range), 1e-3)
        ifov = np.deg2rad(float(spec.hor_angle)) / self.sensor_px
        size_px = self.body_length_m / (distance * ifov)
        height_px = self.sensor_px * float(spec.ver_angle) / float(spec.hor_angle)
        u = -row[3]
        w = -row[2]
        half_u = size_px / self.sensor_px
        half_w = size_px / height_px
        return np.array([u - half_u, u + half_u, w - half_w, w + half_w]), size_px

    def velocity_action(self, world_vel, basis, spec, theta_norm=0.0):
        x, y, z = basis
        speed = float(np.linalg.norm(world_vel))
        min_speed = float(spec.min_speed)
        max_speed = float(spec.max_speed)
        if speed < 1e-6:
            return np.array([0.0, 0.0, 0.0, -1.0, theta_norm], dtype=np.float32)
        direction = np.array([world_vel @ x, world_vel @ y, world_vel @ z]) / speed
        speed = float(np.clip(speed, min_speed, max_speed))
        norm_speed = 2.0 * (speed - min_speed) / max(max_speed - min_speed, 1e-8) - 1.0
        return np.array([*direction, norm_speed, theta_norm], dtype=np.float32)

    def centering_theta(self, row, spec):
        h_error_deg = row[3] * float(spec.hor_angle) / 2.0
        return float(np.clip(h_error_deg / float(spec.max_cam_rot), -1.0, 1.0))


class WildWing(ObservationBaseline):
    def __init__(
        self,
        config,
        step_m=5.0,
        search_step_m=10.0,
        decision_interval_s=1.3,
        altitude_m=20.0,
        altitude_tolerance_m=3.0,
        center_band=0.25,
        edge_band=0.75,
        yaw=False,
        body_length_m=2.5,
    ):
        self.yaw = yaw
        self.step_m = step_m
        self.search_step_m = search_step_m
        self.decision_steps = max(int(round(decision_interval_s / float(config.dt))), 1)
        self.altitude_band = (altitude_m - altitude_tolerance_m, altitude_m + altitude_tolerance_m)
        self.center_band = center_band
        self.edge_band = edge_band
        super().__init__(config, body_length_m)

    def reset(self):
        super().reset()
        self.remaining = [np.zeros(3) for _ in range(self.drone_count)]

    def detections(self, visible, spec):
        boxes = []
        sizes = []
        for row in visible:
            box, size_px = self.image_box(row, spec)
            boxes.append(np.clip(box, -1.0, 1.0))
            sizes.append(size_px)
        return np.array(boxes), np.array(sizes)

    def herd_theta(self, visible, spec):
        if len(visible) == 0:
            return 0.0
        return self.centering_theta(visible.mean(axis=0), spec)

    def lateral_move(self, boxes):
        center_u = float(np.mean(0.5 * (boxes[:, 0] + boxes[:, 1])))
        if abs(center_u) > self.center_band:
            return self.step_m * np.sign(center_u)
        return 0.0

    def retreat(self, visible):
        return len(visible) > 0 and float(np.mean(-visible[:, 2])) > self.center_band

    def forward_move(self, boxes, sizes):
        if (boxes[:, 0].min() >= -self.edge_band) or (boxes[:, 1].max() <= self.edge_band):
            return self.step_m
        return -self.step_m

    def vertical_move(self, boxes, altitude):
        center_w = float(np.mean(0.5 * (boxes[:, 2] + boxes[:, 3])))
        if abs(center_w) <= self.center_band:
            return 0.0
        if center_w >= 0.0 and boxes[:, 2].min() >= self.edge_band:
            return -self.step_m
        if center_w <= 0.0 and boxes[:, 3].max() <= self.edge_band:
            return self.step_m
        return 0.0

    def decide(self, basis, altitude, visible, spec):
        forward_h = horizontal_unit(basis[0])
        right_h = -horizontal_unit(basis[1])
        boxes, sizes = self.detections(visible, spec)

        if len(boxes) == 0:
            forward, lateral, vertical = self.search_step_m, 0.0, 0.0
        else:
            lateral = self.lateral_move(boxes)
            forward = self.forward_move(boxes, sizes) if lateral == 0.0 else 0.0
            vertical = self.vertical_move(boxes, altitude)

        if self.yaw and self.retreat(visible):
            forward = -self.step_m

        target_altitude = float(np.clip(altitude + vertical, *self.altitude_band))
        return forward * forward_h + lateral * right_h + (target_altitude - altitude) * WORLD_UP

    def act(self, observations):
        actions = np.zeros((self.drone_count, 5), dtype=np.float32)
        decide = self.step_count % self.decision_steps == 0

        for d, spec in enumerate(self.specs):
            basis, altitude, visible = self.parse(observations[d], spec)
            if decide:
                self.remaining[d] = self.decide(basis, altitude, visible, spec)

            steps_left = self.decision_steps - self.step_count % self.decision_steps
            world_vel = self.remaining[d] / (steps_left * self.dt)
            self.remaining[d] = self.remaining[d] - world_vel * self.dt
            theta = self.herd_theta(visible, spec) if self.yaw else 0.0
            actions[d] = self.velocity_action(world_vel, basis, spec, theta)

        self.step_count += 1
        return actions


class WildWingYaw(WildWing):
    def __init__(self, config, **kwargs):
        super().__init__(config, yaw=True, **kwargs)


class Kline2024(WildWing):
    def __init__(
        self,
        config,
        step_m=5.0,
        search_step_m=10.0,
        decision_interval_s=1.0,
        altitude_range_m=(10.0, 30.0),
        target_box_px=100.0,
        center_band=0.25,
        yaw=False,
        body_length_m=2.5,
    ):
        self.altitude_range = altitude_range_m
        self.target_box_px = target_box_px
        super().__init__(
            config,
            step_m=step_m,
            search_step_m=search_step_m,
            decision_interval_s=decision_interval_s,
            altitude_m=0.5 * (altitude_range_m[0] + altitude_range_m[1]),
            altitude_tolerance_m=0.5 * (altitude_range_m[1] - altitude_range_m[0]),
            center_band=center_band,
            yaw=yaw,
            body_length_m=body_length_m,
        )

    def forward_move(self, boxes, sizes):
        if float(np.mean(sizes)) < self.target_box_px:
            return self.step_m
        return 0.0

    def vertical_move(self, boxes, altitude):
        if altitude < self.altitude_range[0]:
            return self.step_m
        if altitude > self.altitude_range[1]:
            return -self.step_m
        return 0.0


class Kline2024Yaw(Kline2024):
    def __init__(self, config, **kwargs):
        super().__init__(config, yaw=True, **kwargs)


class FixedStandoff(ObservationBaseline):
    def __init__(self, config, altitude_m, horizontal_m=None, gain=0.5, search_theta=0.25, body_length_m=2.5):
        self.altitude_m = altitude_m
        self.horizontal_m = horizontal_m
        self.gain = gain
        self.search_theta = search_theta
        super().__init__(config, body_length_m)

    def target_horizontal(self, basis):
        if self.horizontal_m is not None:
            return self.horizontal_m
        pitch = np.arctan2(-basis[0][2], np.linalg.norm(basis[0][:2]))
        return self.altitude_m / max(np.tan(pitch), 1e-3)

    def act(self, observations):
        actions = np.zeros((self.drone_count, 5), dtype=np.float32)

        for d, spec in enumerate(self.specs):
            basis, altitude, visible = self.parse(observations[d], spec)
            targets = self.target_rows(visible)
            climb = self.gain * (self.altitude_m - altitude) * WORLD_UP

            if len(targets) == 0:
                actions[d] = self.velocity_action(climb, basis, spec, self.search_theta)
                continue

            offsets = np.array([self.relative_position(row, basis, spec) for row in targets])
            offset = offsets.mean(axis=0)
            horizontal = np.array([offset[0], offset[1], 0.0])
            distance = float(np.linalg.norm(horizontal))
            approach = self.gain * (distance - self.target_horizontal(basis)) * horizontal / (distance + 1e-8)
            theta = self.centering_theta(targets.mean(axis=0), spec)
            actions[d] = self.velocity_action(approach + climb, basis, spec, theta)

        self.step_count += 1
        return actions


class Bennitt2019(FixedStandoff):
    def __init__(self, config, altitude_m=60.0, horizontal_m=100.0, **kwargs):
        super().__init__(config, altitude_m=altitude_m, horizontal_m=horizontal_m, **kwargs)


class Duporge2021(FixedStandoff):
    def __init__(self, config, altitude_m=50.0, **kwargs):
        super().__init__(config, altitude_m=altitude_m, horizontal_m=None, **kwargs)


def rotate_horizontal(direction, angle):
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    return np.array([cos_a * direction[0] - sin_a * direction[1], sin_a * direction[0] + cos_a * direction[1], 0.0])


def candidate_velocities(bearing, speeds, vertical_speeds):
    candidates = [np.zeros(3)]
    for angle in np.deg2rad([0, 45, -45, 90, -90, 135, -135, 180]):
        direction = rotate_horizontal(bearing, angle)
        candidates += [speed * direction for speed in speeds]
    for speed in vertical_speeds:
        candidates += [speed * WORLD_UP, -speed * WORLD_UP]
    return candidates


class PlanningBaseline(ObservationBaseline):
    def __init__(self, config, replan_interval_s, speeds, vertical_speeds, body_length_m=2.5):
        self.replan_steps = max(int(round(replan_interval_s / float(config.dt))), 1)
        self.speeds = speeds
        self.vertical_speeds = vertical_speeds
        self.animal_max_speed = float(config.animal.init.max_speed)
        super().__init__(config, body_length_m)

    def reset(self):
        super().reset()
        self.offset = [None for _ in range(self.drone_count)]
        self.animal_vel = [np.zeros(3) for _ in range(self.drone_count)]
        self.plan = [np.zeros(3) for _ in range(self.drone_count)]

    def track_target(self, d, basis, visible, spec):
        targets = self.target_rows(visible)
        if len(targets):
            row = targets[0]
            x, y, z = basis
            self.offset[d] = self.relative_position(row, basis, spec)
            self.animal_vel[d] = self.animal_max_speed * (row[4] * x + row[5] * y + row[6] * z)
            return row
        if self.offset[d] is not None:
            self.offset[d] = self.offset[d] + (self.animal_vel[d] - self.plan[d]) * self.dt
        return None

    def bearing(self, d, basis):
        if self.offset[d] is None:
            return horizontal_unit(basis[0])
        return horizontal_unit(self.offset[d])

    def yaw_command(self, d, row, basis, spec):
        if row is not None:
            return self.centering_theta(row, spec)
        if self.offset[d] is None:
            return 0.25
        heading = horizontal_unit(basis[0])
        target = horizontal_unit(self.offset[d])
        angle = np.degrees(np.arctan2(heading[0] * target[1] - heading[1] * target[0], heading @ target))
        return float(np.clip(angle / float(spec.max_cam_rot), -1.0, 1.0))


class MPCObservation(PlanningBaseline):
    def __init__(
        self,
        config,
        replan_interval_s=0.5,
        horizon_s=5.0,
        node_interval_s=0.5,
        speeds=(4.0, 12.0, 25.0),
        vertical_speeds=(4.0, 12.0),
        lost_penalty=1.0,
        body_length_m=2.5,
    ):
        self.node_times = np.arange(1, int(round(horizon_s / node_interval_s)) + 1) * node_interval_s
        self.lost_penalty = lost_penalty
        self.alpha = float(config.get("alpha", config.get("D_R_scale", 0.55)))
        super().__init__(config, replan_interval_s, speeds, vertical_speeds, body_length_m)
        self.reward_scales = [
            float(np.clip(analytic_upper_bound(config.XY_scale, config.Z_scale, float(spec.view_range), self.alpha)[0], 1e-6, 1.0))
            for spec in self.specs
        ]

    def node_reward(self, rel_vec, drone_vel, animal_vel, pitch, spec, scale):
        drone_speed = float(np.linalg.norm(drone_vel))
        drone_dir = drone_vel / drone_speed if drone_speed > 1e-6 else np.zeros(3)
        animal_speed = float(np.linalg.norm(animal_vel))
        animal_dir = animal_vel / animal_speed if animal_speed > 1e-6 else np.zeros(3)
        disturbance = min(disturbance_gain(rel_vec, drone_dir, animal_dir, self.config) * float(spec.get("disturbance_mult", 1.0)), 1.0)

        distance = float(np.linalg.norm(rel_vec))
        depression = np.arctan2(rel_vec[2], np.linalg.norm(rel_vec[:2]))
        v_norm = (pitch - depression) / np.deg2rad(float(spec.ver_angle) / 2.0)
        visible = distance <= float(spec.view_range) and abs(v_norm) <= 1.0

        r_dist = -distance / float(spec.view_range) if visible else -1.0
        align = float(np.clip(1.0 - 0.5 * max(0.0, abs(v_norm) - 0.05), 0.0, 1.0)) if visible else 0.0
        tradeoff = float(np.clip((self.alpha * (1.0 - disturbance) + (1.0 - self.alpha) * r_dist) / scale, 0.0, 1.0))
        p_vel = (drone_speed / float(spec.max_speed) * float(self.config.p_vel_scale)) ** 1.5
        return 0.9 * tradeoff + 0.1 * align - p_vel - (0.0 if visible else self.lost_penalty)

    def predicted_animal(self, d):
        return [(self.offset[d] + self.animal_vel[d] * t, self.animal_vel[d]) for t in self.node_times]

    def score(self, candidate, d, altitude, pitch, spec, animal_track=None):
        animal_track = animal_track if animal_track is not None else self.predicted_animal(d)
        total = 0.0
        for t, (animal_offset, animal_vel) in zip(self.node_times, animal_track):
            rel_vec = candidate * t - animal_offset
            drone_z = max(altitude + candidate[2] * t, 0.0)
            rel_vec[2] = drone_z - (altitude + animal_offset[2])
            total += self.node_reward(rel_vec, candidate, animal_vel, pitch, spec, self.reward_scales[d])

        previous = self.plan[d]
        speed = float(np.linalg.norm(candidate))
        if speed > 1e-6 and np.linalg.norm(previous) > 1e-6:
            reversal = max(0.0, -float(candidate @ previous) / (speed * np.linalg.norm(previous)))
            total -= (reversal * speed / float(spec.max_speed) * float(self.config.p_dir_change_scale)) ** 1.5
        return total

    def act(self, observations):
        actions = np.zeros((self.drone_count, 5), dtype=np.float32)
        replan = self.step_count % self.replan_steps == 0

        for d, spec in enumerate(self.specs):
            basis, altitude, visible = self.parse(observations[d], spec)
            row = self.track_target(d, basis, visible, spec)

            if replan and self.offset[d] is not None:
                pitch = np.arctan2(-basis[0][2], np.linalg.norm(basis[0][:2]))
                candidates = candidate_velocities(self.bearing(d, basis), self.speeds, self.vertical_speeds)
                scores = [self.score(c, d, altitude, pitch, spec) for c in candidates]
                self.plan[d] = candidates[int(np.argmax(scores))]

            actions[d] = self.velocity_action(self.plan[d], basis, spec, self.yaw_command(d, row, basis, spec))

        self.step_count += 1
        return actions


class MPCOracle(MPCObservation):
    def __init__(
        self,
        config,
        replan_interval_s=0.5,
        horizon_s=5.0,
        lost_penalty=1.0,
        clairvoyant=True,
        planning_seed=0,
        body_length_m=2.5,
    ):
        self.clairvoyant = clairvoyant
        self.planning_seed = planning_seed
        self.env = None
        super().__init__(config, replan_interval_s=replan_interval_s, horizon_s=horizon_s, lost_penalty=lost_penalty, body_length_m=body_length_m)

    def bind(self, env):
        self.env = env

    def reset(self):
        super().reset()
        self.rng = np.random.default_rng(self.planning_seed)

    def clone_env(self):
        shared = {id(self.env.config): self.env.config}
        for animal in self.env.animals:
            manifest = getattr(animal.behavior, "manifest", None)
            if manifest is not None:
                shared[id(manifest)] = manifest
        clone = copy.deepcopy(self.env, shared)
        clone.enable_step_logging = False
        if not self.clairvoyant:
            clone.env_rng = np.random.default_rng(self.rng.integers(2 ** 32))
        return clone

    def true_animal_track(self, candidate, observations):
        clone = self.clone_env()
        spec = self.specs[0]
        drone_start = clone.drones[0].pos.to_numpy()
        node_steps = set(int(round(t / self.dt)) for t in self.node_times)
        track = []
        obs = observations
        for k in range(1, max(node_steps) + 1):
            basis, _, visible = self.parse(obs[0], spec)
            targets = self.target_rows(visible)
            theta = self.centering_theta(targets[0], spec) if len(targets) else 0.0
            obs, _, terminated, truncated, _ = clone.step(self.velocity_action(candidate, basis, spec, theta).reshape(1, -1))
            if k in node_steps:
                animal = clone.animals[self.target_index(clone)]
                velocity = animal.vel_dir.to_numpy() * animal.vel_speed
                track.append((animal.pos.to_numpy() - drone_start, velocity))
            if terminated or truncated:
                break
        while len(track) < len(self.node_times):
            offset, velocity = track[-1] if track else (self.offset[0], self.animal_vel[0])
            track.append((offset + velocity * self.dt * self.replan_steps, velocity))
        return track

    def target_index(self, env):
        target_id = env.drones[0].target_id
        return next(i for i, animal in enumerate(env.animals) if animal.id == target_id)

    def act(self, observations):
        spec = self.specs[0]
        basis, altitude, visible = self.parse(observations[0], spec)
        row = self.track_target(0, basis, visible, spec)

        if self.step_count % self.replan_steps == 0:
            animal = self.env.animals[self.target_index(self.env)]
            self.offset[0] = animal.pos.to_numpy() - self.env.drones[0].pos.to_numpy()
            self.animal_vel[0] = animal.vel_dir.to_numpy() * animal.vel_speed
            pitch = np.arctan2(-basis[0][2], np.linalg.norm(basis[0][:2]))
            candidates = candidate_velocities(self.bearing(0, basis), self.speeds, self.vertical_speeds)
            first_pass = candidates[int(np.argmax([self.score(c, 0, altitude, pitch, spec) for c in candidates]))]
            track = self.true_animal_track(first_pass, observations)
            self.plan[0] = candidates[int(np.argmax([self.score(c, 0, altitude, pitch, spec, track) for c in candidates]))]

        self.step_count += 1
        action = self.velocity_action(self.plan[0], basis, spec, self.yaw_command(0, row, basis, spec))
        return action.reshape(1, -1)


class CineWild(ObservationBaseline):
    def __init__(
        self,
        config,
        horizon_steps=5,
        step_s=0.4,
        w_prox=15.0,
        w_fov=1.0,
        w_smooth=2.0,
        w_im=0.5,
        w_d=10.0,
        w_ac=1.0,
        d_sf=5.0,
        d_ac=20.0,
        d_vis=12.0,
        d_star=None,
        field_d_ac=100.0,
        eye=(960.0, 540.0, 23.76, 13.365, 35.0),
        image_px=(960.0, 540.0),
        epsilon_px=-10.0,
        gate_delta=0.5,
        gate_margin=1.0,
        search_theta=0.25,
        body_length_m=2.5,
    ):
        self.horizon_steps = horizon_steps
        self.step_s = step_s
        self.weights = dict(w_prox=w_prox, w_fov=w_fov, w_smooth=w_smooth, w_im=w_im, w_d=w_d, w_ac=w_ac, w_sf=10.0 * w_ac)
        self.d_sf, self.d_ac, self.d_vis = d_sf, d_ac, d_vis
        self.d_star = d_ac if d_star is None else d_star
        self.scale = field_d_ac / d_ac
        self.eye = eye
        self.image_px = image_px
        self.epsilon_px = epsilon_px
        self.gate_delta = gate_delta
        self.gate_margin = gate_margin
        self.search_theta = search_theta
        super().__init__(config, body_length_m)
        self.replan_steps = max(int(round(step_s / self.dt)), 1)
        self.animal_max_speed = float(config.animal.init.max_speed)
        self.cam_interp_alpha = 0.25
        self.problems = [self.build_problem(spec) for spec in self.specs]

    def reset(self):
        super().reset()
        self.offset = [None for _ in range(self.drone_count)]
        self.animal_vel = [np.zeros(3) for _ in range(self.drone_count)]
        self.heading = [0.0 for _ in range(self.drone_count)]
        self.drone_vel = [np.zeros(3) for _ in range(self.drone_count)]
        self.accel = [np.zeros(3) for _ in range(self.drone_count)]
        self.yaw_rate = [0.0 for _ in range(self.drone_count)]
        self.solver_failures = 0
        self.solves = 0

    def build_problem(self, spec):
        import casadi as ca

        w = self.weights
        n, dt = self.horizon_steps, self.step_s
        w_px, h_px, w_mm, h_mm, f_eye = self.eye
        beta_x, beta_y = w_px / w_mm, h_px / h_mm
        c_u, c_v = w_px / 2.0, h_px / 2.0
        kappa = (self.epsilon_px * w_mm / w_px - w_mm / 2.0) / f_eye
        c_sf = w["w_ac"] * (self.d_sf - self.d_ac) ** 2 + 1.0
        tan_h = np.tan(np.deg2rad(float(spec.hor_angle) / 2.0))
        tan_v = np.tan(np.deg2rad(float(spec.ver_angle) / 2.0))
        omega_max = self.cam_interp_alpha * np.deg2rad(float(spec.max_cam_rot)) / self.dt

        opti = ca.Opti()
        accel = opti.variable(3, n)
        omega = opti.variable(1, n)
        rel0 = opti.parameter(3)
        vel0 = opti.parameter(3)
        animal_vel = opti.parameter(3)
        yaw0 = opti.parameter()
        pitch = opti.parameter()
        heading = opti.parameter()
        animal_z = opti.parameter()
        fov_active = opti.parameter()
        v_max = float(spec.max_speed) / self.scale
        z_max = float(spec.max_altitude) / self.scale

        forward = ca.vertcat(ca.cos(heading), ca.sin(heading), 0.0)
        right = ca.vertcat(ca.sin(heading), -ca.cos(heading), 0.0)
        down = ca.vertcat(0.0, 0.0, -1.0)

        rel, vel, yaw = rel0, vel0, yaw0
        cost = 0.0
        for k in range(n):
            rel = rel + dt * (vel - animal_vel)
            vel = vel + dt * accel[:, k]
            yaw = yaw + dt * omega[k]

            distance = ca.sqrt(ca.sumsqr(rel) + 1e-9)
            prox = ca.if_else(
                distance < self.d_sf,
                w["w_sf"] * (distance - self.d_sf) ** 2 + c_sf,
                ca.if_else(distance < self.d_ac, w["w_ac"] * (distance - self.d_ac) ** 2 + 1.0, ca.exp(-0.5 * (distance - self.d_ac))),
            )
            cost += w["w_prox"] * prox

            p_x, p_y, p_z = ca.dot(right, rel), ca.dot(down, rel), ca.dot(forward, rel)
            gate = 0.5 * (1.0 + ca.tanh(p_z / self.gate_delta))
            depth = ca.fmax(p_z, 1e-3)
            im_x = beta_x * f_eye * p_x / depth + c_u
            im_y = beta_y * f_eye * p_y / depth + c_v
            d_hat2 = ((im_x - c_u) ** 2 + (im_y - c_v) ** 2) / (c_u ** 2 + c_v ** 2)
            fov = ca.if_else(ca.logic_and(distance < self.d_vis, im_x <= self.epsilon_px), gate * ca.exp(-d_hat2), 0.0)
            cost += w["w_fov"] * fov

            cam_x = ca.vertcat(ca.cos(pitch) * ca.cos(yaw), ca.cos(pitch) * ca.sin(yaw), -ca.sin(pitch))
            cam_left = ca.vertcat(-ca.sin(yaw), ca.cos(yaw), 0.0)
            cam_up = ca.cross(cam_x, cam_left)
            to_animal = -rel
            cam_depth = ca.fmax(ca.dot(cam_x, to_animal), 1e-3)
            u = -ca.dot(cam_left, to_animal) / cam_depth / tan_h
            v = -ca.dot(cam_up, to_animal) / cam_depth / tan_v
            cost += w["w_im"] * ((self.image_px[0] / 2.0 * u) ** 2 + (self.image_px[1] / 2.0 * v) ** 2)
            cost += w["w_d"] * (distance - self.d_star) ** 2
            cost += w["w_smooth"] * ca.sumsqr(accel[:, k])

            if k > 0:
                opti.subject_to(distance >= self.d_sf)
                opti.subject_to(fov_active * (gate * (p_x - kappa * p_z) - (1.0 - gate) * self.gate_margin) <= 0.0)
                opti.subject_to(opti.bounded(0.0, animal_z + rel[2], z_max))
            opti.subject_to(ca.sumsqr(vel) <= v_max ** 2)
            opti.subject_to(opti.bounded(-v_max / dt, accel[:, k], v_max / dt))
            opti.subject_to(opti.bounded(-omega_max, omega[k], omega_max))

        opti.minimize(cost)
        opti.solver("ipopt", {"print_time": False}, {"print_level": 0, "sb": "yes", "max_iter": 500})
        return dict(opti=opti, accel=accel, omega=omega, rel0=rel0, vel0=vel0, animal_vel=animal_vel, yaw0=yaw0, pitch=pitch, heading=heading, animal_z=animal_z, fov_active=fov_active)

    def track_target(self, d, basis, visible, spec):
        targets = self.target_rows(visible)
        if len(targets):
            row = targets[0]
            x, y, z = basis
            self.offset[d] = self.relative_position(row, basis, spec)
            self.animal_vel[d] = self.animal_max_speed * (row[4] * x + row[5] * y + row[6] * z)
            if np.linalg.norm(self.animal_vel[d][:2]) > 0.1:
                self.heading[d] = float(np.arctan2(self.animal_vel[d][1], self.animal_vel[d][0]))
            return row
        if self.offset[d] is not None:
            self.offset[d] = self.offset[d] + (self.animal_vel[d] - self.drone_vel[d]) * self.dt
        return None

    def solve(self, d, basis, altitude):
        problem = self.problems[d]
        opti = problem["opti"]
        rel = -self.offset[d] / self.scale
        yaw = float(np.arctan2(basis[0][1], basis[0][0]))
        pitch = float(np.arctan2(-basis[0][2], np.linalg.norm(basis[0][:2])))
        opti.set_value(problem["rel0"], rel)
        opti.set_value(problem["vel0"], self.drone_vel[d] / self.scale)
        opti.set_value(problem["animal_vel"], self.animal_vel[d] / self.scale)
        opti.set_value(problem["yaw0"], yaw)
        opti.set_value(problem["pitch"], pitch)
        opti.set_value(problem["heading"], self.heading[d])
        opti.set_value(problem["animal_z"], (altitude + self.offset[d][2]) / self.scale)
        opti.set_value(problem["fov_active"], 1.0 if np.linalg.norm(rel) < self.d_vis else 0.0)
        opti.set_initial(problem["accel"], 0.0)
        opti.set_initial(problem["omega"], 0.0)
        self.solves += 1
        try:
            solution = opti.solve()
            accel, omega = solution.value(problem["accel"]), solution.value(problem["omega"])
        except RuntimeError:
            self.solver_failures += 1
            accel, omega = opti.debug.value(problem["accel"]), opti.debug.value(problem["omega"])
        self.accel[d] = np.asarray(accel)[:, 0] * self.scale
        self.yaw_rate[d] = float(np.atleast_1d(omega)[0])

    def act(self, observations):
        actions = np.zeros((self.drone_count, 5), dtype=np.float32)
        replan = self.step_count % self.replan_steps == 0

        for d, spec in enumerate(self.specs):
            basis, altitude, visible = self.parse(observations[d], spec)
            self.track_target(d, basis, visible, spec)

            if self.offset[d] is None:
                self.drone_vel[d] = np.zeros(3)
                actions[d] = self.velocity_action(self.drone_vel[d], basis, spec, self.search_theta)
                continue

            if replan:
                self.solve(d, basis, altitude)

            speed_cap = float(spec.max_speed)
            velocity = self.drone_vel[d] + self.accel[d] * self.dt
            speed = float(np.linalg.norm(velocity))
            self.drone_vel[d] = velocity * min(1.0, speed_cap / speed) if speed > 1e-9 else velocity
            yaw_step_deg = np.degrees(self.yaw_rate[d] * self.dt) / self.cam_interp_alpha
            theta = float(np.clip(yaw_step_deg / float(spec.max_cam_rot), -1.0, 1.0))
            actions[d] = self.velocity_action(self.drone_vel[d], basis, spec, theta)

        self.step_count += 1
        return actions
