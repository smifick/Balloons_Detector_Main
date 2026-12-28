"""Association, and aim from one filtered balloon angle.

The balloon's angle is the gimbal angle at the frame instant plus the error in
that frame. A constant-acceleration filter holds position, rate and
acceleration. The command aims at where that estimate will be when the gimbal,
moving at its measured rate, can get there. A raw box is never a speed.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass


# How long a confirmed target may coast with no new center before the command stops.
FRAME_MAX_AGE = 0.6
# A still target inside one pixel does not twitch the motors. A moving target has no dead zone.
STATIONARY_DEADBAND_PX = 1.0
STATIONARY_RATE_DPS = 1.0
# YOLO center jitter the filter must not promote into a rate.
MEASUREMENT_SIGMA_PX = 2.0
LOST_AGE = 0.6


def center(box):
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def aim_point(dimensions, settings):
    return (dimensions[0] * (0.5 + settings.aim_x_percent / 100),
            dimensions[1] * (0.5 + settings.aim_y_percent / 100))


def area(box):
    return max(1, box[2] - box[0]) * max(1, box[3] - box[1])


def overlap(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return intersection / (area(a) + area(b) - intersection + 1e-9)


@dataclass
class Track:
    id: int
    box: list[float]
    confidence: float
    seen_at: float
    yolo_at: float = 0.0
    streak: int = 1
    visible: bool = True
    vx: float = 0
    vy: float = 0
    established: bool = False

    def public(self):
        return {"id": self.id, "box": self.box[:], "confidence": self.confidence,
                "center": list(center(self.box)), "streak": self.streak,
                "visible": self.visible, "observed_at": self.seen_at,
                "vx": self.vx, "vy": self.vy}


class Tracker:
    def __init__(self, confirmations=3, max_age=0.6, recovery_age=0.0):
        self.confirmations = confirmations
        self.max_age = max_age
        self.recovery_age = max(max_age, recovery_age)
        self.tracks = {}
        self.next_id = 1

    def clear(self):
        self.tracks.clear()

    def ready(self, track):
        required = min(2, self.confirmations) if track.established else self.confirmations
        return track.visible and track.streak >= required

    def update(self, detections, now):
        self.tracks = {key: track for key, track in self.tracks.items()
                       if now - track.seen_at <= (self.recovery_age if track.established else self.max_age)}
        candidates = []
        for key, track in self.tracks.items():
            dt = max(0.0, now - track.seen_at)
            recovering = dt > self.max_age
            predicted = (track.box if recovering else
                         [coordinate + velocity * dt for coordinate, velocity in
                          zip(track.box, (track.vx, track.vy, track.vx, track.vy))])
            px, py = center(predicted)
            diagonal = math.hypot(predicted[2] - predicted[0], predicted[3] - predicted[1])
            peers = [center(other.box) for other in self.tracks.values()
                     if recovering and other.id != key and other.established]
            for i, detection in enumerate(detections):
                box = detection["box"]
                ratio = area(box) / area(track.box)
                if not 0.4 <= ratio <= 2.5:
                    continue
                x, y = center(box)
                distance = math.hypot(x - px, y - py)
                # Allow bounded uncertainty in velocity during a short missed interval.
                # Prediction is for association only, never a motor target.
                uncertainty = min(25, math.hypot(track.vx, track.vy) * dt * 0.35)
                gate = max(20, diagonal * 1.1) + uncertainty
                if recovering:
                    # After an occlusion, use the last position rather than a long velocity extrapolation.
                    gate = max(30, diagonal * 1.4)
                    if peers:
                        margin = max(8, diagonal * 0.25)
                        if distance + margin >= min(math.hypot(x - qx, y - qy) for qx, qy in peers):
                            continue
                        separation = min(math.hypot(px - qx, py - qy) for qx, qy in peers)
                        gate = max(gate, min(separation * 0.5, diagonal * 3.5))
                iou = overlap(predicted, box)
                if iou >= 0.1 or distance <= gate:
                    candidates.append((iou + max(0, 1 - distance / gate) * 0.5, key, i))
        # A close competitor makes identity uncertain. Do not arbitrarily pick
        # one balloon at a crossing (or attach an old ID to a nearby new track).
        ambiguous_tracks, ambiguous_detections = set(), set()
        for group_index, ambiguous in ((1, ambiguous_tracks), (2, ambiguous_detections)):
            grouped = {}
            for candidate in candidates:
                grouped.setdefault(candidate[group_index], []).append(candidate[0])
            for key, scores in grouped.items():
                scores.sort(reverse=True)
                if len(scores) > 1 and scores[0] - scores[1] < 0.15:
                    ambiguous.add(key)
        used_tracks, used_detections = set(), set()
        for score, key, i in sorted(candidates, reverse=True):
            if key in used_tracks or i in used_detections or key in ambiguous_tracks or i in ambiguous_detections:
                continue
            track = self.tracks[key]
            box = detections[i]["box"]
            old_x, old_y = center(track.box)
            x, y = center(box)
            dt = max(0.001, now - track.seen_at)
            if dt > self.max_age:
                track.vx = track.vy = 0.0
                track.streak = 1
            else:
                track.vx = 0.5 * track.vx + 0.5 * (x - old_x) / dt
                track.vy = 0.5 * track.vy + 0.5 * (y - old_y) / dt
                track.streak = track.streak + 1 if track.visible else 1
            track.established = track.established or track.streak >= self.confirmations
            track.box, track.confidence = list(box), detections[i]["confidence"]
            track.seen_at, track.visible, track.yolo_at = now, True, now
            used_tracks.add(key)
            used_detections.add(i)
        for key, track in self.tracks.items():
            if key not in used_tracks:
                # One missed detector frame must not wipe an established lock or its speed.
                # Ambiguous crossings still drop the lock: guessing an identity would aim at the wrong balloon.
                # Template follow refreshes seen_at. Only a real detector hit keeps the lock.
                if track.established and key not in ambiguous_tracks and now - track.yolo_at <= self.max_age:
                    continue
                track.visible, track.streak = False, 0
        for i, detection in enumerate(detections):
            if i not in used_detections and i not in ambiguous_detections and not any(
                    key in ambiguous_tracks and index == i for _, key, index in candidates):
                key = self.next_id
                self.next_id += 1
                self.tracks[key] = Track(key, list(detection["box"]), detection["confidence"], now, yolo_at=now)
        return self.confirmed(now)

    def follow_box(self, track_id, box, now):
        """Move an established box to the camera-rate match. Does not confirm a new target."""
        track = self.tracks.get(track_id)
        if track is None or not track.established or now - track.yolo_at > self.max_age:
            return False
        old_x, old_y = center(track.box)
        x, y = center(box)
        dt = now - track.seen_at
        if 0.005 <= dt <= self.max_age:
            track.vx = 0.5 * track.vx + 0.5 * (x - old_x) / dt
            track.vy = 0.5 * track.vy + 0.5 * (y - old_y) / dt
        track.box = list(box)
        track.seen_at = now
        track.visible = True
        return True

    def confirmed(self, now):
        return [track.public() for track in self.tracks.values()
                if self.ready(track) and now - track.yolo_at <= self.max_age]


@dataclass
class MotionSettings:
    confidence: float = 0.35
    max_speed: float = 6.0
    gain_yaw: float = 8.0
    gain_pitch: float = 8.0
    deadband_px: float = 1.0
    acceleration: float = 25.0
    yaw_limit: float = 45.0
    pitch_limit: float = 30.0
    invert_yaw: bool = False
    invert_pitch: bool = False
    aim_x_percent: float = 0.0
    aim_y_percent: float = 0.0
    braking_lookahead: float = 0.28
    fall_mode_v2: bool = False
    horizontal_fov: float = 65.0

    def public(self):
        return asdict(self)


def _add(a, b):
    return [[a[i][j] + b[i][j] for j in range(3)] for i in range(3)]


def _mul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


class AxisFilter:
    """Constant-acceleration Kalman filter. One noisy box is not a rate."""

    def __init__(self):
        self.x = [0.0, 0.0, 0.0]
        self.P = [[1.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 25.0]]
        self.t = None
        self.measured_at = None

    def predict(self, t):
        if self.t is None:
            self.t = t
            return
        dt = t - self.t
        if dt <= 1e-6:
            return
        dt = min(dt, 0.5)
        self.t = t
        position, rate, accel = self.x
        self.x = [position + rate * dt + 0.5 * accel * dt * dt, rate + accel * dt, accel]
        transition = [[1.0, dt, 0.5 * dt * dt], [0.0, 1.0, dt], [0.0, 0.0, 1.0]]
        # Mild jerk noise: a hand-thrown balloon is followed, a 2 px box wobble is not.
        q = 12.0
        dt2, dt3, dt4, dt5 = dt * dt, dt ** 3, dt ** 4, dt ** 5
        noise = [
            [q * dt5 / 20.0, q * dt4 / 8.0, q * dt3 / 6.0],
            [q * dt4 / 8.0, q * dt3 / 3.0, q * dt2 / 2.0],
            [q * dt3 / 6.0, q * dt2 / 2.0, q * dt],
        ]
        predicted = _mul(transition, self.P)
        transposed = [list(column) for column in zip(*transition)]
        self.P = _add(_mul(predicted, transposed), noise)

    def update(self, measurement, sigma, stamp):
        if self.measured_at is not None and stamp <= self.measured_at + 1e-4:
            return False
        self.predict(stamp)
        variance = max(sigma * sigma, 1e-8)
        innovation = measurement - self.x[0]
        scale = self.P[0][0] + variance
        gain = [self.P[row][0] / scale for row in range(3)]
        self.x = [self.x[row] + gain[row] * innovation for row in range(3)]
        for row in range(3):
            for col in range(3):
                self.P[row][col] -= gain[row] * self.P[0][col]
        for row in range(3):
            for col in range(row):
                mean = 0.5 * (self.P[row][col] + self.P[col][row])
                self.P[row][col] = self.P[col][row] = mean
        self.measured_at = stamp
        return True


class MotionControl:
    def __init__(self):
        self.reset()

    def reset(self):
        self.pitch_speed = self.yaw_speed = 0.0
        self.limited_axes = []
        self.braking_axes = []
        self.balloon_rate = [0.0, 0.0]
        self.balloon_accel = [0.0, 0.0]
        self.filters = [AxisFilter(), AxisFilter()]
        self.identity = None
        self.clock = 0.0
        self.downward_frames = 0
        self.fall_mode_v2_active = False
        self.lead_active = False
        self.last_error = None

    def compute(self, target, dimensions, offsets, settings, dt, *, now=None, frame_interval=None,
                capture_angles=None, gimbal_rates=None):
        self.limited_axes = []
        self.braking_axes = []
        width, height = dimensions
        x, y = center(target["box"])
        ax, ay = aim_point(dimensions, settings)
        ex, ey = x - ax, y - ay
        stamp = target.get("observed_at")
        if stamp is None:
            stamp = self.clock
            self.clock += dt if dt and dt > 0 else 0.02
        if now is None:
            now = stamp
        if now - stamp > LOST_AGE:
            self.reset()
            return 0.0, 0.0, ex, ey
        identity = target.get("id")
        if identity != self.identity:
            self.filters = [AxisFilter(), AxisFilter()]
            self.identity = identity
            self.pitch_speed = self.yaw_speed = 0.0
            self.downward_frames = 0
            self.last_error = None
        pixels_per_degree = width / max(settings.horizontal_fov, 1.0)
        yaw_sign = -1 if settings.invert_yaw else 1
        pitch_sign = -1 if settings.invert_pitch else 1
        capture_pitch, capture_yaw = offsets if capture_angles is None else capture_angles
        rate_pitch, rate_yaw = (0.0, 0.0) if gimbal_rates is None else gimbal_rates
        # Board angle of the balloon at the exposure: gimbal angle plus the signed frame error.
        measurements = (
            capture_pitch + pitch_sign * (-ey / pixels_per_degree),
            capture_yaw + yaw_sign * (ex / pixels_per_degree),
        )
        sigma = MEASUREMENT_SIGMA_PX / pixels_per_degree
        fresh = False
        for axis, measurement in enumerate(measurements):
            if self.filters[axis].update(measurement, sigma, stamp):
                fresh = True
            self.filters[axis].predict(max(now, self.filters[axis].t or now))
        if fresh and self.last_error is not None and settings.fall_mode_v2:
            if ey - self.last_error[1] >= height / 1080 and stamp - self.last_error[2] <= 0.12:
                self.downward_frames = min(3, self.downward_frames + 1)
            else:
                self.downward_frames = 0
        if fresh:
            self.last_error = (ex, ey, stamp)
        self.fall_mode_v2_active = bool(settings.fall_mode_v2 and self.downward_frames == 3 and now - stamp <= 0.12)
        self.balloon_rate = [self.filters[0].x[1], self.filters[1].x[1]]
        self.balloon_accel = [self.filters[0].x[2], self.filters[1].x[2]]
        acceleration = max(settings.acceleration, 1.0)
        speed_limit = settings.max_speed
        pitch = self._command(0, measurements[0], offsets[0], rate_pitch, ey, acceleration, speed_limit,
                              pixels_per_degree, "Pitch")
        yaw = self._command(1, measurements[1], offsets[1], rate_yaw, ex, acceleration, speed_limit,
                            pixels_per_degree, "Yaw")
        self.lead_active = any(abs(rate) >= STATIONARY_RATE_DPS for rate in self.balloon_rate)
        step = min(max(dt, 0.0), 0.05)
        self.pitch_speed = self._ramp(pitch, self.pitch_speed, offsets[0], settings.pitch_limit, "Pitch",
                                      acceleration * step, speed_limit)
        self.yaw_speed = self._ramp(yaw, self.yaw_speed, offsets[1], settings.yaw_limit, "Yaw",
                                    acceleration * step, speed_limit)
        return self.pitch_speed, self.yaw_speed, ex, ey

    def _command(self, axis, measurement, gimbal_angle, gimbal_rate, error_px, acceleration, speed_limit,
                 pixels_per_degree, name):
        angle, rate, accel = self.filters[axis].x
        stationary = abs(rate) < STATIONARY_RATE_DPS and abs(accel) < 8.0
        if self.fall_mode_v2_active and axis == 0 and abs(error_px) > STATIONARY_DEADBAND_PX:
            return math.copysign(speed_limit, measurement - gimbal_angle)
        # The 1 px zone is the filtered angle, not the raw box. A still balloon
        # whose detector jitters by a couple of pixels must not twitch the motors.
        gap = angle - gimbal_angle
        if stationary and abs(gap) * pixels_per_degree <= STATIONARY_DEADBAND_PX:
            return 0.0
        rate_gap = rate - gimbal_rate
        sync_time = min(0.35, abs(rate_gap) / acceleration)
        close_time = min(0.35, math.sqrt(abs(gap) * 2.0 / acceleration)) if gap else 0.0
        horizon = max(sync_time, close_time)
        future_balloon = angle + rate * horizon + 0.5 * accel * horizon * horizon
        future_gimbal = gimbal_angle + gimbal_rate * horizon
        error_deg = future_balloon - future_gimbal
        if error_deg * rate < 0 and abs(error_deg) * pixels_per_degree > STATIONARY_DEADBAND_PX:
            self.braking_axes.append(name)
        closing = 0.0 if error_deg == 0 else math.copysign(
            min(speed_limit, math.sqrt(2.0 * acceleration * abs(error_deg))), error_deg)
        # Moving targets keep the filtered rate. The old 7 px zone and the image-speed lead are gone.
        feedforward = 0.0 if stationary else rate
        return max(-speed_limit, min(speed_limit, feedforward + closing))

    def _ramp(self, desired, previous, offset, bound, axis, maximum_delta, speed_limit):
        desired = max(-speed_limit, min(speed_limit, desired))
        # The board is given this same acceleration. Do not snap through zero:
        # a missed frame used to do that and the ramp started over.
        value = previous + max(-maximum_delta, min(maximum_delta, desired - previous))
        before_limit = value
        if value > 0:
            value = min(value, max(0.0, (bound - offset) / 0.3))
        elif value < 0:
            value = max(value, min(0.0, (-bound - offset) / 0.3))
        if abs(value - before_limit) > 1e-6:
            self.limited_axes.append(axis)
        return value
