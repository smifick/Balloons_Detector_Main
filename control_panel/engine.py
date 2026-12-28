"""Camera processing and a single serialized owner of gimbal commands."""
from __future__ import annotations

import base64
import copy
import json
import math
import os
import queue
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from .sbgc import SimpleBGC, SimulatedBGC
from .frame_follow import PatchFollower
from .tracking import MotionControl, MotionSettings, Tracker, aim_point, center

ROOT = Path(__file__).resolve().parents[1]


def publish_latest(slot, sample):
    # One producer per slot. The consumer may empty it between the two calls.
    try:
        slot.get_nowait()
    except queue.Empty:
        pass
    slot.put_nowait(sample)


def drain_latest(slot):
    item = None
    while True:
        try:
            item = slot.get_nowait()
        except queue.Empty:
            return item


def correct_detections(tracker, detections, anchors):
    """Move locked boxes by how far YOLO disagreed at the submit anchor.

    A late box is not pasted at its old pixels: the gimbal may have turned.
    A detection with no anchor starts a new track only when it is far from
    every visible box, so a stale frame cannot yank a lock backward.
    """
    corrected = []
    matched = set()
    for detection in detections:
        box = detection["box"]
        detected_x, detected_y = center(box)
        box_size = math.hypot(box[2] - box[0], box[3] - box[1])
        limit = max(48.0, box_size)
        best_id = None
        best_distance = None
        for track_id, anchor in anchors.items():
            if track_id in matched or track_id not in tracker.tracks:
                continue
            distance = math.hypot(detected_x - anchor[0], detected_y - anchor[1])
            if distance <= limit and (best_distance is None or distance < best_distance):
                best_id, best_distance = track_id, distance
        if best_id is not None:
            current = tracker.tracks[best_id].box
            shift_x = detected_x - anchors[best_id][0]
            shift_y = detected_y - anchors[best_id][1]
            corrected.append({
                "box": [current[0] + shift_x, current[1] + shift_y,
                        current[2] + shift_x, current[3] + shift_y],
                "confidence": detection["confidence"],
                "seed_box": list(box),
            })
            matched.add(best_id)
            continue
        near_visible = False
        for track in tracker.tracks.values():
            if not track.visible:
                continue
            track_x, track_y = center(track.box)
            if math.hypot(detected_x - track_x, detected_y - track_y) <= limit:
                near_visible = True
                break
        if not near_visible:
            corrected.append({"box": list(box), "confidence": detection["confidence"], "seed_box": list(box)})
    return corrected


def _seed_updated(follower, gray, tracker, captured_at, corrected=None):
    """Learn the patch from the frame YOLO saw, at the raw box, not the shifted one."""
    seeds = []
    if corrected:
        for item in corrected:
            seeds.append((center(item["box"]), item.get("seed_box", item["box"])))
    for track in tracker.tracks.values():
        if not (track.visible and track.seen_at == captured_at):
            continue
        box = track.box
        if seeds:
            tx, ty = center(track.box)
            box = None
            for (sx, sy), seed_box in seeds:
                if abs(tx - sx) < 1 and abs(ty - sy) < 1:
                    box = seed_box
                    break
            if box is None:
                continue
        follower.seed(track.id, gray, box)


def apply_yolo(tracker, follower, detected_gray, detections, anchors, captured_at):
    """Fold one detector result into the current frame. Returns False when nothing usable arrived."""
    corrected = correct_detections(tracker, detections, anchors) if detections else []
    if detections and not corrected:
        return False
    tracker.update(corrected, captured_at)
    if detected_gray is not None:
        _seed_updated(follower, detected_gray, tracker, captured_at, corrected)
    return True


def follow_established(tracker, follower, gray, captured_at):
    """Shift locks that this frame's detector did not already refresh. A miss leaves the last speed."""
    moved = False
    for track in list(tracker.tracks.values()):
        if not track.established or track.seen_at == captured_at:
            continue
        shifted = follower.follow(track.id, gray, track.box)
        if shifted is not None and tracker.follow_box(track.id, shifted, captured_at):
            moved = True
    follower.drop_except(set(tracker.tracks))
    return moved


class FrameRate:
    def __init__(self):
        self.times = deque(maxlen=512)
        self.lock = threading.Lock()

    def _trim(self, now):
        while self.times and self.times[0] < now - 2:
            self.times.popleft()

    def record(self, now):
        with self.lock:
            self.times.append(now)
            self._trim(now)

    def value(self):
        with self.lock:
            self._trim(time.perf_counter())
            if len(self.times) < 2:
                return 0.0
            elapsed = self.times[-1] - self.times[0]
            return (len(self.times) - 1) / elapsed if elapsed > 0 else 0.0


class Engine:
    def __init__(self):
        self.lock = threading.RLock()
        self.shutdown_event = threading.Event()
        self.control_wakeup = threading.Event()
        self.settings = MotionSettings()
        settings_path = ROOT / "panel_settings.json"
        if settings_path.is_file():
            # Saved settings are validated by the same schema as incoming API data.
            try:
                from .schemas import SettingsInput
                values = SettingsInput.model_validate_json(settings_path.read_text(encoding="utf-8"))
                self.settings = MotionSettings(**values.model_dump())
            except Exception:
                pass
        self.tracker = Tracker(recovery_age=2.5)
        self.motion = MotionControl()
        self.board = None
        self.board_info = None
        self.board_error = None
        self.angles = {"roll": 0.0, "pitch": 0.0, "yaw": 0.0}
        self.home = {"pitch": 0.0, "yaw": 0.0}
        self.yaw_unwrapped = 0.0
        self.yaw_previous = None
        self.gimbal_history = deque(maxlen=80)
        self.gimbal_rate = {"pitch": 0.0, "yaw": 0.0}
        self.telemetry_at = 0.0
        self.last_poll = 0.0
        self.last_motor_poll = 0.0
        self.last_config = 0.0
        self.selected_id = None
        self.active = False
        self.owner = None
        self.heartbeat_at = 0.0
        self.jog_until = 0.0
        self.jog_write = None
        self.jog_rates = (0.0, 0.0)
        self.command = {"pitch": 0.0, "yaw": 0.0}
        self.error_px = {"x": 0.0, "y": 0.0}
        self.reason = "Выберите шарик на видео"
        self.camera_status = "off"
        self.camera_error = None
        self.capture_info = {}
        self.camera_source = 0
        self.camera_generation = 0
        self.camera_thread = None
        self.frame_at = 0.0
        self.frame_number = 0
        self.dimensions = (640, 480)
        self.frame_b64 = None
        self.fps = 0.0
        self.camera_rate = FrameRate()
        self.yolo_rate = FrameRate()
        self.publish_rate = FrameRate()
        self.inference_ms = 0.0
        self.frame_pipeline_ms = {}
        self.frame_capture_timer = None
        self.tracker_ready_timer = None
        self.auto_command_timing = None
        self.device = "—"
        self.events = deque(maxlen=40)
        self.log("Панель готова. Управление остановлено.")
        self.control_thread = threading.Thread(target=self._control_loop, name="gimbal-control", daemon=True)

    def log(self, message, level="info"):
        with self.lock:
            self.events.appendleft({"time": datetime.now(ZoneInfo("Europe/Moscow")).strftime("%H:%M:%S"),
                                    "message": message, "level": level})

    def start(self):
        self.control_thread.start()

    def _read_telemetry_locked(self):
        angles = self.board.read_angles()
        if self.yaw_previous is None:
            self.yaw_unwrapped = angles.yaw
        else:
            delta = (angles.yaw - self.yaw_previous + 180) % 360 - 180
            self.yaw_unwrapped += delta
        self.yaw_previous = angles.yaw
        self.angles = {"roll": angles.roll, "pitch": angles.pitch, "yaw": self.yaw_unwrapped}
        pitch_rate, yaw_rate = angles.pitch_rate, angles.yaw_rate
        if self.gimbal_history:
            previous = self.gimbal_history[-1]
            dt = angles.received_at - previous[0]
            if 0.005 <= dt <= 0.25:
                # Achieved rate from the board's own angles. The packet rate is only the setpoint.
                pitch_rate = (angles.pitch - previous[1]) / dt
                yaw_rate = (self.yaw_unwrapped - previous[2]) / dt
        self.gimbal_history.append((angles.received_at, angles.pitch, self.yaw_unwrapped, pitch_rate, yaw_rate))
        self.gimbal_rate = {"pitch": pitch_rate, "yaw": yaw_rate}
        self.telemetry_at = angles.received_at
        self.last_poll = time.monotonic()

    def _gimbal_at(self, stamp):
        """Gimbal angle and measured rate at a capture time, relative to the limit origin."""
        history = self.gimbal_history
        if not history:
            return (self.angles["pitch"] - self.home["pitch"], self.angles["yaw"] - self.home["yaw"]), (0.0, 0.0)
        if stamp is None or stamp >= history[-1][0]:
            sample = history[-1]
            dt = 0.0 if stamp is None else min(0.08, max(0.0, stamp - sample[0]))
            pitch, yaw = sample[1] + sample[3] * dt, sample[2] + sample[4] * dt
            rates = (sample[3], sample[4])
        elif stamp <= history[0][0]:
            sample = history[0]
            pitch, yaw, rates = sample[1], sample[2], (sample[3], sample[4])
        else:
            previous = history[0]
            pitch = yaw = 0.0
            rates = (0.0, 0.0)
            for sample in history:
                if sample[0] < stamp:
                    previous = sample
                    continue
                span = sample[0] - previous[0]
                mix = 0.0 if span <= 0 else (stamp - previous[0]) / span
                pitch = previous[1] + (sample[1] - previous[1]) * mix
                yaw = previous[2] + (sample[2] - previous[2]) * mix
                rates = (previous[3] + (sample[3] - previous[3]) * mix,
                         previous[4] + (sample[4] - previous[4]) * mix)
                break
        return (pitch - self.home["pitch"], yaw - self.home["yaw"]), rates

    def connect(self, port="", baud=115200, simulated=False, protocol=2):
        with self.lock:
            if self.board:
                raise ValueError("Сначала отключите текущий контроллер")
            self._stop_locked("Подключение контроллера")
            # This board answers Serial API v1 and ignores a v2 packet.
            protocols = (protocol,) if simulated or protocol == 1 else (protocol, 1)
            last_error = None
            for candidate_protocol in protocols:
                try:
                    candidate = SimulatedBGC() if simulated else SimpleBGC(port, baud, candidate_protocol)
                    self.board = candidate
                    self.yaw_previous = None
                    self._read_telemetry_locked()
                    self.board.read_motor_state()
                    self.last_motor_poll = time.monotonic()
                    self.home = {"pitch": self.angles["pitch"], "yaw": self.angles["yaw"]}
                    self.board_info = candidate.info.copy()
                    self.board_error = None
                    self.last_config = 0
                    self.reason = "Контроллер подключён. Выберите цель."
                    if candidate_protocol != protocol:
                        self.log(f"{port}: плата отвечает по Serial API {candidate_protocol}, не {protocol}")
                    self.log(f"{'Симулятор' if simulated else port}: {candidate.info['firmware']}")
                    return
                except TimeoutError as error:
                    last_error = error
                    if self.board:
                        self.board.close()
                    self.board = None
                except Exception:
                    if self.board:
                        self.board.close()
                    self.board = None
                    raise
            raise last_error

    def disconnect(self):
        with self.lock:
            self._stop_locked("Контроллер отключён")
            if self.board:
                try:
                    self.board.close()
                except Exception as error:
                    self.board_error = str(error)
                    self.log(f"Отключение контроллера: {error}", "warning")
            self.board = None
            self.board_info = None
            self.telemetry_at = 0
            self.log("Контроллер отключён")

    def _stop_locked(self, reason):
        self.active = False
        self.auto_command_timing = None
        self.jog_until = 0
        if self.jog_write is not None:
            self.jog_write[0].set()
            self.jog_write = None
        self.owner = None
        self.motion.reset()
        self.command = {"pitch": 0.0, "yaw": 0.0}
        self.reason = reason
        if self.board:
            try:
                self.board.stop()
            except Exception as error:
                self.board_error = str(error)

    def stop(self, reason="Наведение остановлено"):
        with self.lock:
            self._stop_locked(reason)
            self.log(reason)

    def select(self, track_id):
        with self.lock:
            track = self.tracker.tracks.get(track_id)
            now = time.monotonic()
            if track_id is not None and (not track or not track.visible or
                    not self.tracker.ready(track) or now - track.yolo_at > self.tracker.max_age):
                raise ValueError("Цель уже не видна. Выберите шарик на текущем кадре.")
            self._stop_locked("Цель выбрана. Нажмите «Начать наведение».")
            self.selected_id = track_id
            if track_id is None:
                self.reason = "Выберите шарик на видео"
            self.log(f"Выбрана цель #{track_id:02d}" if track_id is not None else "Выбор цели сброшен")

    def _configure_locked(self):
        if not self.board:
            raise ValueError("Подключите SimpleBGC")
        if not self.board.read_motor_state():
            raise ValueError("Сначала включите моторы в блоке «КОНТРОЛЛЕР»")
        self._read_telemetry_locked()
        self.board.configure(self.settings.acceleration)
        self.last_config = time.monotonic()

    def set_motors(self, enabled):
        with self.lock:
            if not self.board:
                raise ValueError("Подключите SimpleBGC")
            was_enabled = self.board.read_motor_state()
            self._stop_locked("Переключение питания моторов — наведение остановлено")
            self.board.set_motors(enabled)
            if enabled and not was_enabled:
                # A reference sampled with unpowered motors can differ from the
                # stabilized position after startup. Rebase only on a real OFF→ON.
                self._read_telemetry_locked()
                self.home = {"pitch": self.angles["pitch"], "yaw": self.angles["yaw"]}
                self.log("Ноль программных лимитов обновлён после включения моторов")
            self.last_motor_poll = time.monotonic()
            self.board_error = None
            self.reason = "Моторы включены. Наведение остановлено." if enabled else "Моторы выключены. Наведение остановлено."
            self.log(self.reason)

    def arm(self, client):
        with self.lock:
            now = time.monotonic()
            if self.active and self.owner != client:
                raise ValueError("Управление уже запущено в другой вкладке")
            if self.camera_status != "live" or now - self.frame_at > self.tracker.max_age:
                raise ValueError("Нет свежего изображения камеры")
            track = self.tracker.tracks.get(self.selected_id)
            if not track or not track.visible or not self.tracker.ready(track) or now - track.yolo_at > self.tracker.max_age:
                raise ValueError("Выберите подтверждённую цель на видео")
            self._configure_locked()
            self.owner = client
            self.heartbeat_at = time.monotonic()
            self.motion.reset()
            self.active = True
            self.reason = "Наведение на центр выбранного шарика"
            self.log(f"Наведение запущено: цель #{self.selected_id:02d}")

    def heartbeat(self, client):
        with self.lock:
            if self.owner == client:
                self.heartbeat_at = time.monotonic()

    def jog(self, pitch, yaw, client):
        with self.lock:
            self._stop_locked("Проверка направления")
            self._configure_locked()
            speed = min(3, self.settings.max_speed)
            self.jog_rates = (pitch * speed * (-1 if self.settings.invert_pitch else 1),
                              yaw * speed * (-1 if self.settings.invert_yaw else 1))
            self.jog_until = time.monotonic() + 0.2
            self.owner = client
            self.heartbeat_at = time.monotonic()
            write = [threading.Event(), None]
            self.jog_write = write
            self.control_wakeup.set()
            return write

    def renew_jog(self, client):
        with self.lock:
            now = time.monotonic()
            if self.owner != client or self.jog_until <= now:
                return False
            self.jog_until = now + 0.2
            self.heartbeat_at = now
            return True

    def release_jog(self, client):
        with self.lock:
            if self.owner == client and self.jog_until:
                self._stop_locked("Ручное управление остановлено")

    def set_home(self):
        with self.lock:
            self._stop_locked("Нулевая точка лимитов обновлена")
            if not self.board:
                raise ValueError("Подключите контроллер")
            self._read_telemetry_locked()
            self.home = {"pitch": self.angles["pitch"], "yaw": self.angles["yaw"]}
            self.log("Текущее положение принято за ноль программных лимитов")

    def calibrate_aim(self, aim_x_percent, aim_y_percent):
        with self.lock:
            values = self.settings.public()
            values.update(aim_x_percent=aim_x_percent, aim_y_percent=aim_y_percent)
            self.apply_settings(values)
            self.reason = "Поправка прицела сохранена. Наведение остановлено."
            self.log(self.reason)

    def apply_settings(self, values):
        with self.lock:
            self._stop_locked("Настройки применены. Наведение остановлено.")
            self.settings = MotionSettings(**values)
            path = ROOT / "panel_settings.json"
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(values, indent=2), encoding="utf-8")
            temporary.replace(path)
            self.log("Настройки наведения сохранены")

    def control_tick(self, now=None, dt=0.02):
        with self.lock:
            now = time.monotonic() if now is None else now
            if not self.board:
                return
            try:
                if self.board.motors_on is False and (self.active or self.jog_until):
                    self._stop_locked("Моторы выключены — наведение остановлено")
                if now - self.telemetry_at > 0.3:
                    self._stop_locked("Нет свежих углов от контроллера")
                    return
                if self.owner and now - self.heartbeat_at > 1.2:
                    self._stop_locked("Связь с окном управления потеряна")
                    self.log(self.reason, "warning")
                offsets = (self.angles["pitch"] - self.home["pitch"], self.angles["yaw"] - self.home["yaw"])
                pitch = yaw = 0.0
                following_frame = False
                if self.jog_until > now:
                    pitch, yaw = self.jog_rates
                    if (pitch > 0 and offsets[0] >= self.settings.pitch_limit - 1) or (pitch < 0 and offsets[0] <= -self.settings.pitch_limit + 1):
                        pitch = 0.0
                    if (yaw > 0 and offsets[1] >= self.settings.yaw_limit - 1) or (yaw < 0 and offsets[1] <= -self.settings.yaw_limit + 1):
                        yaw = 0.0
                elif self.jog_until:
                    self._stop_locked("Проверка направления завершена")
                elif self.active:
                    track = self.tracker.tracks.get(self.selected_id)
                    if self.camera_status != "live" or now - self.frame_at > self.tracker.max_age:
                        self._stop_locked("Камера не отдаёт свежие кадры")
                    elif not track or not self.tracker.ready(track) or now - track.yolo_at > self.tracker.max_age:
                        self.motion.reset()
                        self.reason = "Ожидаем возвращения выбранного шарика — подвес остановлен"
                    else:
                        capture_angles, _ = self._gimbal_at(track.seen_at)
                        _, gimbal_rates = self._gimbal_at(now)
                        pitch, yaw, ex, ey = self.motion.compute(
                            track.public(), self.dimensions, offsets, self.settings, dt, now=now,
                            frame_interval=1 / max(self.fps, 1) if self.fps else None,
                            capture_angles=capture_angles, gimbal_rates=gimbal_rates)
                        following_frame = bool(pitch or yaw)
                        self.error_px = {"x": ex, "y": ey}
                        if not following_frame and abs(ex) <= 1 and abs(ey) <= 1:
                            self.reason = ("Цель в точке прицеливания" if
                                           self.settings.aim_x_percent or self.settings.aim_y_percent
                                           else "Цель в центре")
                        elif self.motion.limited_axes:
                            parts = []
                            for axis in self.motion.limited_axes:
                                key = axis.lower()
                                limit = getattr(self.settings, key + "_limit")
                                offset = self.angles[key] - self.home[key]
                                parts.append(f"{axis}: {offset:+.1f}° / ±{limit:g}°")
                            self.reason = "Ограничение " + "; ".join(parts) + ". Цель ещё не в центре."
                        elif self.motion.braking_axes and abs(pitch) < 0.01 and abs(yaw) < 0.01:
                            self.reason = "Торможение перед точкой прицеливания"
                        elif self.motion.fall_mode_v2_active:
                            self.reason = "Падение v2: наведение без замедления у центра"
                        elif self.motion.lead_active and abs(ex) <= max(2.0, self.settings.deadband_px) and abs(ey) <= max(2.0, self.settings.deadband_px):
                            self.reason = "Прицел удерживается на скорости шарика"
                        else:
                            self.reason = "Наведение на центр выбранного шарика"
                # Re-arm firmware watchdog while connected and in serial control.
                if self.board.configured:
                    self.board.speed(pitch, yaw)
                    if (following_frame and self.frame_capture_timer is not None and
                            (self.auto_command_timing is None or
                             self.auto_command_timing["frame_number"] != self.frame_number)):
                        written = time.perf_counter()
                        self.auto_command_timing = {
                            "frame_number": self.frame_number,
                            "captured_at": self.frame_at,
                            "written_at": time.monotonic(),
                            "capture_to_write_ms": round((written - self.frame_capture_timer) * 1000, 1),
                            "tracker_to_write_ms": round((written - self.tracker_ready_timer) * 1000, 1),
                        }
                    if self.jog_write is not None and (pitch or yaw) and self.jog_until > now:
                        self.jog_write[1] = time.perf_counter()
                        self.jog_write[0].set()
                        self.jog_write = None
                if now - self.last_poll > 0.05:
                    self._read_telemetry_locked()
                if now - self.last_motor_poll > 0.5:
                    self.board.read_motor_state()
                    self.last_motor_poll = time.monotonic()
                self.command = {"pitch": pitch, "yaw": yaw}
            except Exception as error:
                self._stop_locked("Ошибка связи с контроллером")
                self.board_error = str(error)
                self.log(f"Связь с контроллером: {error}", "error")
                try:
                    self.board.close()
                except Exception:
                    pass
                self.board = None
                self.board_info = None

    def _control_loop(self):
        previous = time.monotonic()
        while not self.shutdown_event.is_set():
            self.control_wakeup.clear()
            started = time.monotonic()
            self.control_tick(started, started - previous)
            previous = started
            # React to a new detection instead of waiting for the next periodic tick.
            self.control_wakeup.wait(max(0, 0.02 - (time.monotonic() - started)))

    def start_camera(self, source=0):
        with self.lock:
            if self.camera_thread and self.camera_thread.is_alive():
                raise ValueError("Сначала остановите текущую камеру")
            self._stop_locked("Камера запускается")
            self.selected_id = None
            self.tracker.clear()
            self.camera_generation += 1
            generation = self.camera_generation
            self.camera_source = source
            self.camera_status = "starting"
            self.camera_error = None
            self.frame_b64 = None
            self.frame_pipeline_ms = {}
            self.fps = 0.0
            self.camera_rate = FrameRate()
            self.yolo_rate = FrameRate()
            self.publish_rate = FrameRate()
            self.camera_thread = threading.Thread(target=self._camera_loop, args=(source, generation),
                                                  name="balloon-camera", daemon=True)
            self.camera_thread.start()
            self.log(f"Запуск USB-камеры {source}")

    def stop_camera(self):
        with self.lock:
            self._stop_locked("Камера остановлена")
            self.camera_generation += 1
            self.camera_status = "off"
            self.selected_id = None
            self.tracker.clear()
            self.frame_b64 = None
            thread = self.camera_thread
        if thread and thread is not threading.current_thread():
            thread.join(timeout=3)

    def _camera_loop(self, source, generation):
        capture_stop = threading.Event()
        reader = None
        detector_worker = None
        encoder = None
        try:
            import cv2
            from .balloon_detector import BalloonDetector
            camera_rate, yolo_rate, publish_rate = self.camera_rate, self.yolo_rate, self.publish_rate
            config_path = ROOT / "camera_config.json"
            camera_config = json.loads(config_path.read_text(encoding="utf-8")).get(str(source), {}) if config_path.is_file() else {}
            from .camera_capture import configure_capture
            frames = queue.Queue(maxsize=1)
            capture_info = queue.Queue(maxsize=1)

            def capture():
                cap = cv2.VideoCapture(source, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
                output = capture_info
                try:
                    if not cap.isOpened():
                        raise RuntimeError(f"Камера {source} недоступна. Закройте другие программы с камерой.")
                    output.put(configure_capture(cap, camera_config))
                    output = frames
                    while not capture_stop.is_set():
                        ok, frame = cap.read()
                        if not ok or frame is None:
                            raise RuntimeError("Камера перестала отдавать кадры")
                        captured_at = time.monotonic()
                        capture_timer = time.perf_counter()
                        camera_rate.record(capture_timer)
                        publish_latest(output, (frame, captured_at, capture_timer))
                except Exception as error:
                    publish_latest(output, error)
                finally:
                    cap.release()

            reader = threading.Thread(target=capture, name="camera-capture", daemon=True)
            reader.start()
            try:
                info = capture_info.get(timeout=15)
            except queue.Empty:
                raise RuntimeError("Камера не завершила запуск за 15 секунд") from None
            if isinstance(info, Exception):
                raise info
            with self.lock:
                if generation != self.camera_generation:
                    return
                self.capture_info = info
            inference_size = int(camera_config.get("inference_size", 640))
            from .camera_geometry import center_crop_reference

            def encode_frame(frame):
                started = time.perf_counter()
                ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if not ok:
                    raise RuntimeError("Не удалось подготовить изображение камеры")
                payload = base64.b64encode(encoded).decode("ascii")
                return payload, (time.perf_counter() - started) * 1000

            encoder = ThreadPoolExecutor(max_workers=1, thread_name_prefix="camera-jpeg")
            yolo_in = queue.Queue(maxsize=1)
            yolo_out = queue.Queue(maxsize=1)
            crop = camera_config.get("center_crop_to_reference", False)

            def detect():
                try:
                    detector = BalloonDetector(ROOT, source, inference_size)
                    while not capture_stop.is_set():
                        try:
                            sample = yolo_in.get(timeout=0.2)
                        except queue.Empty:
                            continue
                        if isinstance(sample, Exception):
                            raise sample
                        frame, captured_at, anchors, capture_timer, threshold = sample
                        infer_start = time.perf_counter()
                        detections = detector.detect(frame, threshold)
                        completed = time.perf_counter()
                        yolo_rate.record(completed)
                        publish_latest(yolo_out, {
                            "stamp": captured_at,
                            "detections": detections,
                            "anchors": anchors,
                            "gray": cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
                            "device": detector.device_name,
                            "infer_ms": (completed - infer_start) * 1000,
                            "infer_start": infer_start,
                            "capture_timer": capture_timer,
                        })
                except Exception as error:
                    publish_latest(yolo_out, error)

            detector_worker = threading.Thread(target=detect, name="balloon-yolo", daemon=True)
            detector_worker.start()
            follower = PatchFollower()
            pending_jpeg = None
            last_b64 = None
            last_encode_ms = 0.0
            held = None
            while not self.shutdown_event.is_set():
                with self.lock:
                    if generation != self.camera_generation:
                        return
                try:
                    sample = frames.get(timeout=0.2)
                except queue.Empty:
                    continue
                if isinstance(sample, Exception):
                    raise sample
                frame, captured_at, capture_timer = sample
                if crop:
                    frame = center_crop_reference(frame)
                frame = frame.copy()
                height, width = frame.shape[:2]
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                if pending_jpeg is not None and pending_jpeg.done():
                    try:
                        last_b64, last_encode_ms = pending_jpeg.result()
                    except Exception:
                        last_b64 = None
                    pending_jpeg = None
                message = held
                held = None
                fresh = drain_latest(yolo_out)
                if isinstance(fresh, Exception):
                    raise fresh
                if fresh is not None:
                    message = fresh
                with self.lock:
                    if generation != self.camera_generation:
                        return
                    absorbed = False
                    if message is not None:
                        absorbed = apply_yolo(
                            self.tracker, follower, message.get("gray"), message["detections"],
                            message["anchors"], captured_at)
                        self.inference_ms = message["infer_ms"]
                        if message["device"] != self.device:
                            self.device = message["device"]
                            self.log(f"Детектор: {self.device}")
                    followed = follow_established(self.tracker, follower, gray, captured_at)
                    anchors = {
                        track.id: center(track.box)
                        for track in self.tracker.tracks.values()
                        if track.visible and captured_at - track.yolo_at <= self.tracker.max_age
                    }
                    threshold = self.settings.confidence
                    ready = time.perf_counter()
                    self.frame_capture_timer = capture_timer
                    self.tracker_ready_timer = ready
                    self.dimensions = (width, height)
                    self.frame_at = captured_at
                    self.frame_number += 1
                    if last_b64 is not None:
                        self.frame_b64 = last_b64
                    pipeline = dict(self.frame_pipeline_ms)
                    pipeline["encode"] = round(last_encode_ms, 1)
                    pipeline["capture_to_tracker"] = round((ready - capture_timer) * 1000, 1)
                    if message is not None:
                        pipeline["capture_to_inference"] = round(
                            (message["infer_start"] - message["capture_timer"]) * 1000, 1)
                    self.frame_pipeline_ms = pipeline
                    publish_rate.record(ready)
                    self.fps = publish_rate.value()
                    if self.camera_status != "live":
                        self.log(f"Камера {source}: {width}×{height}, слежение по кадрам камеры")
                    self.camera_status = "live"
                    if self.active:
                        self.control_wakeup.set()
                publish_latest(yolo_in, (frame, captured_at, anchors, capture_timer, threshold))
                extra = drain_latest(yolo_out)
                if isinstance(extra, Exception):
                    raise extra
                if extra is not None and extra["stamp"] == captured_at and not absorbed and not followed:
                    with self.lock:
                        if generation != self.camera_generation:
                            return
                        # This result is already in this frame's pixels. Do not shift it.
                        self.tracker.update(extra["detections"], captured_at)
                        _seed_updated(follower, gray, self.tracker, captured_at)
                        follower.drop_except(set(self.tracker.tracks))
                        self.inference_ms = extra["infer_ms"]
                        self.device = extra["device"]
                        self.tracker_ready_timer = time.perf_counter()
                        if self.active:
                            self.control_wakeup.set()
                elif extra is not None:
                    held = extra
                if pending_jpeg is None:
                    pending_jpeg = encoder.submit(encode_frame, frame)
        except Exception as error:
            with self.lock:
                if generation == self.camera_generation:
                    self.camera_status = "error"
                    self.camera_error = str(error)
                    self._stop_locked("Ошибка камеры — наведение остановлено")
                    self.log(str(error), "error")
        finally:
            capture_stop.set()
            if detector_worker:
                detector_worker.join(timeout=2)
            if encoder:
                encoder.shutdown(cancel_futures=True)
            if reader:
                reader.join(timeout=2)

    def snapshot(self, with_frame=False):
        with self.lock:
            now = time.monotonic()
            tracks = self.tracker.confirmed(now) if self.camera_status == "live" and now - self.frame_at <= self.tracker.max_age else []
            target = next((track for track in tracks if track["id"] == self.selected_id), None)
            if target:
                cx, cy = target["center"]
                ax, ay = aim_point(self.dimensions, self.settings)
                error = {"x": cx - ax, "y": cy - ay}
            else:
                error = {"x": None, "y": None}
            state = {"camera": {**self.capture_info, "status": self.camera_status, "error": self.camera_error,
                                "source": self.camera_source, "width": self.dimensions[0], "height": self.dimensions[1],
                                "fps": round(self.publish_rate.value(), 1),
                                "capture_fps": round(self.camera_rate.value(), 1),
                                "yolo_fps": round(self.yolo_rate.value(), 1),
                                "inference_ms": round(self.inference_ms, 1), "device": self.device,
                                "frame_age_ms": round((now - self.frame_at) * 1000) if self.frame_at else None,
                                "pipeline_ms": self.frame_pipeline_ms.copy()},
                     "controller": {"connected": self.board is not None, "info": self.board_info,
                                    "motors_enabled": self.board.motors_on if self.board and now - self.board.motors_at < 1.5 else None,
                                    "error": self.board_error, "angles": self.angles.copy(),
                                    "angles_received_at": self.telemetry_at or None,
                                    "offsets": {key: self.angles[key] - self.home[key] for key in ("pitch", "yaw")},
                                    "watchdog_configured": bool(self.board and self.board.configured)},
                     "tracking": {"active": self.active, "selected_id": self.selected_id, "target": target,
                                  "command_timing": self.auto_command_timing,
                                  "error_px": error, "command": self.command.copy(), "reason": self.reason,
                                  "limited_axes": self.motion.limited_axes[:],
                                  "confirmations": self.tracker.confirmations},
                     "tracks": copy.deepcopy(tracks), "settings": self.settings.public(),
                     "events": list(self.events), "frame_number": self.frame_number}
            if with_frame:
                state["frame"] = self.frame_b64
            return state

    def close(self):
        self.shutdown_event.set()
        self.stop_camera()
        self.disconnect()
        if self.control_thread.is_alive():
            self.control_thread.join(timeout=2)
