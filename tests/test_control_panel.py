import math
import struct
import time

import pytest

from control_panel.engine import Engine
from control_panel.sbgc import (CONTROL, CONTROL_CONFIG, GET_ANGLES,
                                MOTORS_ON, MOTORS_OFF, REALTIME_DATA_3,
                                SET_ADJ_VARS, SPEED_UNIT,
                                PacketParser, SimpleBGC, acceleration_payload,
                                control_config_payload, firmware_name, packet, speed_payload)
from control_panel.tracking import MotionControl, MotionSettings, Tracker


def detection(box=(440, 200, 470, 230), confidence=0.8):
    return {"box": list(box), "confidence": confidence}


def test_official_crc_reference_vector():
    assert packet(86, b"\0\0").hex() == "245602580000e613"
    assert packet(82, b"\x01", version=1).hex() == "3e5201530101"


def test_parser_recovers_from_noise_corruption_and_partial_reads():
    parser = PacketParser()
    broken = bytearray(packet(73, b"bad"))
    broken[-1] ^= 1
    good = packet(73, b"actual angles")
    assert parser.feed(b"noise" + broken + good[:5]) == []
    assert parser.feed(good[5:]) == [(73, b"actual angles")]
    assert parser.errors > 0
    assert parser.feed(packet(86, b"v1", 1)) == [(86, b"v1")]


def test_control_axis_order_and_stop_packet():
    modes_and_axes = struct.unpack("<BBBhhhhhh", speed_payload(-3, 6))
    assert modes_and_axes[:3] == (0, 1, 1)  # Roll released, Pitch/Yaw speed.
    assert modes_and_axes[3:5] == (0, 0)
    assert modes_and_axes[5] < 0 and modes_and_axes[7] > 0
    assert struct.unpack("<BBBhhhhhh", speed_payload(0, 0))[3:] == (0,) * 6
    packed = struct.unpack("<BBBhhhhhh", speed_payload(120, -120))
    assert packed[5] == 983 and packed[7] == -983
    maximum = struct.unpack("<BBBhhhhhh", speed_payload(240, -240))
    assert maximum[5] == 1966 and maximum[7] == -1966
    for bad in (float("nan"), float("inf"), 241):
        with pytest.raises(ValueError):
            speed_payload(bad, 0)


def test_watchdog_config_uses_270b0_fields_only():
    payload = control_config_payload()
    assert len(payload) == 41
    assert struct.unpack_from("<H", payload, 0)[0] == 500
    assert payload[2:7] == bytes(5)  # Keep channel priorities.
    for offset in (7, 14, 21):
        assert payload[offset:offset + 7] == bytes(7)  # LPF 0, acceleration left at 0.
    assert struct.unpack_from("<H", payload, 29)[0] == 1
    assert payload[31:] == bytes(10)  # No 2.72+ Euler options.
    assert firmware_name(2700) == "2.70b0"
    explicit = control_config_payload(acceleration_dps2=400)
    for offset in (10, 17, 24):
        assert struct.unpack_from("<H", explicit, offset)[0] == 400
    assert explicit[7] == explicit[8] == 0


class FakeSerial:
    def __init__(self, *args, **kwargs):
        self.incoming = bytearray()
        self.parser = PacketParser()
        self.commands = []
        self.closed = False
        self.confirm_config = True
        self.motors_enabled = True
        self.apply_motor_commands = True

    @property
    def in_waiting(self):
        return len(self.incoming)

    def write(self, data):
        for command, payload in self.parser.feed(data):
            self.commands.append((command, payload))
            if command == 86:
                self.incoming.extend(packet(86, struct.pack("<BHB", 30, 2700, 0)))
            elif command == GET_ANGLES:
                self.incoming.extend(packet(GET_ANGLES, struct.pack("<9h", 10, 11, 12, -100, 0, 0, -1000, 0, 0)))
            elif command == CONTROL_CONFIG and self.confirm_config:
                self.incoming.extend(packet(CONTROL, bytes((CONTROL_CONFIG,))))
            elif command == SET_ADJ_VARS and self.confirm_config:
                self.incoming.extend(packet(CONTROL, bytes((SET_ADJ_VARS,))))
            elif command == REALTIME_DATA_3:
                state = bytearray(63)
                state[57] = 1 if self.motors_enabled else 0
                self.incoming.extend(packet(REALTIME_DATA_3, state))
            elif command in (MOTORS_ON, MOTORS_OFF):
                if self.apply_motor_commands:
                    self.motors_enabled = command == MOTORS_ON
                self.incoming.extend(packet(CONTROL, bytes((command,))))
        return len(data)

    def read(self, length):
        data = bytes(self.incoming[:length])
        del self.incoming[:length]
        return data

    def close(self):
        self.closed = True


def test_real_transport_connect_is_read_only_and_arm_requires_config_ack(monkeypatch):
    import serial
    fake = FakeSerial()
    monkeypatch.setattr(serial, "Serial", lambda **kwargs: fake)
    board = SimpleBGC("COM_TEST")
    assert [command for command, _ in fake.commands] == [86, GET_ANGLES]
    assert board.info["firmware"] == "2.70b0"
    assert board.angles.pitch < 0 and board.angles.yaw < 0
    assert board.angles.roll_rate == pytest.approx(12 * SPEED_UNIT)
    assert board.angles.pitch_rate == pytest.approx(0)
    assert board.angles.yaw_rate == pytest.approx(0)
    with pytest.raises(RuntimeError):
        board.speed(1, 1)
    board.configure()
    board.speed(2, -2)
    board.close()
    assert fake.closed
    assert fake.commands[-1] == (CONTROL, speed_payload(0, 0))


def test_failed_watchdog_confirmation_never_allows_movement(monkeypatch):
    import serial
    fake = FakeSerial()
    fake.confirm_config = False
    monkeypatch.setattr(serial, "Serial", lambda **kwargs: fake)
    board = SimpleBGC("COM_TEST")
    with pytest.raises(TimeoutError):
        board.configure()
    with pytest.raises(RuntimeError):
        board.speed(3, 4)
    board.close()
    assert all(command != CONTROL for command, payload in fake.commands)


def test_old_firmware_sets_acceleration_outside_the_config_packet(monkeypatch):
    import serial
    fake = FakeSerial()
    monkeypatch.setattr(serial, "Serial", lambda **kwargs: fake)
    board = SimpleBGC("COM_TEST")
    board.configure(400)
    config = next(payload for command, payload in fake.commands if command == CONTROL_CONFIG)
    assert struct.unpack_from("<H", config, 10)[0] == 0
    adjustment = next(payload for command, payload in fake.commands if command == SET_ADJ_VARS)
    assert adjustment == acceleration_payload(400)
    board.info["firmware_number"] = 2701
    fake.commands.clear()
    board.configure(400)
    config = next(payload for command, payload in fake.commands if command == CONTROL_CONFIG)
    assert struct.unpack_from("<H", config, 10)[0] == 400
    assert all(command != SET_ADJ_VARS for command, _ in fake.commands)
    board.close()


def test_close_balloon_keeps_one_box_and_a_separate_distant_one():
    from control_panel.balloon_detector import fuse_balloon_boxes

    coarse = [{"box": [400, 200, 1000, 800], "confidence": 0.8}]
    fine = [
        {"box": [520, 320, 590, 390], "confidence": 0.98},
        {"box": [180, 360, 250, 440], "confidence": 0.8},
        {"box": [1180, 40, 1420, 300], "confidence": 0.7},
    ]
    fused = fuse_balloon_boxes(coarse, fine, (1080, 1440))
    assert [item["box"] for item in fused] == [
        [400, 200, 1000, 800],
        [1180, 40, 1420, 300],
    ]


def test_no_close_balloon_leaves_the_fine_detections():
    from control_panel.balloon_detector import fuse_balloon_boxes

    fine = [{"box": [10, 10, 50, 50], "confidence": 0.6},
            {"box": [400, 200, 470, 280], "confidence": 0.9}]
    assert fuse_balloon_boxes([], fine, (1080, 1440)) == fine
    wide = [{"box": [100, 400, 900, 520], "confidence": 0.6}]
    assert fuse_balloon_boxes(wide, fine, (1080, 1440)) == fine


def test_single_frame_false_positive_is_never_confirmed():
    tracker = Tracker()
    assert tracker.update([detection()], 1) == []
    assert tracker.update([], 1.04) == []
    assert tracker.update([detection()], 1.08) == []
    assert tracker.update([detection()], 1.12) == []
    confirmed = tracker.update([detection()], 1.16)
    assert len(confirmed) == 1
    assert confirmed[0]["streak"] == 3


def test_track_is_not_reassigned_to_distant_balloon_after_loss():
    tracker = Tracker()
    for t in (1, 1.03, 1.06):
        tracker.update([detection()], t)
    selected = tracker.confirmed(1.06)[0]["id"]
    old_box = list(tracker.tracks[selected].box)
    tracker.update([detection((50, 50, 80, 80))], 1.09)
    assert tracker.tracks[selected].visible
    assert tracker.tracks[selected].box == old_box
    assert any(key != selected for key in tracker.tracks)


def test_motion_direction_deadband_speed_and_acceleration():
    settings = MotionSettings()
    motion = MotionControl()
    target = {"box": [450, 100, 470, 120]}
    pitch, yaw, ex, ey = motion.compute(target, (640, 480), (0, 0), settings, 0.02)
    assert pitch > 0 and yaw > 0
    assert pitch <= 0.5 and yaw <= 0.5
    motion.reset()
    pitch, yaw, _, _ = motion.compute({"box": [315, 235, 325, 245]}, (640, 480), (0, 0), settings, 0.02)
    assert pitch == yaw == 0
    for _ in range(200):
        pitch, yaw, _, _ = motion.compute(target, (640, 480), (0, 0), settings, 0.02)
    assert max(abs(pitch), abs(yaw)) <= settings.max_speed


def _steady_speed(error_px, axis, settings):
    motion = MotionControl()
    x, y = (320 + error_px, 240) if axis == "yaw" else (320, 240 - error_px)
    target = {"id": 1, "box": [x - 5, y - 5, x + 5, y + 5]}
    command = 0.0
    for step in range(40):
        stamp = step * 0.033
        pitch, yaw, _, _ = motion.compute(
            {**target, "observed_at": stamp}, (640, 480), (0, 0), settings, 0.02, now=stamp,
            capture_angles=(0, 0), gimbal_rates=(0, 0))
        command = yaw if axis == "yaw" else pitch
    return command


def test_follow_speed_uses_stopping_distance_and_one_pixel_zone():
    settings = MotionSettings(max_speed=30, acceleration=60, horizontal_fov=65)
    pixels_per_degree = 640 / 65

    def expected(error_px):
        if abs(error_px) <= 1:
            return 0.0
        error_deg = error_px / pixels_per_degree
        closing = min(30.0, math.sqrt(2 * 60 * abs(error_deg)))
        return math.copysign(closing, error_deg)

    for axis in ("yaw", "pitch"):
        for error_px in (100, 20, 8, 7, 1, 0, -100):
            assert _steady_speed(error_px, axis, settings) == pytest.approx(expected(error_px), abs=0.15)
        assert _steady_speed(400, axis, settings) <= 30


def test_crossing_ramps_through_zero_instead_of_snapping():
    settings = MotionSettings(max_speed=30, acceleration=10, horizontal_fov=65)
    motion = MotionControl()
    motion.compute(
        {"id": 1, "observed_at": 1.0, "box": [290, 260, 300, 270]},
        (640, 480), (0, 0), settings, 0.02, now=1.0, capture_angles=(0, 0), gimbal_rates=(0, 0))
    motion.yaw_speed = motion.pitch_speed = 30
    pitch, yaw, _, _ = motion.compute(
        {"id": 1, "observed_at": 1.033, "box": [290, 260, 300, 270]},
        (640, 480), (0, 0), settings, 0.02, now=1.033, capture_angles=(0, 0), gimbal_rates=(0, 0))
    assert pitch == pytest.approx(29.8, abs=0.05)
    assert yaw == pytest.approx(29.8, abs=0.05)
    for step in range(1, 180):
        stamp = 1.0 + step * 0.033
        pitch, yaw, _, _ = motion.compute(
            {"id": 1, "observed_at": stamp, "box": [290, 260, 300, 270]},
            (640, 480), (0, 0), settings, 0.02, now=stamp, capture_angles=(0, 0), gimbal_rates=(0, 0))
    assert pitch < 0 and yaw < 0
    stopped = MotionControl()
    stopped.compute(
        {"id": 1, "observed_at": 1.0, "box": [315, 235, 325, 245]},
        (640, 480), (0, 0), settings, 0.02, now=1.0, capture_angles=(0, 0), gimbal_rates=(0, 0))
    stopped.yaw_speed = stopped.pitch_speed = 30
    pitch, yaw, _, _ = stopped.compute(
        {"id": 1, "observed_at": 1.033, "box": [315, 235, 325, 245]},
        (640, 480), (0, 0), settings, 0.02, now=1.033, capture_angles=(0, 0), gimbal_rates=(0, 0))
    assert pitch == pytest.approx(29.8, abs=0.05)
    assert yaw == pytest.approx(29.8, abs=0.05)


def _plant(settings, balloon_yaw, balloon_pitch=0.0, seconds=6.0, dt=0.02,
           frame_dt=0.05, delay=0.0, width=640, height=480):
    """Balloon angle is fixed or callable. The gimbal rate is the ramped command."""
    motion = MotionControl()
    pixels_per_degree = width / settings.horizontal_fov
    yaw = pitch = 0.0
    yaw_rate = pitch_rate = 0.0
    samples = [(0.0, 0.0, 0.0, 0.0, 0.0)]
    errors = []
    commands = []
    last_frame = -1.0
    frame = None
    steps = int(round(seconds / dt))
    for step in range(steps):
        now = step * dt
        if frame is None or now - last_frame >= frame_dt - 1e-9:
            last_frame = now
            stamp = max(0.0, now - delay)
            observed = samples[0]
            for sample in samples:
                if sample[0] <= stamp + 1e-9:
                    observed = sample
                else:
                    break
            stamp = observed[0]
            target_yaw = balloon_yaw(stamp) if callable(balloon_yaw) else balloon_yaw
            target_pitch = balloon_pitch(stamp) if callable(balloon_pitch) else balloon_pitch
            error_x = (target_yaw - observed[2]) * pixels_per_degree
            error_y = (observed[1] - target_pitch) * pixels_per_degree
            frame = {
                "id": 1,
                "observed_at": stamp,
                "box": [width / 2 + error_x - 4, height / 2 + error_y - 4,
                        width / 2 + error_x + 4, height / 2 + error_y + 4],
                "capture": (observed[1], observed[2]),
                "rates": (observed[3], observed[4]),
            }
        pitch_command, yaw_command, _, _ = motion.compute(
            frame, (width, height), (pitch, yaw), settings, dt, now=now,
            capture_angles=frame["capture"], gimbal_rates=(pitch_rate, yaw_rate))
        yaw_rate, pitch_rate = yaw_command, pitch_command
        yaw += yaw_rate * dt
        pitch += pitch_rate * dt
        samples.append((now + dt, pitch, yaw, pitch_rate, yaw_rate))
        current_yaw = balloon_yaw(now) if callable(balloon_yaw) else balloon_yaw
        current_pitch = balloon_pitch(now) if callable(balloon_pitch) else balloon_pitch
        errors.append((current_yaw - yaw, current_pitch - pitch))
        commands.append((pitch_command, yaw_command))
    return errors, commands


@pytest.mark.parametrize("initial_error", [10, -10])
@pytest.mark.parametrize("acceleration", [40, 80])
def test_delayed_frames_settle_on_a_still_balloon(initial_error, acceleration):
    settings = MotionSettings(max_speed=40, acceleration=acceleration, yaw_limit=120,
                              pitch_limit=75, horizontal_fov=65)
    errors, _ = _plant(settings, initial_error, seconds=8, delay=0.16, frame_dt=0.05)
    assert max(abs(error[0]) for error in errors[-50:]) < 0.25


def test_limits_block_outward_motion_but_allow_return_and_inversion():
    settings = MotionSettings()
    motion = MotionControl()
    target = {"box": [450, 100, 470, 120]}
    pitch, yaw, _, _ = motion.compute(target, (640,480), (30,45), settings, 0.02)
    assert pitch == yaw == 0
    settings.invert_pitch = settings.invert_yaw = True
    pitch, yaw, _, _ = motion.compute(target, (640,480), (30,45), settings, 0.02)
    assert pitch < 0 and yaw < 0


def test_repeated_tick_keeps_the_rate_and_a_new_target_starts_from_rest():
    settings = MotionSettings(max_speed=30, acceleration=40, horizontal_fov=65)
    motion = MotionControl()

    def target(error, stamp, identity=1):
        return {"id": identity, "observed_at": stamp, "box": [315 + error, 235, 325 + error, 245]}

    motion.compute(target(100, 1.0), (640, 480), (0, 0), settings, 0.02, now=1.0,
                   capture_angles=(0, 0), gimbal_rates=(0, 0))
    _, _, ex, _ = motion.compute(target(40, 1.1), (640, 480), (0, 0), settings, 0.02, now=1.1,
                                 capture_angles=(0, 0), gimbal_rates=(0, 0))
    assert ex == 40
    rate = motion.balloon_rate[1]
    assert rate < 0
    motion.compute(target(40, 1.1), (640, 480), (0, 0), settings, 0.02, now=1.1,
                   capture_angles=(0, 0), gimbal_rates=(0, 0))
    assert motion.balloon_rate[1] == pytest.approx(rate)
    _, yaw, _, _ = motion.compute(target(40, 1.13, identity=2), (640, 480), (0, 0), settings, 0.02, now=1.13,
                                  capture_angles=(0, 0), gimbal_rates=(0, 0))
    assert yaw > 0
    assert abs(motion.balloon_rate[1]) < 1


@pytest.mark.parametrize("delay", [0.08, 0.16, 0.24])
@pytest.mark.parametrize("initial_error", [-12, 12])
def test_approach_settles_from_the_measured_gimbal_rate(delay, initial_error):
    settings = MotionSettings(max_speed=40, acceleration=80, yaw_limit=120, pitch_limit=75, horizontal_fov=65)
    errors, _ = _plant(settings, initial_error, seconds=8, delay=delay, frame_dt=0.05)
    assert max(abs(error[0]) for error in errors[-80:]) < 0.25


def _image_target(error_x, error_y, stamp, width=640, height=480):
    return {'id': 1, 'observed_at': stamp,
            'box': [width / 2 + error_x - 4, height / 2 + error_y - 4,
                    width / 2 + error_x + 4, height / 2 + error_y + 4]}


def test_constant_speed_target_settles_on_the_aim():
    settings = MotionSettings(max_speed=40, acceleration=80, yaw_limit=120, pitch_limit=75, horizontal_fov=65)
    errors, commands = _plant(settings, lambda t: 12.0 * t, seconds=5, frame_dt=0.05)
    assert abs(errors[-1][0]) < 0.5
    assert abs(commands[-1][1] - 12.0) < 4


def test_downward_constant_speed_settles_on_the_aim():
    settings = MotionSettings(max_speed=40, acceleration=80, yaw_limit=120, pitch_limit=75, horizontal_fov=65)
    errors, commands = _plant(settings, 0.0, lambda t: -10.0 * t, seconds=5, frame_dt=0.05)
    assert abs(errors[-1][1]) < 0.5
    assert abs(commands[-1][0] + 10.0) < 4


def test_repeated_stamp_does_not_invent_a_rate():
    settings = MotionSettings(max_speed=40, acceleration=80, horizontal_fov=65)
    motion = MotionControl()
    target = _image_target(100, 0, 1.0)
    first = None
    for _ in range(40):
        motion.compute(target, (640, 480), (0, 0), settings, 0.02, now=1.05,
                       capture_angles=(0, 0), gimbal_rates=(0, 0))
        if first is None:
            first = motion.balloon_rate[1]
    assert abs(motion.balloon_rate[1]) < 0.5
    assert motion.balloon_rate[1] == pytest.approx(first)


def test_opening_target_keeps_a_rate_until_the_coast_expires():
    settings = MotionSettings(max_speed=40, acceleration=400, horizontal_fov=65)
    motion = MotionControl()
    motion.compute(_image_target(30, 0, 1.0), (640, 480), (0, 0), settings, 0.02, now=1.0,
                   capture_angles=(0, 0), gimbal_rates=(0, 0))
    for _ in range(8):
        _, fresh, _, _ = motion.compute(_image_target(50, 0, 1.1), (640, 480), (0, 0), settings, 0.02, now=1.1,
                                        capture_angles=(0, 0), gimbal_rates=(0, 0))
    assert motion.balloon_rate[1] > 0
    assert fresh > 0
    _, later, _, _ = motion.compute(_image_target(50, 0, 1.1), (640, 480), (0, 0), settings, 0.02, now=1.18,
                                    capture_angles=(0, 0), gimbal_rates=(0, 0))
    assert later > 0
    assert motion.balloon_rate[1] > 0
    _, stopped, _, _ = motion.compute(_image_target(50, 0, 1.1), (640, 480), (0, 0), settings, 0.02, now=1.8,
                                      capture_angles=(0, 0), gimbal_rates=(0, 0))
    assert stopped == 0
    assert motion.balloon_rate == [0.0, 0.0]


def test_tracker_public_includes_image_velocity():
    tracker = Tracker()
    tracker.update([detection((400, 200, 440, 240))], 1.0)
    tracker.update([detection((410, 204, 450, 244))], 1.05)
    track = next(iter(tracker.tracks.values()))
    public = track.public()
    assert public["vx"] == pytest.approx(100, rel=0.01)
    assert public["vy"] == pytest.approx(40, rel=0.01)
    assert public["observed_at"] == 1.05


def test_raw_box_speed_does_not_change_the_command():
    settings = MotionSettings(max_speed=40, acceleration=400, horizontal_fov=65)
    measured = _image_target(20, 0, 1.0)
    with_speed = {**measured, "vx": 200.0, "vy": 40.0}
    plain = MotionControl()
    tagged = MotionControl()
    yaw_plain = yaw_tagged = 0.0
    for _ in range(10):
        _, yaw_plain, _, _ = plain.compute(measured, (640, 480), (0, 0), settings, 0.02, now=1.05,
                                           capture_angles=(0, 0), gimbal_rates=(0, 0))
        _, yaw_tagged, _, _ = tagged.compute(with_speed, (640, 480), (0, 0), settings, 0.02, now=1.05,
                                             capture_angles=(0, 0), gimbal_rates=(0, 0))
    assert yaw_plain == pytest.approx(yaw_tagged)


def test_filtered_motion_can_lead_past_the_measured_side():
    settings = MotionSettings(max_speed=40, acceleration=80, horizontal_fov=65)
    motion = MotionControl()
    pixels_per_degree = 640 / 65
    yaw = 0.0
    error_x = None
    for step in range(6):
        stamp = 1.0 + step * 0.033
        angle = 4.0 - 15.0 * (stamp - 1.0)
        error_x = angle * pixels_per_degree
        _, yaw, _, _ = motion.compute(
            _image_target(error_x, 0, stamp), (640, 480), (0, 0), settings, 0.02, now=stamp,
            capture_angles=(0, 0), gimbal_rates=(0, 0))
    assert error_x > 1
    assert motion.balloon_rate[1] < -8
    for _ in range(20):
        _, yaw, _, _ = motion.compute(
            _image_target(error_x, 0, stamp), (640, 480), (0, 0), settings, 0.02, now=stamp + 0.02,
            capture_angles=(0, 0), gimbal_rates=(0, 0))
    assert yaw < 0


@pytest.fixture
def engine(tmp_path, monkeypatch):
    import control_panel.engine as module
    monkeypatch.setattr(module, "ROOT", tmp_path)
    instance = Engine()
    yield instance
    instance.close()


def ready_engine(engine):
    engine.connect(simulated=True)
    now = time.monotonic()
    engine.camera_status = "live"
    engine.frame_at = now
    for instant in (now-0.06, now-0.03, now):
        engine.tracker.update([detection()], instant)
    selected = engine.tracker.confirmed(now)[0]["id"]
    engine.select(selected)
    engine.arm("test-client-123")
    engine.control_tick(dt=0.02)
    return selected


def test_loss_stops_motion_without_switching_to_another_target(engine):
    selected = ready_engine(engine)
    assert engine.command["yaw"] > 0
    now = time.monotonic()
    engine.tracker.update([detection((20, 20, 40, 40))], now)
    engine.frame_at = now
    engine.telemetry_at = now
    engine.last_poll = now
    engine.control_tick(now=now, dt=0.02)
    assert engine.selected_id == selected
    assert engine.tracker.tracks[selected].visible
    assert engine.active
    assert engine.command["yaw"] > 0
    later = now + 0.7
    engine.frame_at = later
    engine.telemetry_at = later
    engine.last_poll = later
    engine.heartbeat_at = later
    engine.control_tick(now=later, dt=0.02)
    assert engine.active
    assert engine.selected_id == selected
    assert engine.command == {"pitch": 0.0, "yaw": 0.0}


def test_following_waits_for_selected_balloon_after_one_second(engine, monkeypatch):
    clock = [time.monotonic()]
    monkeypatch.setattr(time, 'monotonic', lambda: clock[0])
    engine.connect(simulated=True)
    engine.camera_status = 'live'
    client = 'test-client-123'

    def balloon(x):
        return detection((x, 200, x + 30, 230))

    def frame(items, interval=.033):
        clock[0] += interval
        engine.frame_at = clock[0]
        engine.tracker.update(items, clock[0])
        engine.heartbeat(client)
        engine.control_tick()

    for _ in range(3):
        frame([balloon(140), balloon(430)])
    selected = engine.tracker.confirmed(clock[0])[1]['id']
    engine.select(selected)
    engine.arm(client)
    for _ in range(10):
        frame([], .10)
    assert engine.active and engine.selected_id == selected
    assert not engine.tracker.tracks[selected].visible
    assert engine.command == {'pitch': 0, 'yaw': 0}

    for _ in range(3):
        frame([balloon(210)])
    assert engine.snapshot()['tracking']['target'] is None
    assert engine.command == {'pitch': 0, 'yaw': 0}

    frame([balloon(500), balloon(210)])
    assert engine.command == {'pitch': 0, 'yaw': 0}
    frame([balloon(210), balloon(500)])
    assert engine.active and engine.selected_id == selected
    assert engine.snapshot()['tracking']['target']['id'] == selected
    assert engine.command['yaw'] > 0


def test_displayed_error_is_relative_to_calibrated_aim(engine):
    ready_engine(engine)
    target=engine.snapshot()['tracking']['target']
    x,y=target['center']
    engine.settings.aim_x_percent=(x/engine.dimensions[0]-.5)*100
    engine.settings.aim_y_percent=(y/engine.dimensions[1]-.5)*100
    error=engine.snapshot()['tracking']['error_px']
    assert error['x']==pytest.approx(0)
    assert error['y']==pytest.approx(0)


@pytest.mark.parametrize("failure", ["heartbeat", "camera"])
def test_heartbeat_and_camera_freshness_disarm(engine, failure):
    ready_engine(engine)
    if failure == "heartbeat":
        engine.heartbeat_at = time.monotonic() - 2
    else:
        engine.frame_at = time.monotonic() - 1
    engine.control_tick(dt=0.02)
    assert not engine.active
    assert engine.command == {"pitch": 0, "yaw": 0}
    assert engine.board.commands[-1] == (0, 0)


def test_stop_is_immediate_and_wrong_tab_cannot_renew_lease(engine):
    ready_engine(engine)
    previous = engine.heartbeat_at
    engine.heartbeat("other-client")
    assert engine.heartbeat_at == previous
    engine.stop()
    engine.control_tick(dt=0.02)
    assert not engine.active
    assert engine.board.commands[-1] == (0, 0)


def test_manual_impulse_expires_without_browser_input(engine):
    engine.connect(simulated=True)
    engine.jog(0, 1, "test-client-123")
    engine.control_tick()
    assert engine.command["yaw"] > 0
    engine.jog_until = time.monotonic() - 0.01
    engine.control_tick()
    assert engine.command["yaw"] == 0
    assert engine.owner is None


def test_telemetry_failure_disconnects_and_stops(engine, monkeypatch):
    ready_engine(engine)
    def broken_read():
        raise TimeoutError("Board unplugged")
    monkeypatch.setattr(engine.board, "read_angles", broken_read)
    engine.last_poll = 0
    engine.control_tick()
    assert not engine.active
    assert engine.board is None
    assert engine.command == {"pitch": 0, "yaw": 0}


def test_web_api_permissions_threshold_and_selected_target_flow(engine):
    from fastapi.testclient import TestClient
    from control_panel.server import create_app
    app = create_app(engine=engine, autostart_camera=False)
    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        assert client.post("/api/connect", json={"simulated": True}).status_code == 403
        client.headers["X-Control-Token"] = app.state.control_token
        assert client.post("/api/connect", json={"simulated": True}).status_code == 200
        assert client.post("/api/settings", json={"confidence": .34}).status_code == 422
        assert client.post("/api/start", json={"client":"test-client-123"}).status_code == 409
        now = time.monotonic()
        with engine.lock:
            engine.camera_status = "live"
            engine.frame_at = now
            for instant in (now-.06,now-.03,now):
                engine.tracker.update([detection()],instant)
            target = engine.tracker.confirmed(now)[0]["id"]
        assert client.post("/api/target",json={"track_id":target}).status_code == 200
        assert client.post("/api/start",json={"client":"test-client-123"}).status_code == 200
        assert client.post("/api/stop",json={}).json()["tracking"]["active"] is False
        assert client.post("/api/stop",headers={"Sec-Fetch-Site":"cross-site"},json={}).status_code == 403
        assert client.get("/api/state",headers={"Host":"evil.example"}).status_code == 400


def test_settings_reject_nonfinite_values():
    from pydantic import ValidationError
    from control_panel.schemas import SettingsInput
    for value in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValidationError):
            SettingsInput(max_speed=value)


def test_calibrated_aim_tracks_spot_instead_of_camera_center_at_any_resolution():
    settings = MotionSettings(deadband_px=2, aim_x_percent=5, aim_y_percent=10)
    for width, height in ((640, 480), (1280, 960)):
        motion = MotionControl()
        x, y = width * .55, height * .60
        target = {'box': [x-5, y-5, x+5, y+5]}
        pitch, yaw, ex, ey = motion.compute(target, (width,height), (0,0), settings, .02)
        assert ex == pytest.approx(0)
        assert ey == pytest.approx(0)
        assert pitch == yaw == 0
        _, _, ex, ey = motion.compute({'box':[width/2-5,height/2-5,width/2+5,height/2+5]},
                                     (width,height), (0,0), settings, .02)
        assert ex == pytest.approx(-width*.05)
        assert ey == pytest.approx(-height*.10)


def test_calibration_stops_motion_preserves_limits_and_rejects_invalid_spots(engine):
    from fastapi.testclient import TestClient
    from control_panel.server import create_app
    app = create_app(engine=engine, autostart_camera=False)
    with TestClient(app) as client:
        ready_engine(engine)
        previous = engine.settings.public()
        assert client.post('/api/calibration',json={'aim_x_percent':1,'aim_y_percent':3}).status_code == 403
        client.headers['X-Control-Token'] = app.state.control_token
        assert client.post('/api/calibration',json={'aim_x_percent':41,'aim_y_percent':0}).status_code == 422
        result = client.post('/api/calibration',json={'aim_x_percent':1,'aim_y_percent':3})
        assert result.status_code == 200
        assert result.json()['tracking']['active'] is False
        assert engine.command == {'pitch':0,'yaw':0}
        for key, value in previous.items():
            if not key.startswith('aim_'):
                assert getattr(engine.settings,key) == value
        assert engine.settings.aim_y_percent == 3
        assert client.post('/api/calibration',json={'aim_x_percent':0,'aim_y_percent':0}).status_code == 200
        assert engine.settings.aim_x_percent == engine.settings.aim_y_percent == 0


def test_motor_commands_and_state_are_confirmed_by_board(monkeypatch):
    import serial
    fake = FakeSerial()
    monkeypatch.setattr(serial, "Serial", lambda **kwargs: fake)
    board = SimpleBGC("COM_TEST")
    assert board.read_motor_state() is True
    board.configure()
    board.set_motors(False)
    assert board.motors_on is False
    assert not board.configured
    assert (MOTORS_OFF, b"\x02") in fake.commands
    board.set_motors(True)
    assert board.motors_on is True
    assert (MOTORS_ON, b"") in fake.commands
    board.close()


def test_motor_ack_without_state_change_is_not_reported_as_success(monkeypatch):
    import serial
    fake = FakeSerial()
    fake.apply_motor_commands = False
    monkeypatch.setattr(serial, "Serial", lambda **kwargs: fake)
    board = SimpleBGC("COM_TEST")
    with pytest.raises(RuntimeError, match="состояние моторов не изменилось"):
        board.set_motors(False)
    assert board.motors_on is True
    board.close()


def test_power_off_stops_tracking_and_on_never_resumes_it(engine):
    ready_engine(engine)
    engine.set_motors(False)
    assert not engine.active
    assert engine.owner is None
    assert engine.snapshot()["controller"]["motors_enabled"] is False
    commands_after_off = len(engine.board.commands)
    engine.control_tick()
    assert len(engine.board.commands) == commands_after_off
    with pytest.raises(ValueError, match="включите моторы"):
        engine.jog(1,0,"test-client-123")
    engine.set_motors(True)
    engine.control_tick()
    assert engine.snapshot()["controller"]["motors_enabled"] is True
    assert not engine.active
    assert engine.command == {"pitch":0,"yaw":0}


def test_motor_api_requires_connection_and_explicit_boolean(engine):
    from fastapi.testclient import TestClient
    from control_panel.server import create_app
    app=create_app(engine=engine,autostart_camera=False)
    with TestClient(app) as client:
        assert client.post('/api/motors',json={'enabled':False}).status_code==403
        client.headers['X-Control-Token']=app.state.control_token
        assert client.post('/api/motors',json={'enabled':False}).status_code==409
        assert client.post('/api/connect',json={'simulated':True}).status_code==200
        assert client.post('/api/motors',json={'enabled':'true'}).status_code==422
        assert client.post('/api/motors',json={'enabled':False}).json()['controller']['motors_enabled'] is False
        result=client.post('/api/motors',json={'enabled':True}).json()
        assert result['controller']['motors_enabled'] is True
        assert result['tracking']['active'] is False


def test_limit_reason_reports_actual_stall_instead_of_claiming_motion(engine):
    ready_engine(engine)
    now=time.monotonic()
    engine.tracker.clear()
    for t in (now-.06,now-.03,now):
        engine.tracker.update([detection((205,236,225,256))],t)
    engine.selected_id=next(iter(engine.tracker.tracks))
    engine.home['yaw']=55
    engine.angles['yaw']=0
    engine.last_poll=now
    engine.motion.reset()
    engine.control_tick()
    snapshot=engine.snapshot()
    assert snapshot['tracking']['command']['yaw']==0
    assert snapshot['tracking']['limited_axes']==['Yaw']
    assert 'Ограничение Yaw' in snapshot['tracking']['reason']
    assert 'Цель ещё не в центре' in snapshot['tracking']['reason']
    assert engine.settings.yaw_limit==45


def test_power_on_references_limits_once_but_resume_preserves_reference(engine):
    engine.connect(simulated=True)
    engine.set_motors(False)
    engine.board.yaw=60
    engine.board.pitch=10
    engine.set_motors(True)
    assert engine.home['yaw']==pytest.approx(60)
    assert engine.home['pitch']==pytest.approx(10)
    reference=engine.home.copy()
    engine.board.yaw=65
    engine.set_motors(True)
    assert engine.home==reference  # Idempotent ON must not shift the travel envelope.
    engine.stop()
    assert engine.home==reference


def test_fast_balloon_keeps_id_after_short_detection_gap():
    tracker = Tracker()
    for n in range(12):
        x = 100 + 15*n
        tracks = tracker.update([detection((x, 100, x+16, 116))], 1+n*.03)
    selected = tracks[0]["id"]
    kept = tracker.update([], 1.4)
    assert [track["id"] for track in kept] == [selected]
    # Constant 500 px/s, 0.30 s since the last observation. The lock is kept.
    again = tracker.update([detection((415, 100, 431, 116))], 1.63)
    assert [track["id"] for track in again] == [selected]
    tracks = tracker.update([detection((430, 100, 446, 116))], 1.66)
    assert [t["id"] for t in tracks] == [selected]


def test_ambiguous_crossing_does_not_assign_either_balloon():
    tracker = Tracker()
    for t in (1,1.03,1.06):
        tracker.update([detection((100,100,116,116))], t)
    selected = tracker.confirmed(1.06)[0]["id"]
    assert tracker.update([detection((94,100,110,116)),
                           detection((106,100,122,116))], 1.09) == []
    assert not tracker.tracks[selected].visible
    assert len(tracker.tracks) == 1


def test_one_miss_keeps_the_lock_and_expiry_still_changes_id():
    tracker = Tracker()
    for t in (1, 1.03, 1.06):
        tracker.update([detection()], t)
    selected = tracker.confirmed(1.06)[0]["id"]
    kept = tracker.update([], 1.09)
    assert [track["id"] for track in kept] == [selected]
    assert tracker.tracks[selected].visible
    assert tracker.update([detection()], 1.12)[0]["id"] == selected
    tracker.update([], 1.8)
    assert selected not in tracker.tracks
    assert tracker.update([detection()], 1.83) == []
    assert tracker.update([detection()], 1.86) == []
    assert tracker.update([detection()], 1.89)[0]["id"] != selected


@pytest.mark.parametrize("age,commands", [(0.25, True), (0.59, True), (0.61, False)])
def test_frame_timeout_coasts_until_the_frame_is_lost(engine, age, commands):
    selected = ready_engine(engine)
    now = time.monotonic()
    engine.frame_at = now - age
    engine.tracker.tracks[selected].seen_at = now - age
    engine.tracker.tracks[selected].yolo_at = now - age
    engine.telemetry_at = now
    engine.last_poll = now
    assert bool(engine.tracker.confirmed(now)) is commands
    assert bool(engine.snapshot()["tracks"]) is commands
    engine.control_tick(now=now)
    if commands:
        assert engine.active
        assert engine.command["yaw"] > 0
        engine.stop()
        engine.select(selected)
        engine.arm("test-client-123")
    else:
        assert not engine.active
        assert engine.command == {"pitch": 0, "yaw": 0}
        with pytest.raises(ValueError):
            engine.select(selected)
        with pytest.raises(ValueError):
            engine.arm("test-client-123")


def test_approach_rate_survives_a_repeated_tick_and_stops_after_the_coast():
    motion = MotionControl()
    settings = MotionSettings(max_speed=30, acceleration=120, horizontal_fov=65)

    def target(stamp, x):
        return {"id": 1, "observed_at": stamp, "box": [x - 5, 235, x + 5, 245]}

    motion.compute(target(1, 420), (640, 480), (0, 0), settings, 0.02, now=1,
                   capture_angles=(0, 0), gimbal_rates=(0, 0))
    motion.compute(target(1.25, 340), (640, 480), (0, 0), settings, 0.02, now=1.25,
                   capture_angles=(0, 0), gimbal_rates=(0, 0))
    assert motion.balloon_rate[1] < -5
    motion.compute(target(1.25, 340), (640, 480), (0, 0), settings, 0.02, now=1.30,
                   capture_angles=(0, 0), gimbal_rates=(0, 0))
    assert motion.balloon_rate[1] < -5
    _, yaw, _, _ = motion.compute(target(1.25, 340), (640, 480), (0, 0), settings, 0.02, now=1.95,
                                  capture_angles=(0, 0), gimbal_rates=(0, 0))
    assert yaw == 0
    assert motion.balloon_rate == [0.0, 0.0]


def test_slow_feedback_still_commands_until_the_coast_expires():
    settings = MotionSettings(max_speed=30, acceleration=120, horizontal_fov=65)
    motion = MotionControl()
    target = {"id": 1, "observed_at": 1, "box": [1200, 535, 1210, 545]}
    speed = 0.0
    for _ in range(100):
        _, speed, ex, ey = motion.compute(
            target, (1440, 1080), (0, 0), settings, 0.02, now=1.1,
            capture_angles=(0, 0), gimbal_rates=(0, 0))
    assert 20 < speed <= 30
    assert ex == 485 and ey == 0
    _, speed, _, _ = motion.compute(
        target, (1440, 1080), (0, 0), settings, 0.02, now=1.301,
        capture_angles=(0, 0), gimbal_rates=(0, 0))
    assert speed > 20
    _, speed, _, _ = motion.compute(
        target, (1440, 1080), (0, 0), settings, 0.02, now=1.7,
        capture_angles=(0, 0), gimbal_rates=(0, 0))
    assert speed == 0


@pytest.mark.parametrize("sign", [-1, 1])
def test_hd_five_fps_delayed_feedback_converges(sign):
    settings = MotionSettings(max_speed=40, acceleration=80, yaw_limit=120, pitch_limit=75, horizontal_fov=65)
    pixels_per_degree = 1440 / 65
    errors, _ = _plant(settings, sign * 400 / pixels_per_degree, seconds=8, delay=0.12,
                       frame_dt=0.2, width=1440, height=1080)
    assert max(abs(error[0]) for error in errors[-80:]) < 0.4


def test_slow_hd_frame_keeps_the_command_then_stops_when_the_camera_stalls(engine):
    selected = ready_engine(engine)
    now = time.monotonic()
    engine.frame_at = now - 0.32
    engine.tracker.tracks[selected].seen_at = now - 0.32
    engine.tracker.tracks[selected].yolo_at = now - 0.32
    engine.telemetry_at = now
    engine.last_poll = now
    engine.control_tick(now=now)
    assert engine.active
    assert engine.command["yaw"] > 0
    engine.frame_at = now
    engine.tracker.update([detection()], now)
    engine.telemetry_at = now
    engine.control_tick(now=now)
    assert engine.active and engine.selected_id == selected
    assert engine.command["yaw"] > 0
    engine.frame_at = now - 0.61
    engine.telemetry_at = now
    engine.control_tick(now=now)
    assert not engine.active
    assert engine.command == {"pitch": 0, "yaw": 0}


def test_two_pixel_jitter_is_not_a_slew_and_real_motion_is():
    settings = MotionSettings(max_speed=40, acceleration=80, horizontal_fov=65)
    motion = MotionControl()
    rates = []
    commands = []
    for step in range(90):
        stamp = step / 30
        jitter = 2.0 if step % 2 else -2.0
        _, yaw, _, _ = motion.compute(
            _image_target(jitter, 0, stamp), (640, 480), (0, 0), settings, 1 / 30, now=stamp,
            capture_angles=(0, 0), gimbal_rates=(0, 0))
        rates.append(abs(motion.balloon_rate[1]))
        commands.append(abs(yaw))
    assert max(rates[-30:]) < 2.0
    assert max(commands[-30:]) < 1.0
    moving = MotionControl()
    pixels_per_degree = 640 / 65
    for step in range(12):
        stamp = step / 30
        moving.compute(
            _image_target(12.0 * stamp * pixels_per_degree, 0, stamp),
            (640, 480), (0, 0), settings, 1 / 30, now=stamp,
            capture_angles=(0, 0), gimbal_rates=(0, 0))
    assert moving.balloon_rate[1] == pytest.approx(12.0, abs=4.0)


def test_one_missed_detection_keeps_the_image_speed():
    tracker = Tracker()
    tracker.update([detection((400, 200, 440, 240))], 1.0)
    tracker.update([detection((410, 204, 450, 244))], 1.05)
    tracker.update([detection((420, 208, 460, 248))], 1.10)
    speed_x = tracker.tracks[1].vx
    tracker.update([], 1.13)
    assert tracker.tracks[1].visible
    assert tracker.tracks[1].vx == pytest.approx(speed_x)
    assert tracker.follow_box(1, [430, 212, 470, 252], 1.16)
    assert tracker.tracks[1].seen_at == 1.16
    assert tracker.tracks[1].yolo_at == pytest.approx(1.10)
    assert tracker.tracks[1].visible


def test_template_follow_cannot_keep_a_detector_miss_on_screen():
    tracker = Tracker()
    for stamp in (1.0, 1.03, 1.06):
        tracker.update([detection((100, 100, 140, 140))], stamp)
    track_id = tracker.confirmed(1.06)[0]["id"]
    assert tracker.follow_box(track_id, [110, 100, 150, 140], 1.20)
    assert tracker.confirmed(1.20)
    assert tracker.follow_box(track_id, [400, 100, 440, 140], 1.70) is False
    assert tracker.confirmed(1.70) == []
    assert tracker.tracks[track_id].yolo_at == pytest.approx(1.06)


def test_aim_reads_the_gimbal_at_the_frame_instant(engine):
    engine.connect(simulated=True)
    engine.home = {"pitch": 0.0, "yaw": 0.0}
    engine.gimbal_history.clear()
    engine.gimbal_history.append((1.0, 0.0, 0.0, 0.0, 10.0))
    engine.gimbal_history.append((1.1, 0.0, 1.0, 0.0, 10.0))
    angles, rates = engine._gimbal_at(1.05)
    assert angles[1] == pytest.approx(0.5)
    assert rates[1] == pytest.approx(10.0)


def test_patch_follow_shifts_the_box_between_detections():
    numpy = pytest.importorskip("numpy")
    from control_panel.frame_follow import PatchFollower
    patch = numpy.arange(40 * 40, dtype=numpy.uint8).reshape(40, 40)
    image = numpy.zeros((200, 200), numpy.uint8)
    image[40:80, 50:90] = patch
    follower = PatchFollower()
    assert follower.seed(1, image, [50, 40, 90, 80])
    moved = numpy.zeros_like(image)
    moved[50:90, 70:110] = patch
    box = follower.follow(1, moved, [50, 40, 90, 80])
    assert box is not None
    assert (box[0] + box[2]) / 2 == pytest.approx(90, abs=2)
    assert (box[1] + box[3]) / 2 == pytest.approx(70, abs=2)
    assert follower.follow(1, numpy.zeros_like(image), box) is None
