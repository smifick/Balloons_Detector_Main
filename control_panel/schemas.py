from pydantic import BaseModel, ConfigDict, Field

from .sbgc import MAX_AXIS_SPEED_DPS


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class SettingsInput(Input):
    confidence: float = Field(default=0.35, ge=0.35, le=0.99)
    max_speed: float = Field(default=6, ge=0.5, le=MAX_AXIS_SPEED_DPS)
    gain_yaw: float = Field(default=8, ge=0.5, le=40)
    gain_pitch: float = Field(default=8, ge=0.5, le=40)
    deadband_px: float = Field(default=1, ge=1, le=50)
    acceleration: float = Field(default=25, ge=1, le=400)
    yaw_limit: float = Field(default=45, ge=5, le=120)
    pitch_limit: float = Field(default=30, ge=5, le=75)
    invert_yaw: bool = False
    invert_pitch: bool = False
    aim_x_percent: float = Field(default=0, ge=-40, le=40)
    aim_y_percent: float = Field(default=0, ge=-40, le=40)
    braking_lookahead: float = Field(default=0.28, ge=0, le=0.35)
    fall_mode_v2: bool = False
    horizontal_fov: float = Field(default=65, ge=20, le=140)


class ConnectionInput(Input):
    port: str = Field(default="", max_length=128)
    baud: int = Field(default=115200, ge=9600, le=921600)
    protocol: int = Field(default=2, ge=1, le=2)
    simulated: bool = False


class ClientInput(Input):
    client: str = Field(min_length=8, max_length=80)


class LaserConnectionInput(ClientInput):
    port: str = Field(pattern=r'^COM[1-9][0-9]*$', max_length=12)


class JogInput(ClientInput):
    pitch: int = Field(default=0, ge=-1, le=1)
    yaw: int = Field(default=0, ge=-1, le=1)
    measure: bool = False
    renew: bool = False


class TargetInput(Input):
    track_id: int | None = Field(default=None, ge=1)


class CameraInput(Input):
    source: int = Field(default=0, ge=0, le=9)


class MotorInput(Input):
    enabled: bool = Field(strict=True)


class AimInput(Input):
    aim_x_percent: float = Field(ge=-40, le=40)
    aim_y_percent: float = Field(ge=-40, le=40)
