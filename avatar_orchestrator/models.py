"""Explicit contracts shared by the avatar, TTS, and biometric adapters."""

from __future__ import annotations

from enum import Enum
from typing import Annotated, Literal

from pydantic import BaseModel, Field

UnitFloat = Annotated[float, Field(ge=0.0, le=1.0)]
SignedFloat = Annotated[float, Field(ge=-1.0, le=1.0)]


class Expression(str, Enum):
    NEUTRAL = "neutral"
    HAPPY = "happy"
    SAD = "sad"
    ANGRY = "angry"
    SURPRISED = "surprised"


class Gaze(BaseModel):
    x: SignedFloat = 0
    y: SignedFloat = 0


class HeadPose(BaseModel):
    yaw: SignedFloat = 0
    pitch: SignedFloat = 0
    roll: SignedFloat = 0


class AvatarControl(BaseModel):
    """Realtime, normalized controls suitable for a mesh or Gaussian renderer."""

    expression: Expression = Expression.NEUTRAL
    expression_intensity: UnitFloat = 0
    jaw_open: UnitFloat = 0
    blink_left: UnitFloat = 0
    blink_right: UnitFloat = 0
    gaze: Gaze = Field(default_factory=Gaze)
    head: HeadPose = Field(default_factory=HeadPose)


class AvatarSession(BaseModel):
    session_id: str
    avatar_asset_url: str
    renderer: Literal["gagavatar", "placeholder"]
    control: AvatarControl = Field(default_factory=AvatarControl)


class BiometricBinding(BaseModel):
    """Reference-only binding; raw embeddings and biometric images are never accepted."""

    subject_reference: Annotated[str, Field(min_length=1, max_length=128)]
    consent: Literal[True]


class SpeakRequest(BaseModel):
    text: Annotated[str, Field(min_length=1, max_length=500)]
    voice: str = "it_IT"


class VisemeCue(BaseModel):
    time_ms: Annotated[int, Field(ge=0)]
    viseme: str
    weight: UnitFloat


class SpeechResponse(BaseModel):
    audio_url: str
    duration_ms: int
    visemes: list[VisemeCue]
