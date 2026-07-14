"""Animatore: fonde le sorgenti di animazione in un unico `AvatarState`.

Priorita di fusione (dal livello piu basso al piu alto):
1. espressione base (preset o blendshape espliciti dall'orchestratore)
2. idle motion (blink, micro-movimenti)
3. tracking della persona (head pose + gaze che seguono l'utente)
4. lip-sync (i visemi della bocca sovrascrivono la parte bassa del volto)

Ogni livello superiore sovrascrive solo i canali che possiede, cosi
l'avatar puo ad esempio sorridere mentre parla e segue l'utente.
"""

from __future__ import annotations

import logging
import threading
import time

from avatar_module.config import AnimationConfig
from avatar_module.state import AvatarState, BlendShapes, GazeTarget, HeadPose
from avatar_module.animation.face_tracker import FaceTracker, TrackingResult
from avatar_module.animation.idle import IdleMotion

logger = logging.getLogger(__name__)

# Blendshape controllati dal lip-sync: hanno priorita quando l'avatar parla.
_MOUTH_CHANNELS = (
    "jawOpen",
    "mouthClose",
    "mouthFunnel",
    "mouthPucker",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthPressLeft",
    "mouthPressRight",
)


class Animator:
    """Thread-safe: i target arrivano da thread diversi (ZeroMQ, audio, tracking)."""

    def __init__(self, config: AnimationConfig, tracker: FaceTracker | None = None):
        self._config = config
        self._tracker = tracker
        self._idle = IdleMotion(blink_interval_s=config.blink_interval_s)
        self._lock = threading.Lock()

        self.state = AvatarState()
        self._target_expression = BlendShapes()
        self._expression_name = "neutral"
        self._mirror_user = False
        self._viseme_shapes = BlendShapes()
        self._viseme_updated = 0.0
        self._manual_gaze: GazeTarget | None = None
        self._manual_head: HeadPose | None = None

    # -- Comandi (chiamati dal server ZeroMQ / dall'engine) ------------------

    def set_expression(self, name: str) -> None:
        target = BlendShapes.from_preset(name)
        with self._lock:
            self._expression_name = name
            self._target_expression = target
            self.state.expression = name

    def set_blendshapes(self, values: dict[str, float]) -> None:
        with self._lock:
            self._expression_name = "custom"
            self._target_expression = BlendShapes(values)
            self.state.expression = "custom"

    def set_mirror_user(self, enabled: bool) -> None:
        with self._lock:
            self._mirror_user = enabled

    def set_gaze(self, x: float | None, y: float | None) -> None:
        """Sguardo manuale; passare None per tornare al comportamento automatico."""
        with self._lock:
            if x is None or y is None:
                self._manual_gaze = None
            else:
                self._manual_gaze = GazeTarget(
                    x=min(1.0, max(-1.0, x)), y=min(1.0, max(-1.0, y))
                )

    def set_head_pose(self, yaw: float | None, pitch: float | None, roll: float = 0.0) -> None:
        with self._lock:
            if yaw is None or pitch is None:
                self._manual_head = None
            else:
                pose = HeadPose(yaw=yaw, pitch=pitch, roll=roll)
                pose.clamp(self._config.max_head_yaw_deg, self._config.max_head_pitch_deg)
                self._manual_head = pose

    def set_visemes(self, shapes: dict[str, float], speaking: bool) -> None:
        """Chiamato dal lip-sync ad ogni finestra audio (~25-30 Hz)."""
        with self._lock:
            self._viseme_shapes = BlendShapes(shapes)
            self._viseme_updated = time.monotonic()
            self.state.speaking = speaking

    # -- Update per-frame -----------------------------------------------------

    def update(self, now: float | None = None) -> AvatarState:
        """Avanza l'animazione di un frame e restituisce lo stato corrente."""
        now = time.monotonic() if now is None else now
        with self._lock:
            alpha = self._config.expression_smoothing
            tracking = self._tracker.latest() if self._tracker else TrackingResult()

            # 1. espressione base (+ mirroring utente opzionale)
            target = BlendShapes(dict(self._target_expression))
            if self._mirror_user and tracking.face_present:
                for name, weight in tracking.blendshapes.items():
                    target.set(name, max(target.get(name, 0.0), weight))
            self.state.blendshapes.lerp_towards(target, alpha)

            # 2. idle motion
            if self._config.idle_motion:
                self._idle.apply(self.state.blendshapes, now)

            # 3. testa e sguardo
            head_target, gaze_target = self._resolve_pose_targets(tracking, now)
            self.state.head_pose.lerp_towards(head_target, alpha * 0.6)
            self.state.head_pose.clamp(
                self._config.max_head_yaw_deg, self._config.max_head_pitch_deg
            )
            self.state.gaze.lerp_towards(gaze_target, min(1.0, alpha * 2.0))

            # 4. lip-sync: i visemi vincono sulla bocca mentre l'avatar parla.
            viseme_fresh = (now - self._viseme_updated) < 0.3
            if self.state.speaking and viseme_fresh:
                for channel in _MOUTH_CHANNELS:
                    self.state.blendshapes[channel] = self._viseme_shapes.get(channel, 0.0)
            elif self.state.speaking and not viseme_fresh:
                self.state.speaking = False

            self.state.timestamp = now
            return self.state

    def _resolve_pose_targets(
        self, tracking: TrackingResult, now: float
    ) -> tuple[HeadPose, GazeTarget]:
        idle_head = (
            self._idle.head_offset(now) if self._config.idle_motion else HeadPose()
        )

        if self._manual_head is not None:
            head = HeadPose(
                yaw=self._manual_head.yaw + idle_head.yaw,
                pitch=self._manual_head.pitch + idle_head.pitch,
                roll=self._manual_head.roll + idle_head.roll,
            )
        elif self._config.follow_person and tracking.face_present:
            # Il monitor mostra l'avatar in "specchio": se l'utente e alla sua
            # sinistra, l'avatar ruota verso di lui.
            head = HeadPose(
                yaw=-tracking.face_x * self._config.max_head_yaw_deg + idle_head.yaw,
                pitch=tracking.face_y * self._config.max_head_pitch_deg + idle_head.pitch,
                roll=idle_head.roll,
            )
        else:
            head = idle_head

        if self._manual_gaze is not None:
            gaze = self._manual_gaze
        elif self._config.eye_tracking and tracking.face_present:
            gaze = GazeTarget(x=-tracking.face_x, y=tracking.face_y)
        else:
            offset = self._idle.gaze_offset(now)
            gaze = GazeTarget(x=offset.x, y=offset.y)
        return head, gaze
