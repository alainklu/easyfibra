"""Engine principale: collega generazione, animazione, lip-sync, rendering e ZeroMQ.

Loop di rendering nel thread principale (richiesto da OpenCV highgui);
tracking, comandi e audio girano nei rispettivi thread.
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

import numpy as np

from avatar_module.animation import Animator, FaceTracker
from avatar_module.comm.server import CommServer, start_state_publisher
from avatar_module.config import AvatarConfig
from avatar_module.generation import AvatarGenerator, GeneratedAvatar
from avatar_module.lipsync import VisemeMapper
from avatar_module.rendering import Display, create_renderer
from avatar_module.state import EXPRESSION_PRESETS

logger = logging.getLogger(__name__)


class AvatarEngine:
    def __init__(self, config: AvatarConfig):
        self.config = config
        self.generator = AvatarGenerator(config.generation)
        self.tracker: FaceTracker | None = None
        if config.animation.face_tracking:
            self.tracker = FaceTracker(
                camera_index=config.animation.camera_index,
                fps=config.animation.tracking_fps,
            )
        self.animator = Animator(config.animation, tracker=self.tracker)
        self.visemes = VisemeMapper(
            sample_rate=config.lipsync.sample_rate,
            frame_ms=config.lipsync.frame_ms,
            gain=config.lipsync.gain,
        )
        self.display = Display(config.display)
        self.server = CommServer(config.comm)
        self.renderer = None
        self._renderer_lock = threading.Lock()
        self._stop = threading.Event()
        self._face_was_present = False
        self._audio_buffer = np.zeros(0, dtype=np.float32)
        self._register_handlers()

    # -- Ciclo di vita -----------------------------------------------------------

    def load_avatar(self, avatar: GeneratedAvatar) -> None:
        renderer = create_renderer(avatar, self.config)
        with self._renderer_lock:
            old = self.renderer
            self.renderer = renderer
        if old is not None:
            old.close()
        self.server.publish("avatar_loaded", {"avatar_id": avatar.avatar_id,
                                              "backend": avatar.backend})
        logger.info("Avatar %s caricato (backend=%s)", avatar.avatar_id, avatar.backend)

    def run(self, avatar: GeneratedAvatar | None = None) -> None:
        """Avvia tutti i sottosistemi ed entra nel loop di rendering (bloccante)."""
        self.server.start()
        self.server.register_audio(self._on_audio)
        start_state_publisher(
            self.server,
            lambda: self.animator.state.snapshot(),
            self.config.comm.state_publish_hz,
        )
        if self.tracker is not None:
            try:
                self.tracker.start()
            except Exception as exc:
                logger.warning("Tracking non disponibile: %s", exc)
                self.tracker = None
        if avatar is not None:
            self.load_avatar(avatar)

        frame_interval = 1.0 / max(1, self.config.display.target_fps)
        logger.info("Loop di rendering avviato (%d fps target)", self.config.display.target_fps)
        try:
            while not self._stop.is_set():
                started = time.monotonic()
                state = self.animator.update()
                self._emit_presence_events()
                with self._renderer_lock:
                    renderer = self.renderer
                if renderer is not None:
                    frame = renderer.render(state)
                    if not self.display.show(frame):
                        break
                elapsed = time.monotonic() - started
                if elapsed < frame_interval:
                    time.sleep(frame_interval - elapsed)
        finally:
            self.shutdown()

    def shutdown(self) -> None:
        if self._stop.is_set():
            return
        self._stop.set()
        logger.info("Arresto engine avatar")
        if self.tracker is not None:
            self.tracker.stop()
        self.server.publish("shutdown", {})
        self.server.stop()
        with self._renderer_lock:
            if self.renderer is not None:
                self.renderer.close()
        self.display.close()

    # -- Audio dal TTS (canale PULL) ----------------------------------------------

    def _on_audio(self, pcm: np.ndarray, sample_rate: int, final: bool) -> None:
        if pcm.dtype == np.int16:
            pcm = pcm.astype(np.float32) / 32768.0
        if sample_rate != self.visemes.sample_rate:
            pcm = _resample_linear(pcm, sample_rate, self.visemes.sample_rate)
        self._audio_buffer = np.concatenate([self._audio_buffer, pcm])

        window = self.visemes.frame_samples
        while self._audio_buffer.size >= window:
            chunk, self._audio_buffer = (
                self._audio_buffer[:window],
                self._audio_buffer[window:],
            )
            shapes = self.visemes.process(chunk)
            self.animator.set_visemes(shapes, speaking=self.visemes.is_speech(shapes))
        if final:
            self._audio_buffer = np.zeros(0, dtype=np.float32)
            self.animator.set_visemes(self.visemes.silence(), speaking=False)
            self.server.publish("speech_end", {})

    # -- Eventi presenza persona ----------------------------------------------------

    def _emit_presence_events(self) -> None:
        if self.tracker is None:
            return
        present = self.tracker.latest().face_present
        if present != self._face_was_present:
            self._face_was_present = present
            self.server.publish(
                "person_detected" if present else "person_lost", {}
            )

    # -- Comandi ZeroMQ ----------------------------------------------------------------

    def _register_handlers(self) -> None:
        server = self.server
        server.register("ping", lambda args: {"pong": time.time()})
        server.register("get_state", lambda args: {"state": self.animator.state.snapshot()})
        server.register("set_expression", self._cmd_set_expression)
        server.register("set_blendshapes", lambda args: (
            self.animator.set_blendshapes(args.get("values", {})) or {}
        ))
        server.register("set_gaze", lambda args: (
            self.animator.set_gaze(args.get("x"), args.get("y")) or {}
        ))
        server.register("set_head_pose", lambda args: (
            self.animator.set_head_pose(
                args.get("yaw"), args.get("pitch"), args.get("roll", 0.0)
            ) or {}
        ))
        server.register("set_mirror_user", lambda args: (
            self.animator.set_mirror_user(bool(args.get("enabled", False))) or {}
        ))
        server.register("generate_avatar", self._cmd_generate_avatar)
        server.register("load_avatar", self._cmd_load_avatar)
        server.register("speak_start", self._cmd_speak_start)
        server.register("speak_end", self._cmd_speak_end)
        server.register("shutdown", self._cmd_shutdown)

    def _cmd_set_expression(self, args: dict) -> dict:
        name = args.get("name", "neutral")
        self.animator.set_expression(name)
        return {"expression": name, "available": sorted(EXPRESSION_PRESETS)}

    def _cmd_generate_avatar(self, args: dict) -> dict:
        if args.get("from_camera"):
            avatar = self.generator.capture_and_generate(
                camera_index=self.config.animation.camera_index,
                avatar_id=args.get("avatar_id"),
            )
        else:
            image_path = args.get("image_path")
            if not image_path:
                raise ValueError("Richiesto 'image_path' oppure 'from_camera': true")
            avatar = self.generator.generate(image_path, avatar_id=args.get("avatar_id"))
        self.load_avatar(avatar)
        return {"avatar_id": avatar.avatar_id, "backend": avatar.backend,
                "directory": str(avatar.directory)}

    def _cmd_load_avatar(self, args: dict) -> dict:
        avatar_id = args.get("avatar_id")
        if not avatar_id:
            raise ValueError("Richiesto 'avatar_id'")
        directory = Path(self.config.generation.output_dir) / avatar_id
        avatar = GeneratedAvatar.load(directory)
        self.load_avatar(avatar)
        return {"avatar_id": avatar.avatar_id, "backend": avatar.backend}

    def _cmd_speak_start(self, args: dict) -> dict:
        self._audio_buffer = np.zeros(0, dtype=np.float32)
        self.animator.state.speaking = True
        self.server.publish("speech_start", {})
        return {}

    def _cmd_speak_end(self, args: dict) -> dict:
        self._on_audio(np.zeros(0, dtype=np.float32), self.visemes.sample_rate, final=True)
        return {}

    def _cmd_shutdown(self, args: dict) -> dict:
        # Ferma il loop di rendering; la chiusura completa avviene in run().
        threading.Timer(0.2, self._stop.set).start()
        return {"stopping": True}


def _resample_linear(pcm: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    """Ricampionamento lineare: sufficiente per l'estrazione di visemi."""
    if source_rate == target_rate or pcm.size == 0:
        return pcm
    duration = pcm.size / source_rate
    target_size = int(duration * target_rate)
    positions = np.linspace(0, pcm.size - 1, target_size)
    return np.interp(positions, np.arange(pcm.size), pcm).astype(np.float32)
