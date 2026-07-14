"""``AvatarPipeline``: punto di ingresso applicativo del modulo avatar, pensato
per essere istanziato e guidato dall'orchestratore Python del sistema
umanoide.

Compone tutti i sotto-sistemi (generazione, head-pose/gaze tracking,
espressioni, lipsync, transport, rendering) dietro un'API semplice:

- :meth:`enroll_from_camera` / :meth:`enroll_from_image` -> genera l'avatar 3D
  da una foto del cliente;
- :meth:`start` / :meth:`stop` -> avvia/ferma il loop di animazione realtime;
- :meth:`set_expression` -> pilota le espressioni facciali;
- :meth:`process_tts_audio_chunk` -> guida il lipsync realtime dall'audio TTS;
- :meth:`set_gaze_target` -> punta lo sguardo (es. dal tracking biometrico);
- :meth:`tick` -> avanza un singolo frame della pipeline (usato dal loop
  interno, ma anche direttamente nei test e in modalita' "step manuale").

Tutte le dipendenze pesanti (camera, stimatori MediaPipe, sorgenti ZMQ) sono
iniettabili dal costruttore: questo permette di testare l'intera logica di
composizione con dei mock/stub, senza telecamera/GPU.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable

from avatar_engine.animation.eye_tracker import GazeController, GazeTarget
from avatar_engine.animation.expression_controller import ExpressionController
from avatar_engine.animation.head_pose_tracker import FollowController, HeadPose
from avatar_engine.animation.state import AvatarState
from avatar_engine.config import AvatarEngineConfig
from avatar_engine.generation import build_generator_backend
from avatar_engine.generation.base import AvatarAsset, AvatarGeneratorBackend
from avatar_engine.integrations.biometric_client import BiometricIdentity, BiometricIdentitySource
from avatar_engine.integrations.tts_client import TtsAudioChunk, TtsAudioSource
from avatar_engine.lipsync import build_realtime_lipsync_backend
from avatar_engine.lipsync.base import RealtimeLipsyncBackend
from avatar_engine.rendering import build_renderer_backend
from avatar_engine.rendering.base import RendererBackend
from avatar_engine.transport.protocol import AvatarStateMessage

logger = logging.getLogger(__name__)

# Se non arriva audio TTS per piu' di questo intervallo, consideriamo l'avatar
# non piu' in "speaking" e lasciamo che la bocca torni a riposo.
_SPEAKING_SILENCE_TIMEOUT_S = 0.5


class AvatarPipeline:
    def __init__(
        self,
        config: AvatarEngineConfig | None = None,
        *,
        generator: AvatarGeneratorBackend | None = None,
        renderer: RendererBackend | None = None,
        lipsync_backend: RealtimeLipsyncBackend | None = None,
        head_pose_estimator: object | None = None,
        gaze_estimator: object | None = None,
        camera: object | None = None,
        tts_source: TtsAudioSource | None = None,
        biometric_source: BiometricIdentitySource | None = None,
        on_person_recognized: Callable[[BiometricIdentity], AvatarAsset | None] | None = None,
    ) -> None:
        self.config = config or AvatarEngineConfig()

        self.generator = generator or build_generator_backend(self.config.generation)
        self.renderer = renderer or build_renderer_backend(self.config.rendering, self.config.zmq)
        self.lipsync = lipsync_backend or build_realtime_lipsync_backend(self.config.lipsync)

        self.state = AvatarState()
        self.follow_controller = FollowController(self.config.animation)
        self.gaze_controller = GazeController(self.config.animation)
        self.expression_controller = ExpressionController()

        self._head_pose_estimator = head_pose_estimator
        self._gaze_estimator = gaze_estimator
        self._camera = camera
        self.tts_source = tts_source
        self.biometric_source = biometric_source
        self.on_person_recognized = on_person_recognized

        self._gaze_override: GazeTarget | None = None
        self._last_speaking_ts: float | None = None
        self._current_asset: AvatarAsset | None = None

        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._state_lock = threading.RLock()

    # ------------------------------------------------------------------ #
    # Generazione avatar (enrollment)
    # ------------------------------------------------------------------ #

    def enroll_from_image(self, image_bgr, *, avatar_id: str | None = None) -> AvatarAsset:
        """Genera un avatar 3D dall'immagine fornita e lo carica nel renderer."""

        asset = self.generator.generate(image_bgr, avatar_id=avatar_id)
        self.load_avatar(asset)
        return asset

    def enroll_from_camera(
        self,
        *,
        camera: object | None = None,
        avatar_id: str | None = None,
        timeout_s: float = 10.0,
    ) -> AvatarAsset:
        """Acquisisce una foto valida dalla telecamera e genera l'avatar 3D."""

        from avatar_engine.capture.camera_capture import capture_enrollment_photo

        cam = camera or self._camera
        if cam is None:
            raise RuntimeError("nessuna telecamera configurata: passare 'camera' o impostarla nel costruttore")
        frame = capture_enrollment_photo(cam, timeout_s=timeout_s)
        return self.enroll_from_image(frame, avatar_id=avatar_id)

    def load_avatar(self, asset: AvatarAsset) -> None:
        with self._state_lock:
            self._current_asset = asset
            self.state.avatar_id = asset.avatar_id
        self.renderer.load_avatar(asset)

    @property
    def current_asset(self) -> AvatarAsset | None:
        return self._current_asset

    # ------------------------------------------------------------------ #
    # Espressioni / controllo diretto
    # ------------------------------------------------------------------ #

    def set_expression(
        self,
        name: str,
        weight: float = 1.0,
        *,
        exclusive: bool = True,
        duration: float | None = None,
        timestamp: float | None = None,
    ) -> None:
        self.expression_controller.set_expression(
            name, weight, exclusive=exclusive, duration=duration, timestamp=timestamp
        )

    def set_gaze_target(self, x: float, y: float) -> None:
        """Forza lo sguardo verso un punto normalizzato (es. da tracking biometrico esterno)."""

        self._gaze_override = GazeTarget(x=x, y=y)

    def clear_gaze_target(self) -> None:
        self._gaze_override = None

    def reset_pose(self) -> None:
        self.follow_controller.reset()
        self.gaze_controller.reset()
        self.state.reset_pose()

    # ------------------------------------------------------------------ #
    # Lipsync / TTS
    # ------------------------------------------------------------------ #

    def process_tts_audio_chunk(self, chunk: TtsAudioChunk, *, timestamp: float | None = None) -> float:
        """Elabora un chunk audio TTS e aggiorna l'apertura bocca dell'avatar."""

        ts = timestamp if timestamp is not None else chunk.timestamp
        mouth_open = self.lipsync.process_chunk(chunk.samples, timestamp=ts)
        with self._state_lock:
            self.state.set_mouth_open(mouth_open)
            self._last_speaking_ts = ts
        return mouth_open

    def is_speaking_at(self, now: float | None = None) -> bool:
        """Indica se e' stato ricevuto audio TTS entro la finestra di silenzio ammessa.

        ``now`` deve appartenere allo stesso "dominio temporale" usato per
        pubblicare i chunk audio (timestamp espliciti passati a
        :meth:`process_tts_audio_chunk`/:meth:`tick`, tipicamente ``time.time()``
        in produzione). Se non specificato, usa il clock di sistema.
        """

        now = now if now is not None else time.time()
        if self._last_speaking_ts is None:
            return False
        return (now - self._last_speaking_ts) < _SPEAKING_SILENCE_TIMEOUT_S

    @property
    def is_speaking(self) -> bool:
        return self.is_speaking_at()

    # ------------------------------------------------------------------ #
    # Riconoscimento biometrico
    # ------------------------------------------------------------------ #

    def handle_biometric_identity(self, identity: BiometricIdentity) -> None:
        if identity.track_position is not None:
            self.set_gaze_target(*identity.track_position)
        if identity.is_known and self.on_person_recognized is not None:
            asset = self.on_person_recognized(identity)
            if asset is not None:
                self.load_avatar(asset)

    # ------------------------------------------------------------------ #
    # Loop di animazione
    # ------------------------------------------------------------------ #

    def tick(self, timestamp: float | None = None) -> AvatarStateMessage:
        """Avanza un frame della pipeline di animazione e pubblica lo stato."""

        timestamp = timestamp if timestamp is not None else time.time()

        if self.tts_source is not None:
            chunk = self.tts_source.poll()
            if chunk is not None:
                self.process_tts_audio_chunk(chunk, timestamp=timestamp)
        if not self.is_speaking_at(timestamp):
            with self._state_lock:
                self.state.set_mouth_open(0.0)

        if self.biometric_source is not None:
            identity = self.biometric_source.poll()
            if identity is not None:
                self.handle_biometric_identity(identity)

        head_pose_target: HeadPose | None = None
        gaze_target: GazeTarget | None = self._gaze_override
        if self._camera is not None and (self._head_pose_estimator is not None or self._gaze_estimator is not None):
            frame = self._camera.read()
            if self._head_pose_estimator is not None:
                head_pose_target = self._head_pose_estimator.estimate(frame)
            if gaze_target is None and self._gaze_estimator is not None:
                gaze_target = self._gaze_estimator.estimate(frame)

        pose = self.follow_controller.update(head_pose_target, timestamp)
        gaze = self.gaze_controller.update(gaze_target, timestamp)
        blendshapes = self.expression_controller.update(timestamp)

        with self._state_lock:
            self.state.set_head_pose(
                pose.yaw_deg,
                pose.pitch_deg,
                pose.roll_deg,
                max_yaw=self.config.animation.max_yaw_deg,
                max_pitch=self.config.animation.max_pitch_deg,
                max_roll=self.config.animation.max_roll_deg,
            )
            self.state.set_gaze(gaze.x, gaze.y)
            for name, weight in blendshapes.items():
                self.state.blendshapes[name] = weight
            message = self.state.to_message(timestamp)

        self.renderer.push_state(message)
        return message

    def start(self) -> None:
        """Avvia il loop di animazione in un thread dedicato, a ``animation.control_hz``."""

        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, name="avatar-pipeline-loop", daemon=True)
        self._thread.start()

    def stop(self, *, timeout_s: float = 2.0) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout_s)
            self._thread = None

    def _run_loop(self) -> None:
        period_s = 1.0 / max(self.config.animation.control_hz, 1e-3)
        while not self._stop_event.is_set():
            loop_start = time.time()
            try:
                self.tick(loop_start)
            except Exception:  # pragma: no cover - non deve mai fermare il loop
                logger.exception("errore nel tick della pipeline avatar")
            elapsed = time.time() - loop_start
            sleep_for = period_s - elapsed
            if sleep_for > 0:
                self._stop_event.wait(sleep_for)

    def close(self) -> None:
        self.stop()
        self.renderer.close()

    def __enter__(self) -> "AvatarPipeline":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
