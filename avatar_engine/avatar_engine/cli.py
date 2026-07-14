"""Interfaccia a riga di comando del modulo avatar.

Esempi:

    # Genera un avatar da una foto statica (nessuna telecamera richiesta)
    avatar-engine enroll --image cliente.jpg --backend mock

    # Genera un avatar acquisendo dalla telecamera del sistema
    avatar-engine enroll-camera --backend gagavatar \\
        --gagavatar-repo /opt/GAGAvatar --gagavatar-checkpoint /opt/GAGAvatar/ckpt.pt

    # Avvia il loop di animazione realtime (camera + tracking + bus ZMQ)
    avatar-engine run --config config.json

    # Demo locale senza telecamera/GPU: cicla espressioni e lipsync finto,
    # mostrando il renderer Python puro in una finestra (o salvando un video
    # se non e' disponibile un display).
    avatar-engine demo --seconds 10 --output demo.mp4
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

from avatar_engine.config import AvatarEngineConfig, GenerationConfig, RenderingConfig
from avatar_engine.generation import build_generator_backend
from avatar_engine.pipeline import AvatarPipeline

logger = logging.getLogger("avatar_engine.cli")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="avatar-engine", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=None, help="file di configurazione JSON (opzionale)")
    parser.add_argument("-v", "--verbose", action="store_true", help="log a livello DEBUG")
    sub = parser.add_subparsers(dest="command", required=True)

    p_enroll = sub.add_parser("enroll", help="genera l'avatar 3D da un'immagine statica")
    p_enroll.add_argument("--image", type=Path, required=True)
    p_enroll.add_argument("--backend", choices=["mock", "gagavatar", "splatting_avatar"], default="mock")
    p_enroll.add_argument("--gagavatar-repo", type=Path, default=None)
    p_enroll.add_argument("--gagavatar-checkpoint", type=Path, default=None)
    p_enroll.add_argument("--output-dir", type=Path, default=Path("./avatar_assets"))

    p_enroll_cam = sub.add_parser("enroll-camera", help="genera l'avatar 3D acquisendo dalla telecamera")
    p_enroll_cam.add_argument("--device-index", type=int, default=0)
    p_enroll_cam.add_argument("--backend", choices=["mock", "gagavatar", "splatting_avatar"], default="mock")
    p_enroll_cam.add_argument("--gagavatar-repo", type=Path, default=None)
    p_enroll_cam.add_argument("--gagavatar-checkpoint", type=Path, default=None)
    p_enroll_cam.add_argument("--output-dir", type=Path, default=Path("./avatar_assets"))
    p_enroll_cam.add_argument("--timeout", type=float, default=10.0)

    sub.add_parser("run", help="avvia il loop di animazione realtime (camera, tracking, bus ZMQ)")

    p_demo = sub.add_parser("demo", help="demo locale senza telecamera/GPU (renderer Python puro)")
    p_demo.add_argument("--seconds", type=float, default=10.0)
    p_demo.add_argument("--output", type=Path, default=None, help="se impostato, salva un video mp4 invece di aprire una finestra")

    return parser


def _load_config(args: argparse.Namespace) -> AvatarEngineConfig:
    if args.config:
        return AvatarEngineConfig.load(args.config)
    return AvatarEngineConfig()


def _cmd_enroll(args: argparse.Namespace) -> int:
    import cv2

    image = cv2.imread(str(args.image))
    if image is None:
        print(f"errore: impossibile leggere l'immagine {args.image}", file=sys.stderr)
        return 1

    gen_config = GenerationConfig(
        backend=args.backend,
        gagavatar_repo_path=args.gagavatar_repo,
        gagavatar_checkpoint=args.gagavatar_checkpoint,
        output_dir=args.output_dir,
    )
    generator = build_generator_backend(gen_config)
    asset = generator.generate(image)
    print(f"avatar generato: id={asset.avatar_id} model_path={asset.model_path}")
    return 0


def _cmd_enroll_camera(args: argparse.Namespace) -> int:
    from avatar_engine.capture.camera_capture import CameraCapture
    from avatar_engine.config import CameraConfig

    gen_config = GenerationConfig(
        backend=args.backend,
        gagavatar_repo_path=args.gagavatar_repo,
        gagavatar_checkpoint=args.gagavatar_checkpoint,
        output_dir=args.output_dir,
    )
    generator = build_generator_backend(gen_config)

    with CameraCapture(CameraConfig(device_index=args.device_index)) as camera:
        from avatar_engine.capture.camera_capture import capture_enrollment_photo

        frame = capture_enrollment_photo(camera, timeout_s=args.timeout)
        asset = generator.generate(frame)
    print(f"avatar generato: id={asset.avatar_id} model_path={asset.model_path}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    config = _load_config(args)

    from avatar_engine.animation.head_pose_tracker import HeadPoseEstimator
    from avatar_engine.animation.eye_tracker import GazeEstimator
    from avatar_engine.capture.camera_capture import CameraCapture
    from avatar_engine.integrations.biometric_client import ZmqBiometricIdentitySource
    from avatar_engine.integrations.tts_client import ZmqTtsAudioSource

    camera = CameraCapture(config.camera)
    camera.open()

    pipeline = AvatarPipeline(
        config,
        head_pose_estimator=HeadPoseEstimator(),
        gaze_estimator=GazeEstimator(),
        camera=camera,
        tts_source=ZmqTtsAudioSource(config.integration),
        biometric_source=ZmqBiometricIdentitySource(config.integration),
    )

    print("avatar engine avviato. Ctrl+C per terminare.")
    pipeline.start()
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass
    finally:
        pipeline.close()
        camera.close()
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    import cv2

    from avatar_engine.rendering.gaussian_splat_renderer import PythonGaussianSplatRenderer

    config = AvatarEngineConfig(
        generation=GenerationConfig(backend="mock"),
        rendering=RenderingConfig(backend="python_gsplat"),
    )
    renderer = PythonGaussianSplatRenderer(config.display)
    pipeline = AvatarPipeline(config, renderer=renderer)

    import numpy as np

    dummy_face = (np.random.rand(256, 256, 3) * 255).astype("uint8")
    pipeline.enroll_from_image(dummy_face)

    demo_expressions = ["neutral", "happy", "surprised", "thinking", "neutral"]
    writer = None
    start = time.time()
    frame_idx = 0
    try:
        while time.time() - start < args.seconds:
            t = time.time()
            expr = demo_expressions[int((t - start) // 2) % len(demo_expressions)]
            pipeline.set_expression(expr, 1.0)
            pipeline.state.set_mouth_open(abs((frame_idx % 20) / 10.0 - 1.0))
            pipeline.tick(t)
            frame = renderer.render_frame()

            if args.output is not None:
                if writer is None:
                    h, w = frame.shape[:2]
                    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
                writer.write(frame)
            else:
                cv2.imshow("avatar-engine demo", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            frame_idx += 1
            time.sleep(1.0 / 30.0)
    finally:
        if writer is not None:
            writer.release()
        else:
            cv2.destroyAllWindows()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO)

    handlers = {
        "enroll": _cmd_enroll,
        "enroll-camera": _cmd_enroll_camera,
        "run": _cmd_run,
        "demo": _cmd_demo,
    }
    return handlers[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
