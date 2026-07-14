from avatar_engine.config import GenerationConfig
from avatar_engine.generation.base import AvatarAsset, AvatarGeneratorBackend, GenerationError
from avatar_engine.generation.mock_backend import MockAvatarGeneratorBackend

__all__ = [
    "AvatarAsset",
    "AvatarGeneratorBackend",
    "GenerationError",
    "MockAvatarGeneratorBackend",
    "build_generator_backend",
]


def build_generator_backend(config: GenerationConfig) -> AvatarGeneratorBackend:
    """Factory che istanzia il backend di generazione configurato.

    Gli import dei backend "pesanti" (GAGAvatar, SplattingAvatar) sono
    volutamente lazy, cosi' da non richiedere torch/mediapipe/opencv quando
    si usa il backend ``mock`` (es. in ambienti CI senza GPU).
    """

    if config.backend == "mock":
        return MockAvatarGeneratorBackend(output_dir=config.output_dir)

    if config.backend == "gagavatar":
        from avatar_engine.generation.gagavatar_backend import GAGAvatarBackend

        if config.gagavatar_repo_path is None or config.gagavatar_checkpoint is None:
            raise ValueError("gagavatar_repo_path e gagavatar_checkpoint sono richiesti per il backend gagavatar")
        return GAGAvatarBackend(
            repo_path=config.gagavatar_repo_path,
            checkpoint_path=config.gagavatar_checkpoint,
            output_dir=config.output_dir,
            device=config.device,
        )

    if config.backend == "splatting_avatar":
        from avatar_engine.generation.splatting_avatar_backend import SplattingAvatarBackend

        if config.splatting_avatar_repo_path is None:
            raise ValueError("splatting_avatar_repo_path e' richiesto per il backend splatting_avatar")
        return SplattingAvatarBackend(
            repo_path=config.splatting_avatar_repo_path,
            output_dir=config.output_dir,
            device=config.device,
        )

    raise ValueError(f"backend di generazione non riconosciuto: {config.backend!r}")
