from avatar_engine.config import RenderingConfig, ZmqConfig
from avatar_engine.rendering.base import RendererBackend

__all__ = ["RendererBackend", "build_renderer_backend"]


def build_renderer_backend(config: RenderingConfig, zmq_config: ZmqConfig) -> RendererBackend:
    if config.backend == "unity_zmq":
        from avatar_engine.rendering.unity_bridge import UnityZmqRenderer

        return UnityZmqRenderer(zmq_config)

    if config.backend == "python_gsplat":
        from avatar_engine.rendering.gaussian_splat_renderer import PythonGaussianSplatRenderer

        return PythonGaussianSplatRenderer()

    if config.backend == "null":
        from avatar_engine.rendering.base import RendererBackend as _RendererBackend

        class _NullRenderer(_RendererBackend):
            name = "null"

            def load_avatar(self, asset: object) -> None:
                pass

            def push_state(self, state_message: object) -> None:
                pass

        return _NullRenderer()

    raise ValueError(f"backend di rendering non riconosciuto: {config.backend!r}")
