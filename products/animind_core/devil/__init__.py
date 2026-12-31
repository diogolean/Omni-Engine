"""Devil puppet pack for ``animind.matrix.v1``. Cut with the Aiwake factory matte."""

__all__ = ["EXTRA_GATES", "build_pack", "run_extra"]


def __getattr__(name: str):
    if name == "build_pack":
        from .build import build_pack
        return build_pack
    if name in {"EXTRA_GATES", "run_extra"}:
        from .gates import EXTRA_GATES, run_extra
        return EXTRA_GATES if name == "EXTRA_GATES" else run_extra
    raise AttributeError(name)
