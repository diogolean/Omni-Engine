"""Visual QA judge. Scores can block. They never approve a puppet."""

from .observe import observe_video

__all__ = ["observe_video"]
