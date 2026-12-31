"""Import Aiwake puppets and arenas into Animindly matrix packs."""
from .backgrounds import import_backgrounds
from .importer import import_puppet
from .robot import score as score_robot

__all__ = ["import_puppet", "import_backgrounds", "score_robot"]
