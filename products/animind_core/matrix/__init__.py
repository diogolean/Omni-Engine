"""One puppet matrix for every character: the contract, the checks, and the offline cut.

``contract`` is the data. ``pack`` reads a puppet folder into it. ``compose`` draws a cell.
``gates`` scores a pack. ``repair`` fixes what needs no image model. ``settle`` runs that loop
after a generation and decides ``ready``. ``python -m products.animind_core.matrix`` is the runner.
"""
from .contract import (
    EXPRESSION_ORDER,
    EXPRESSIONS,
    LIDS,
    MATRIX_BROWS,
    MATRIX_EYES,
    MATRIX_MOUTHS,
    MATRIX_VIEWS,
    MOUTHS,
    SCHEMA,
    VISEMES,
)

__all__ = [
    "EXPRESSIONS", "EXPRESSION_ORDER", "LIDS", "MATRIX_BROWS", "MATRIX_EYES", "MATRIX_MOUTHS", "MATRIX_VIEWS",
    "MOUTHS", "SCHEMA", "VISEMES",
]
