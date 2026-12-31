"""Jesus matrix scoring treats the profile as optional and keeps emotion mouth shapes."""
from products.animind_core import jesus_matrix
from products.animind_core.matrix import contract, gates, pack
from products.animind_core.matrix.pack import Pack


def test_jesus_views_complete_without_profile():
    found = Pack(pack.Path("."), "jesus", True, {name: None for name in jesus_matrix.JESUS_VIEWS}, "core")
    check = jesus_matrix.views_complete(found)
    assert check.passed
    assert check.limit == 3


def test_jesus_emotion_mouths_match_the_shape_table():
    colours = jesus_matrix._lip_colours((214, 168, 138))
    mouths = jesus_matrix._emotion_mouths(96, colours, 1.0)
    assert set(mouths) == set(contract.EXPRESSION_ORDER)
    for name, image in mouths.items():
        sprite = pack.Sprite(image, 0, 0)
        fault = gates.shape_fault(name, gates.mouth_shape(sprite), "front")
        assert fault == "", f"{name}: {fault}"
