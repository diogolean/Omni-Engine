"""``animind.matrix.v1`` is the source of truth. Row and column ids stay stable for clients."""
from products.animind_core.matrix import contract


def test_web_rows_and_columns_are_the_same_ids():
    assert contract.MATRIX_VIEWS == ("front", "three_quarter_left", "three_quarter_right", "profile")
    assert contract.MATRIX_MOUTHS == ("X", "A", "B", "C", "D", "E", "F", "G", "H", "smile")
    assert contract.MATRIX_EYES == ("open", "half", "closed", "gaze_left", "gaze_right", "gaze_camera")
    assert contract.MATRIX_BROWS == ("neutral", "raised_max", "frown")
    assert contract.EXPRESSION_ORDER == (
        "neutral", "happy", "smug_smile", "ironic", "angry", "stressed_grimace", "sad", "surprised", "thoughtful",
    )
    assert tuple(contract.EXPRESSIONS) == contract.EXPRESSION_ORDER


def test_factory_view_names_map_to_web_rows():
    assert contract.web_view("left") == "three_quarter_left"
    assert contract.web_view("right") == "three_quarter_right"
    assert contract.pack_view("three_quarter_left") == "left"
    assert contract.pack_view("three_quarter_right") == "right"


def test_script_emotions_resolve_to_the_emotion_sheet():
    assert contract.expression("smile").mouth == "smug_smile"
    assert contract.expression("tense").mouth == "stressed_grimace"
    assert contract.expression("triste").mouth == "sad"
    assert contract.expression("sad").left.inner_drop < 0
    assert contract.MOUTH_SHAPES["sad"].curve == "down"
    assert contract.MOUTH_SHAPES["happy"].curve == "up"
    assert contract.MOUTH_SHAPES["smug_smile"].curve == "up"
    assert contract.MOUTH_SHAPES["surprised"].opening == "round"
    assert contract.MOUTH_SHAPES["angry"].teeth == "clenched"
    assert contract.MOUTH_SHAPES["stressed_grimace"].teeth == "clenched"
    assert contract.MOUTH_SHAPES["thoughtful"].curve == "crooked"
    assert contract.MOUTH_SHAPES["neutral"].curve == "flat"
    assert contract.expression_file("smile") == "expressions/smug_smile.png"
    assert contract.expression_file("triste") == "expressions/sad.png"
    assert contract.document()["mouthShapes"]["sad"]["curve"] == "down"


def test_profile_is_a_required_view():
    assert "profile" in contract.REQUIRED_VIEWS
    assert contract.document()["views"]["required"] == list(contract.REQUIRED_VIEWS)


def test_document_exposes_the_web_columns():
    doc = contract.document()
    assert doc["schema"] == "animind.matrix.v1"
    assert doc["version"] == 1
    assert doc["views"]["matrix"] == list(contract.MATRIX_VIEWS)
    assert [column["id"] for column in doc["columns"]] == [
        *(f"mouth:{name}" for name in contract.MATRIX_MOUTHS),
        *(f"eyes:{name}" for name in contract.MATRIX_EYES),
        *(f"brows:{name}" for name in contract.MATRIX_BROWS),
        *(f"expression:{name}" for name in contract.EXPRESSION_ORDER),
    ]
    assert doc["expressionOrder"] == list(contract.EXPRESSION_ORDER)
    assert set(doc["brows"]["poses"]) == set(contract.MATRIX_BROWS)
