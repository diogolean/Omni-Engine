"""CI entry for the animind landmark detector. The full plate suite lives with the product tests."""
from products.animind_core.tests.test_landmark_accuracy import (  # noqa: F401
    test_landmark_error_stays_under_three_percent_of_face_width,
)
from products.animind_core.tests.test_landmarks import (  # noqa: F401
    test_anchors_accept_an_image_or_a_record,
    test_character_plates_and_overlays,
    test_detect_is_deterministic_on_a_drawn_face,
    test_public_domain_photos_and_overlays,
)
