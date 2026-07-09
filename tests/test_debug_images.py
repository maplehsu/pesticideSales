import cv2
import numpy as np

from core.types import Region
from features.auto_reply.debug_images import save_detection_debug_images


def test_save_detection_debug_images_draws_current_chat_regions(tmp_path):
    image = np.full((300, 500, 3), 255, dtype=np.uint8)

    paths = save_detection_debug_images(
        image,
        str(tmp_path),
        Region(20, 0, 120, 300),
        "auto",
        [],
        current_chat_regions={
            "current_title": Region(150, 10, 120, 30),
            "more_info_button": Region(450, 10, 32, 24),
            "incoming_bubble_search": Region(150, 120, 180, 90),
            "latest_incoming_message": Region(160, 185, 100, 36),
        },
    )

    annotated = cv2.imread(paths["debug_red_dots_annotated"])
    assert annotated is not None
    assert (tmp_path / paths["debug_red_dots_annotated"].split("/")[-1]).exists()
    assert not np.array_equal(annotated, image)
