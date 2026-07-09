import numpy as np

from core.config import DEFAULT_CONFIG
from features.auto_reply.chat_list_locator import locate_chat_list, ratio_region


def test_auto_chat_list_region_does_not_exceed_fallback_tolerance():
    image = np.full((1722, 3024, 3), 245, dtype=np.uint8)
    fallback = ratio_region(image, DEFAULT_CONFIG["chat_list"]["fallback_region"])
    # Simulate the true chat-list/chat-content divider near the configured fallback edge.
    image[:, fallback.right : fallback.right + 3] = 120
    # Simulate a stronger but wrong vertical edge inside the chat content.
    image[:, fallback.right + 67 : fallback.right + 70] = 0

    located = locate_chat_list(image, DEFAULT_CONFIG)
    max_right = fallback.right + int(image.shape[1] * DEFAULT_CONFIG["chat_list"]["auto"]["right_extra_ratio"])

    assert located.region.right <= max_right
