from core.config import load_config


def test_load_config_merges_defaults(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("auto_reply:\n  default_reply: ok\n", encoding="utf-8")

    config = load_config(path)

    assert config["auto_reply"]["default_reply"] == "ok"
    assert config["wechat"]["app_name"] == "WeChat"
    assert config["run"]["mode"] == "reply"


def test_current_chat_message_region_prefers_bottom_latest_message():
    from core.config import DEFAULT_CONFIG

    current_chat = DEFAULT_CONFIG["current_chat"]

    assert current_chat["incoming_y_ratio"] >= 0.70
    assert current_chat["incoming_height_ratio"] <= 0.18
    assert current_chat["incoming_bubble_right_ratio"] == 0.71
    assert current_chat["incoming_bubble_search_y_ratio"] <= 0.10
    assert current_chat["incoming_bubble_search_bottom_ratio"] <= 0.9
