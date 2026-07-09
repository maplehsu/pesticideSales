# Project Notes

This project automates the macOS WeChat client through UI automation only.

Hard boundaries:

- Do not use WeChat hooks.
- Do not modify the WeChat client.
- Do not use Web WeChat.
- Keep business logic out of `core/`.
- Save screenshots for key actions.
- Write structured logs for all actions.
- Keep auto-reply and group friend adding business logic separated.

Testing:

- When code changes need verification, use pytest from the project virtual environment.
- Preferred command: `.venv/bin/python -m pytest`

Debug image annotations:

- `chat_list`: 聊天列表区域。
- `red_dot_region`: 未读红点检测区域。
- `contact_region`: 聊天列表联系人名称 OCR 区域。
- `message_region`: 聊天列表消息预览 OCR 区域。
- `click_image_point`: 准备点击进入会话的图像坐标点。
- `current_title`: 当前聊天标题 OCR 区域。
- `more_info_button`: 右上角更多信息按钮区域。
- `more_info_panel`: 群聊/会话更多信息侧边面板区域。
- `selected_chat_contact`: 当前选中聊天在左侧列表中的联系人 OCR 区域。
- `incoming_bubble_search`: 当前聊天中用于搜索 incoming 消息气泡的区域。
- `latest_incoming_message`: 最新收到消息 OCR 区域。
- `target_group_row`: 目标群所在的聊天列表行区域。
- `target_group_name_ocr`: 目标群名称 OCR 区域。
- `target_group_click`: 打开目标群时使用的点击点标注。
- `view_more_members_button`: 群成员面板中的“查看更多成员”按钮区域。

Debug annotation maintenance:

- When changing annotation keys or labels in `features/auto_reply/debug_images.py`, or adding new `current_chat_regions` annotations, update this section in `AGENTS.md` in the same change.
- Auto-reply and group friend adding share the debug annotation file, but their business logic must remain separated.
- After adding key annotations, add or update matching tests and verify with `.venv/bin/python -m pytest` when code changes need verification.
