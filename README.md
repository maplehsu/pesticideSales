# macOS 微信 UI 自动化工具

本项目仅通过截图、OCR、OpenCV、鼠标与键盘模拟来自动化 macOS 微信客户端。

项目不使用微信 Hook，不修改微信客户端，也不使用 Web 微信。

## 第一阶段

第一阶段实现私聊自动回复：

1. 查找并激活微信窗口。
2. 点击微信窗口，使其前置并获得焦点。
3. 截取真实窗口画面。
4. 在左侧聊天列表中检测未读红点。
5. OCR 识别联系人名称和消息预览。
6. 跳过识别不确定、疑似群聊、命中屏蔽规则、重复或冷却期内的消息。
7. 打开私聊窗口。
8. OCR 识别最新消息。
9. 粘贴配置好的回复内容。
10. 发送回复。
11. 保存关键截图，并写入 JSON Lines 格式的动作日志。

## 第二阶段边界

群成员添加好友功能目前只保留脚手架。

该能力拥有独立的功能包和状态边界，但在当前阶段不会发送好友申请。

## 目录结构

```text
.
├── AGENTS.md                         # 项目协作与实现边界说明
├── README.md                         # 项目说明文档
├── config.yaml                       # 行为配置、阈值、安全限制和功能开关
├── main.py                           # 命令行入口
├── requirements.txt                  # Python 依赖列表
├── core/                             # 通用底层能力，不放业务逻辑
│   ├── actions.py                    # 鼠标、键盘、窗口等 UI 操作封装
│   ├── config.py                     # 配置加载与校验
│   ├── detector.py                   # 图像检测与界面元素识别
│   ├── logger.py                     # 结构化动作日志
│   ├── memory.py                     # 状态读写与去重记忆
│   ├── ocr.py                        # OCR 识别封装
│   ├── safety.py                     # 安全规则、关键词、冷却与限流判断
│   ├── screen.py                     # 截图与屏幕相关工具
│   ├── stopper.py                    # 停止信号处理
│   └── types.py                      # 共享数据类型
├── features/                         # 业务功能模块
│   ├── auto_reply/                   # 私聊自动回复功能
│   │   ├── agent.py                  # 自动回复主流程
│   │   ├── chat_reader.py            # 聊天内容读取
│   │   └── reply_engine.py           # 回复生成与选择逻辑
│   └── group_friend_adder/           # 群成员添加好友功能脚手架
│       ├── agent.py                  # 添加好友流程入口
│       ├── friend_checker.py         # 好友状态检查
│       ├── friend_requester.py       # 好友申请动作封装
│       ├── group_locator.py          # 群聊定位
│       ├── member_scanner.py         # 群成员扫描
│       └── quota.py                  # 配额与频率限制
├── data/                             # 本地状态和业务数据
│   ├── contact_cooldown.json         # 联系人回复冷却状态
│   ├── friend_request_state.json     # 第二阶段预留的好友申请状态
│   ├── friends.csv                   # 好友相关数据
│   ├── group_rules.yaml              # 群相关规则配置
│   └── processed_messages.json       # 已处理消息去重状态
├── logs/                             # 运行日志与关键截图
│   ├── actions.log                   # JSON Lines 动作审计日志
│   └── screenshots/                  # 关键操作截图
└── tests/                            # 自动化测试
    ├── test_config.py                # 配置测试
    ├── test_memory.py                # 状态读写测试
    ├── test_reply_engine.py          # 回复逻辑测试
    └── test_safety.py                # 安全规则测试
```

## 安装

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

macOS 需要为运行本项目的终端或应用授予“辅助功能”和“屏幕录制”权限。

## 运行

试运行：

```bash
python main.py --mode reply --dry-run
```

只跑一轮诊断：

```bash
python main.py --mode reply --dry-run --once
```

真实自动回复：

```bash
python main.py --mode reply
```

按 ESC 或 Ctrl-C 停止。

## 重要文件

- `config.yaml`：行为、阈值、安全限制和功能开关。
- `logs/actions.log`：JSON Lines 格式的动作审计日志。
- `logs/screenshots/`：关键步骤截图。
- `data/processed_messages.json`：消息去重状态。
- `data/contact_cooldown.json`：按联系人记录的回复冷却状态。
- `data/friend_request_state.json`：第二阶段预留状态。

## 安全默认值

- 默认跳过疑似群聊。
- OCR 置信度低于阈值时跳过。
- 命中付款、密码、退款、验证码等屏蔽关键词时跳过。
- 每个联系人都有回复冷却时间。
- 每小时回复数量有上限。
- 所有状态写入都使用临时文件替换，降低文件损坏风险。
