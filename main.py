from __future__ import annotations

import argparse

from core.config import load_config
from core.screen import list_wechat_windows
from features.auto_reply.agent import AutoReplyAgent
from features.group_friend_adder.agent import GroupFriendAdderAgent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="macOS WeChat UI automation tool")
    parser.add_argument("--config", default="config.yaml", help="Path to config YAML")
    parser.add_argument("--mode", choices=("reply", "group-add"), help="Override run.mode")
    parser.add_argument("--dry-run", action="store_true", help="Log actions without clicking, pasting, or sending")
    parser.add_argument("--ignore-cooldown", action="store_true", help="Ignore contact cooldown for this run")
    parser.add_argument("--once", action="store_true", help="Run one polling cycle and exit")
    parser.add_argument("--list-windows", action="store_true", help="List matched WeChat windows and exit")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.mode:
        config["run"]["mode"] = args.mode
    if args.dry_run:
        config["run"]["dry_run"] = True
    if args.ignore_cooldown:
        config["run"]["ignore_cooldown"] = True
    if args.list_windows:
        windows = list_wechat_windows(config["wechat"]["app_name"])
        if not windows:
            print("No WeChat windows matched.")
            return
        for window in windows:
            print(
                "owner={owner} title={title} pid={pid} window_id={wid} bounds={bounds}".format(
                    owner=window.owner_name,
                    title=window.title or "-",
                    pid=window.pid,
                    wid=window.window_id,
                    bounds=window.bounds.__dict__,
                )
            )
        return

    mode = config["run"]["mode"]
    if mode == "reply":
        agent = AutoReplyAgent(config)
        if args.once:
            agent.logger.log_action(
                "auto_reply",
                "start",
                result="ok",
                reason="single_cycle_dry_run" if config["run"].get("dry_run") else "single_cycle_live",
            )
            agent.run_once()
            agent.logger.log_action("auto_reply", "stop", result="ok", reason="single_cycle_complete")
        else:
            agent.run()
    elif mode == "group-add":
        GroupFriendAdderAgent(config).run()
    else:
        raise ValueError(f"Unsupported mode: {mode}")


if __name__ == "__main__":
    main()
