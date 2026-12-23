#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p logs

program=./build/mt_standard
config=configs/standard3.yaml

if [[ ! -x "$program" || ! -r "$config" ]]; then
    echo "请检查可执行文件 $program 和配置文件 $config" >&2
    exit 1
fi

if screen -S qianli -Q windows >/dev/null 2>&1; then
    echo "qianli 会话已在运行"
    exit 0
fi

exec screen -dmS qianli -L -Logfile "logs/$(date +%F_%H-%M-%S).screenlog" "$program" "$config"
