#!/usr/bin/env bash
# 在 VM 上部署指定版本（2026-11-29 审查新增）。
# 用法：./deploy.sh <tag 或分支>      例：./deploy.sh v2026.11.29-r2
#
# 流程：等当前交易周期跑完 -> 工作区有未提交的代码改动就拒绝部署 -> 切到指定版本
#       -> 编译检查 -> 跑 tests/；任何一步失败都自动切回原来的版本。
# 部署期间脚本持有 auto_trade.lock，cron 新一轮抢不到锁会直接跳过，不会和部署撞车。
#
# 首次部署（VM 上的基线里还没有本脚本）：从要部署的版本里取出脚本，放到仓库外运行：
#   git fetch origin
#   git show <tag>:deploy.sh > /tmp/deploy.sh && bash -n /tmp/deploy.sh
#   REPO_DIR=/home/hatch/workspace/okx-demo-setup bash /tmp/deploy.sh <tag>
#
# 整个脚本包在 main() 里：bash 会先读完函数再执行，所以 checkout 改动本脚本时不会执行到一半变样。
set -euo pipefail

main() {
  local ref="${1:?用法：./deploy.sh <tag 或分支>}"
  cd "${REPO_DIR:-$(cd "$(dirname "$0")" && pwd)}"
  local py=.venv-pa/bin/python

  exec 9>auto_trade.lock
  echo "等待当前交易周期结束……"
  flock 9

  if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    echo "VM 上有未提交的代码改动，先提交或撤销后再部署："
    git status --short --untracked-files=no
    exit 1
  fi

  PREV=$(git rev-parse HEAD)

  git fetch --quiet --tags origin
  git checkout --quiet --detach "$ref" || rollback

  "$py" -m py_compile auto_trade_cycle.py run_pa_with_vault.py pa_headless_run.py \
    PA_Agent/pa_agent/ai/decision_stance.py PA_Agent/pa_agent/ai/prompt_assembler.py \
    PA_Agent/pa_agent/util/trade_metrics.py || rollback
  local f
  for f in trade_guard.py pa_agent_bridge_live_soxl.py; do
    if [ -f "$f" ]; then
      "$py" -m py_compile "$f" || rollback
    fi
  done
  if [ -d tests ]; then
    "$py" -m pytest -q tests || rollback
  else
    echo "（该版本没有 tests/ 目录，跳过测试；例如回滚到 git 化之前的基线）"
  fi

  echo "已部署 $ref（$(git rev-parse --short HEAD)），上一个版本 ${PREV:0:8}。下一轮 cron 起生效。"
}

rollback() {
  echo "部署失败，回滚到 ${PREV:0:8}"
  git checkout --quiet --detach "$PREV"
  exit 1
}

main "$@"; exit $?
