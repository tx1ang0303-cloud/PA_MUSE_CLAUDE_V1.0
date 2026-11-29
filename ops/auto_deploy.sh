#!/usr/bin/env bash
# 自动部署（2026-11-29 r2.3 新增）：Muse 定时运行（每小时一次）。
#
# 闭环：Claude 的自动审查改好代码、测试通过、打版本号后，把版本号写进 main 分支的
# ops/deploy_target.json；本脚本发现目标版本和 VM 当前版本不同，就调用 deploy.sh 部署
# （deploy.sh 会等当前交易周期结束、编译检查、跑 tests/，任何一步失败都自动回滚到原版本）。
# 每次真正尝试部署都在 deploy_history.jsonl 记一行（带 epoch），随每日数据导出上传，审查时核对。
#
# 安全约束：
#   - 只部署 v 开头、且提交在 main 分支历史上的版本号（不会部署任意分支）；
#   - VM 上有未提交的代码改动时 deploy.sh 拒绝部署（不覆盖手工改动）；
#   - 同一个目标版本连续失败 3 次就不再重试，等审查给出新的目标；
#   - 代码仓库是公开的，拉取不需要凭据；本脚本不读取、不打印任何密钥。
#
# 用法（仓库根目录）：bash ops/auto_deploy.sh
# 首次（VM 当前版本里还没有本脚本）：
#   git fetch https://github.com/tx1ang0303-cloud/PA_MUSE_CLAUDE_V1.0.git main
#   git show FETCH_HEAD:ops/auto_deploy.sh > /tmp/auto_deploy.sh
#   REPO_DIR=/home/hatch/workspace/okx-demo-setup bash /tmp/auto_deploy.sh
#
# 整个脚本包在 main() 里：deploy.sh 切换版本时会改动本文件，bash 先读完函数再执行，不受影响。
set -uo pipefail

REPO_URL="${REPO_URL:-https://github.com/tx1ang0303-cloud/PA_MUSE_CLAUDE_V1.0.git}"
BUNDLE_URL="${BUNDLE_URL:-https://api.github.com/repos/tx1ang0303-cloud/PA_MUSE_CLAUDE_V1.0/contents/okx-release.bundle?ref=deploy-bundles}"
MAX_FAILS="${MAX_FAILS:-3}"

main() {
  cd "${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}" || exit 1
  PY="${PY:-.venv-pa/bin/python}"
  local deploy="${DEPLOY_CMD:-./deploy.sh}"

  # 1. 拉取：先走 HTTPS（公开仓库，不需要凭据）；失败再下载发版文件（bundle，同样不需要凭据）
  if git remote get-url origin >/dev/null 2>&1; then
    git remote set-url origin "$REPO_URL"
  else
    git remote add origin "$REPO_URL"
  fi
  if ! git fetch --quiet --tags origin "+refs/heads/main:refs/remotes/origin/main"; then
    echo "HTTPS 拉取失败，改用发版文件（bundle）"
    local bundle="${BUNDLE_PATH:-/tmp/okx-release.bundle}"
    if curl -fsSL -H "Accept: application/vnd.github.raw" -o "$bundle" "$BUNDLE_URL" \
        && git bundle verify -q "$bundle" >/dev/null 2>&1; then
      # deploy.sh 自己也会 git fetch origin：让 origin 指向刚下载的 bundle，两边拿到的是同一份
      git remote set-url origin "$bundle"
      if ! git fetch --quiet --tags origin "+refs/heads/main:refs/remotes/origin/main"; then
        record "" "" fetch_failed "bundle 已下载但拉取失败"
        return 1
      fi
    else
      record "" "" fetch_failed "HTTPS 与 bundle 都拉取失败"
      return 1
    fi
  fi

  # 2. 读目标版本（以 GitHub 上 main 分支为准，不看本地工作区）
  local target current
  target=$(git show origin/main:ops/deploy_target.json 2>/dev/null \
    | "$PY" -c 'import json,sys; print(json.load(sys.stdin).get("tag") or "")' 2>/dev/null)
  if [ -z "$target" ]; then
    echo "main 分支上没有 ops/deploy_target.json 或格式不对，不部署"
    return 0
  fi
  current=$(git describe --tags --exact-match HEAD 2>/dev/null || git rev-parse --short HEAD)

  # 3. 校验目标（同一个目标被拒只记一次，不每小时刷屏）
  case "$target" in
    v*) ;;
    *) reject_once "$current" "$target" "版本号不是 v 开头"; return 1 ;;
  esac
  if ! git rev-parse -q --verify "refs/tags/$target" >/dev/null; then
    reject_once "$current" "$target" "仓库里没有这个版本号"
    return 1
  fi
  if [ "$(git rev-parse "$target^{commit}")" = "$(git rev-parse HEAD)" ]; then
    echo "已是目标版本 $target，无需部署"
    return 0
  fi
  if ! git merge-base --is-ancestor "$target^{commit}" origin/main; then
    reject_once "$current" "$target" "该版本不在 main 分支历史上"
    return 1
  fi
  local fails
  fails=$(fail_count "$target")
  if [ "${fails:-0}" -ge "$MAX_FAILS" ]; then
    echo "目标 $target 已连续部署失败 $fails 次，不再重试，等审查给出新的目标版本"
    return 1
  fi

  # 4. 部署（deploy.sh 失败会自动回滚；输出追加到 auto_deploy.log）
  echo "部署 $current -> $target（详细输出见 auto_deploy.log）"
  {
    echo "===== $(date '+%Y-%m-%d %H:%M:%S %z') 部署 $current -> $target ====="
  } >>auto_deploy.log
  if "$deploy" "$target" >>auto_deploy.log 2>&1; then
    record "$current" "$target" ok ""
    echo "已部署 $target"
    return 0
  fi
  record "$current" "$target" failed "$(tail -n 5 auto_deploy.log | tr '\n' ' ' | cut -c1-400)"
  echo "部署 $target 失败（已回滚），见 auto_deploy.log"
  return 1
}

# 记一行部署记录：record <原版本> <目标版本> <结果 ok/failed/rejected/fetch_failed> <说明>
record() {
  "${PY:-.venv-pa/bin/python}" - "$@" >>deploy_history.jsonl <<'PYEOF'
import json, subprocess, sys, time
frm, to, result, detail = (sys.argv[1:] + ["", "", "", ""])[:4]
try:
    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                          text=True, timeout=20).stdout.strip()
except Exception:
    head = ""
print(json.dumps({"epoch": round(time.time(), 1), "ts": time.strftime("%Y-%m-%d %H:%M:%S %z"),
                  "from": frm, "to": to, "result": result, "head": head, "detail": detail},
                 ensure_ascii=False))
PYEOF
}

reject_once() {
  echo "不部署 $2：$3"
  if [ "$(last_result "$2")" != "rejected" ]; then
    record "$1" "$2" rejected "$3"
  fi
}

# 某个目标版本最近一条记录的结果（没有记录时为空）
last_result() {
  if [ ! -f deploy_history.jsonl ]; then
    return
  fi
  "${PY:-.venv-pa/bin/python}" - "$1" <<'PYEOF'
import json, sys
target, last = sys.argv[1], ""
for line in open("deploy_history.jsonl", encoding="utf-8"):
    try:
        row = json.loads(line)
    except ValueError:
        continue
    if row.get("to") == target:
        last = row.get("result") or ""
print(last)
PYEOF
}

# 目标版本从最近一次成功（或别的结果）之后连续失败的次数
fail_count() {
  if [ ! -f deploy_history.jsonl ]; then
    echo 0
    return
  fi
  "${PY:-.venv-pa/bin/python}" - "$1" <<'PYEOF'
import json, sys
target, n = sys.argv[1], 0
for line in open("deploy_history.jsonl", encoding="utf-8"):
    try:
        row = json.loads(line)
    except ValueError:
        continue
    if row.get("to") != target:
        continue
    n = n + 1 if row.get("result") == "failed" else 0
print(n)
PYEOF
}

main "$@"; exit $?
