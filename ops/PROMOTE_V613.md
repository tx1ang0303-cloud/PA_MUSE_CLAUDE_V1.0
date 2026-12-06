# 在正式 r6.1.2 上验证 V6.1.3 增量

[运行快照](https://github.com/tx1ang0303-cloud/PA_MUSE_DATA/blob/c01b391894512a1679b4ccb6a7c0e88a06a590b1/2026-12-06_184010/manifest.json)记录正式提交 `8df07fb`。候选在公开提交 [80ba614](https://github.com/tx1ang0303-cloud/PA_MUSE_CLAUDE_V1.0/commit/80ba6143dcb1cef49f6b3c97b6b0e1d614a96e57) 上开发。当前没有取得正式提交的完整源码进行预验。直接部署候选分支可能覆盖正式环境独有的修复。此流程只取 V6.1.3 的单个增量提交，保留正式提交作为父提交。

## 生成待审查的合成提交

在 Muse 的 Linux VM 正式仓库根目录执行。先将已审阅的候选完整 SHA 赋给 `DELTA`。下面的 Bash 命令创建临时工作树，输出合成提交和工作树路径，不切换正式工作树、不推送、不操作交易所。工作树保留供审查。若候选有多个提交、正式版发生变化或合并冲突，停止并核对实际提交关系。

```bash
(
  set -euo pipefail
  : "${DELTA:?请先设置已审阅的候选完整提交 SHA}"
  [[ $DELTA =~ ^[0-9a-f]{40}$ ]]
  repo=$(git rev-parse --show-toplevel)
  cd "$repo"
  py="$repo/.venv-pa/bin/python"
  test -x "$py"
  src=https://github.com/tx1ang0303-cloud/PA_MUSE_CLAUDE_V1.0.git
  base=80ba6143dcb1cef49f6b3c97b6b0e1d614a96e57
  prod=$(git rev-parse --verify '8df07fb^{commit}')
  test "${prod:0:7}" = 8df07fb
  check_prod() {
    test "$(git -C "$repo" rev-parse HEAD)" = "$prod"
    status=$(git -C "$repo" status --porcelain --untracked-files=no)
    test -z "$status"
  }
  check_prod
  tmp=$(mktemp -d /var/tmp/pa-v613.XXXXXXXX)
  wt="$tmp/candidate"
  echo "worktree=$wt"
  git worktree add --detach "$wt" "$prod"
  cd "$wt"
  git fetch --no-tags "$src" "$DELTA"
  test "$(git rev-parse 'FETCH_HEAD^{commit}')" = "$DELTA"
  test "$(git show -s --format=%P "$DELTA")" = "$base"
  git diff --stat "$base" "$prod"
  git diff --stat "$base" "$DELTA"
  git cherry-pick -x "$DELTA"
  candidate=$(git rev-parse HEAD)
  test "$(git show -s --format=%P "$candidate")" = "$prod"
  git diff --check "$prod" "$candidate"
  git diff --exit-code "$prod" "$candidate" -- ops/deploy_target.json
  mkdir "$tmp/home" "$tmp/state" "$tmp/tests"
  env -i HOME="$tmp/home" PATH="$repo/.venv-pa/bin:/usr/bin:/bin" \
    TMPDIR="$tmp/tests" PA_BASE_DIR="$tmp/state" PA_GUARD_BASE="$tmp/state" \
    PA_OKX_PROFILE=demo PYTHONDONTWRITEBYTECODE=1 \
    "$py" -m pytest -q tests
  check_prod
  git diff --stat "$prod" "$candidate"
  printf 'prod=%s\ndelta=%s\ncandidate=%s\nworktree=%s\n' "$prod" "$DELTA" "$candidate" "$wt"
)
```

保留终端汇总的完整 SHA 和测试结果。用 `git diff <正式SHA> <合成SHA>` 审查实际变化。若有冲突，在输出的临时工作树内检查，放弃时用 `git cherry-pick --abort`。合并顺利也要检查[先前部署记录](https://github.com/tx1ang0303-cloud/PA_MUSE_DATA/blob/c01b391894512a1679b4ccb6a7c0e88a06a590b1/2026-12-06_184010/deploy_history.jsonl)记载的持仓认领修复。成交与持仓记录的时间相差 1 毫秒、订单号和数量均吻合时，既有 5000 毫秒容差应继续有效。手动仓的预算按建仓时间区分生命周期，两者用途不同。确认保留原版认仓回归测试，检查加减仓、反手及失败回读测试。核对运行版本标识与拟发布版本是否一致。

## 在临时工作树单独提交版本号

公开增量沿用开发基线的版本字符串，以免覆盖正式版的版本变化。先在原仓运行 `git show 8df07fb:auto_trade_cycle.py | grep '^CONFIG_VERSION'`，确认实际版本仍为 r6.1.2。在上一步输出的临时工作树中核对 `git rev-parse HEAD` 与输出的 `candidate` 相同，确认 `CONFIG_VERSION` 仍与正式基线一致。若正式版本或提交发生变化，停止并重新定位基线。

在该临时工作树把 `auto_trade_cycle.py` 的 `CONFIG_VERSION` 改为 `2026-12-07-r6.1.3`。用 `git grep -n -F 'CONFIG_VERSION' -- tests` 找到核对当前版本的精确断言。开发基线中该断言在 `tests/test_macro_trend_3r_profile.py`。只同步当前版本的断言，不改历史测试数据、部署指针和其他正式代码。检查 `git diff` 后仅暂存对应文件，`git diff --cached --check` 通过后，用 `git commit -m 'Set release version to 2026-12-07-r6.1.3'` 单独提交。这样功能补丁的父提交仍为正式基线，版本提交的父提交为功能补丁。

在临时工作树对**含版本提交的最终 HEAD** 重跑隔离测试。将下面的 `PROD_REPO`、`PATCH_SHA` 和 `PROD_SHA` 分别设为正式仓库绝对路径、前一段输出的 `candidate` 和 `prod` 完整 SHA。测试通过后，使用新输出的 `release` SHA 部署。

```bash
(
  set -euo pipefail
  : "${PROD_REPO:?}" "${PATCH_SHA:?}" "${PROD_SHA:?}"
  test "$(git show -s --format=%P HEAD)" = "$PATCH_SHA"
  test "$(git show -s --format=%P "$PATCH_SHA")" = "$PROD_SHA"
  test "$(git -C "$PROD_REPO" rev-parse HEAD)" = "$PROD_SHA"
  git diff --exit-code HEAD
  git diff --check "$PROD_SHA" HEAD
  git diff --exit-code "$PROD_SHA" HEAD -- ops/deploy_target.json
  git diff "$PATCH_SHA" HEAD
  testdir=$(mktemp -d /var/tmp/pa-v613-release.XXXXXXXX)
  mkdir "$testdir/home" "$testdir/state" "$testdir/tmp"
  env -i HOME="$testdir/home" PATH="$PROD_REPO/.venv-pa/bin:/usr/bin:/bin" \
    TMPDIR="$testdir/tmp" PA_BASE_DIR="$testdir/state" PA_GUARD_BASE="$testdir/state" \
    PA_OKX_PROFILE=demo PYTHONDONTWRITEBYTECODE=1 \
    "$PROD_REPO/.venv-pa/bin/python" -m pytest -q tests
  git diff --exit-code HEAD
  printf 'release=%s\n' "$(git rev-parse HEAD)"
)
```

## 部署与验收由正式发布流程负责

上面的流程到测试结束为止。部署时使用审查过的**合成完整 SHA**。在正式仓库再次核实 `HEAD` 仍是记录的正式 SHA、已跟踪文件干净、自动部署目标不会把版本切回，并避开其他发布任务。现有 `deploy.sh` 会等待交易周期锁、检查工作树、切换版本、编译和测试，失败时尝试回滚。它没有在锁内比对预期旧 SHA 的参数。核实没有其他部署进程同时切版本后，按现有发布流程运行 `TMPDIR=/var/tmp bash deploy.sh <合成完整SHA>`。保留旧完整 SHA 以备按同样方式回退。回退代码不会还原交易所订单或持仓状态。

核对下一轮运行快照的完整提交、实际配置和手动保护状态。存在 SOXL 手动仓时，检查交易所现存保护单的触发价、方向与数量。看到 `ALERT` 或 `confirmed=false` 时仍需核实实际覆盖。不要靠开新仓验证。完成审查或回退后，用 `git worktree remove <打印的临时工作树路径>` 清理对应工作树。本流程不更新 `main` 或自动部署指针。
