这个分支只用来给 VM 分发发版文件，不放代码。

代码仓库已公开（2026-11-29）：VM 上直接 git fetch（HTTPS）即可，不需要凭据；
Muse 的 ops/auto_deploy.sh 先走 HTTPS，失败时才下载这里的 okx-release.bundle 再从文件 git fetch。

okx-release.bundle：包含 main 分支和全部版本标签，每次发版更新。

手动下载命令（公开仓库，不需要 Authorization 头）：
  curl -fsSL -H "Accept: application/vnd.github.raw" -o /tmp/okx-release.bundle \
    "https://api.github.com/repos/tx1ang0303-cloud/PA_MUSE_CLAUDE_V1.0/contents/okx-release.bundle?ref=deploy-bundles"
  git remote set-url origin /tmp/okx-release.bundle && git fetch --tags origin
