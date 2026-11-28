这个分支只用来给 VM 分发发版文件，不放代码。

为什么需要它：Muse 的出口代理只替换 Bearer 头里的密钥，GitHub 的 git 接口只认 Basic 头，
所以 VM 上不能直接 git fetch。改为由 VM 通过 GitHub API（Bearer）下载这里的 okx-release.bundle，
再从这个文件做 git fetch。这样 VM 上的 git 历史与 GitHub 完全一致，deploy.sh 照常可用。

okx-release.bundle：包含 main 分支和全部版本标签。每次发版都会整体替换（本分支会强制推送）。

VM 下载命令（Authorization 头里用保险库的 token 占位符）：
  curl -fsSL -H "Authorization: Bearer <占位符>" -H "Accept: application/vnd.github.raw" \
    -o /home/hatch/workspace/okx-release.bundle \
    "https://api.github.com/repos/tx1ang0303-cloud/PA_MUSE_CLAUDE_V1.0/contents/okx-release.bundle?ref=deploy-bundles"
