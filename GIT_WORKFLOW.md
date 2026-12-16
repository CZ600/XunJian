# Git 协作总体流程

## 1. 禁止直接在main分支开发

`main` 始终保持可运行，禁止直接提交。

## 2. 开发与同步流程

### 2.1 开始工作前同步最新主分支，减少后续合并冲突

```bash
git switch main # 切换到 main分支，如已在 main分支则忽略该步
git pull --ff-only
```

### 2.2 创建并切换到新分支
```bash
git switch -c <新分支名>
```

### 2.3 此时可进行开发

提交规范:

- `feat`：新增功能
- `fix`：修复问题
- `docs`：文档变更
- `test`：测试变更
- `refactor`：不改变行为的重构
- `chore`：构建、依赖或日常维护

每次提交应尽量保持单一目的。

### 2.4 该分支开发任务完成后

先基于远端最新的 main 对当前分支执行变基

```bash
git fetch origin
git rebase origin/main # 需在开发分支运行
```

如有冲突，解决冲突。解决冲突后:

```bash
git add <已解决的文件>
git rebase --continue
```

若暂时不想解决冲突，则放弃本次变基:

```bash
git rebase --abort
```

运行测试：

```bash
uv run python -m pytest -m "not real_api"
```

### 2.5 测试通过后推送分支：

```bash
git push -u origin <新分支名>
```

随后发起合并请求（Pull Request），说明改动内容。如果评审期间远端 `main` 再次更新，重复上述同步、测试和推送步骤。

合并完成后，切回 main 并同步最新代码，再开始下一项任务。（回到 ## 2. 开发与同步流程）

## 3.注意事项
禁止直接向 main 分支提交代码。
禁止向 main 分支强制推送代码。
禁止使用 git push --force 覆盖远端开发分支。
执行 rebase 前，应确认工作区不存在未妥善保存的修改。
执行 reset --hard 前，必须确认重要修改和提交已经保存在其他分支或远端。
不要随意对多人共享的开发分支执行 rebase。
