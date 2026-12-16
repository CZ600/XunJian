# Issue Tracker：本地 Markdown

本仓库的问题与规格存放为 `.scratch/` 下的 Markdown 文件。

## 约定

- 每项功能使用一个目录：`.scratch/<feature-slug>/`
- 规格文件为：`.scratch/<feature-slug>/spec.md`
- 实现任务存放在 `.scratch/<feature-slug>/issues/<NN>-<slug>.md`
- 实现任务从 `01` 开始编号，每项任务使用一个文件
- 分诊状态记录在文件顶部附近的 `Status:` 字段
- 评论与讨论追加到文件底部的 `## Comments` 下

## 发布到 Issue Tracker

当技能要求“发布到 Issue Tracker”时，在 `.scratch/<feature-slug>/` 下创建对应文件。

## 获取任务

读取用户提供路径或编号所对应的本地 Markdown 文件。

## Wayfinding 操作

- Map：`.scratch/<effort>/map.md`
- 子任务：`.scratch/<effort>/issues/NN-<slug>.md`
- `Type:` 记录任务类型
- `Status:` 记录 `claimed` 或 `resolved`
- `Blocked by:` 记录阻塞任务编号
- 领取任务时，将状态改成 `claimed`
- 完成任务时，在 `## Answer` 下追加答案并将状态改成 `resolved`

## 语言要求

所有文档的正文统一使用中文。包括 User Stories、Implementation Decisions、Testing Decisions等。
