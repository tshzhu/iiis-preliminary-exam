# Cheatsheet 模板

本项目的 LaTeX cheatsheet 模板基于 [Emptope/CheatSheet](https://github.com/Emptope/CheatSheet) 修改，采用 A4 竖向页面与四栏排版，供五个复习模块的独立文档和汇总文档共同使用。

## 字体

- Latin 字体：SF Compact Text，Regular、SemiBold、SemiBlack 及相应字形变体。
- 中文字体：PingFang SC，Regular、SemiBold、SemiBlack。
- 数学字体：Computer Modern。

模板使用 XeLaTeX 加载 `fonts/` 中的字体文件。正文和数学行内字号为 `5 pt`，正文基线间距为 `6 pt`；数学上下标字号分别为 `4.2 pt` 和 `3.3 pt`。

## 排版层级

| 命令 | 用途 | 字号与字重 | 导航标记 |
|---|---|---|---|
| `\section` | 模块标题 | `10.5 pt`，SemiBlack | 无 |
| `\subsection` | 考纲大考点 | `8.5 pt`，SemiBold | `§` |
| `\subsubsection*` | 知识单元、题型或推导 | `7 pt`，SemiBold | `\blacktriangleright` |
| `\paragraph` | 单元内短标签 | `5.8 pt`，SemiBlack，run-in | 无 |

标题使用黑色，通过字号和字重区分层级。正文语义标记使用红色 `Exam`、绿色 `Deriv:`、灰色中文说明和紫色 `Beyond`。正文以黑色为主。

## 页面

- 页面：A4 竖向。
- 页边距：左右 `0.10 cm`，上下 `0.20 cm`。
- 栏数：4 栏；栏宽 `5.07 cm`，栏间距 `0.2 cm`。
- 段落不缩进；列表和公式采用紧凑间距，以适配复习资料的高信息密度。

## 文件结构

- `cheatsheet.tex` 是汇总入口，按模块顺序载入五份子文档。
- `cheatsheet.pdf` 是汇总排版结果。
- `config/style.tex` 定义页面、字体和标题样式；`config/commands.tex` 定义共享命令和语义标记。
- `fonts/` 保存模板使用的 Latin 与中文字体文件。
- 五个模块的源文件和独立 PDF 保留在各自模块目录。
