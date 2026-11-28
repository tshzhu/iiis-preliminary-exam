# CheatSheet Template

This A4 portrait, four-column template is adapted from [Emptope/CheatSheet](https://github.com/Emptope/CheatSheet).

## Requirements

Compile with XeLaTeX. The template uses SF Compact Text for Latin text, PingFang SC for Chinese text, and Computer Modern for mathematics. Page layout and shared commands are defined in `config/style.tex` and `config/commands.tex`.

> [!IMPORTANT]
> SF Compact Text and PingFang SC are proprietary Apple fonts. Under Apple's applicable license, use them only on Apple systems. Their presence in this repository does not grant permission to use them on other platforms or redistribute the font files. Obtain and use them only as authorized by Apple.

## Layout

- A4 portrait, four columns, with `5 pt` body text.
- `\section`, `\subsection`, `\subsubsection*`, and `\paragraph` provide module, syllabus-topic, knowledge-unit, and inline-label hierarchy.
- Headings are black; red, green, gray, and purple are reserved for semantic text markers.

The consolidated source is `cheatsheet.tex`. Module sources and standalone PDFs are kept in their respective module directories.
