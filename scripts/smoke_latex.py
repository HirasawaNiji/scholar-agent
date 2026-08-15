"""Smoke test: XeLaTeX compile chain via the project's own compiler.

Writes a minimal Chinese document (ctex + hyperref + footnote) into a temp
dir and compiles it. The first run triggers MiKTeX auto package install,
so the timeout is generous.
"""

import asyncio
import tempfile
from pathlib import Path

from scholar_agent.config import Settings
from scholar_agent.latex.compiler import compile_latex

_DOC = r"""\documentclass[12pt]{article}
\usepackage[UTF8]{ctex}
\usepackage{hyperref}
\begin{document}
\section{编译链冒烟}
这是一个中文编译测试\footnote{Source: sample, excerpt~0001}。
数学公式 $E = mc^2$ 与引用测试。
\end{document}
"""


async def main() -> None:
    with tempfile.TemporaryDirectory(prefix="latex-smoke-") as tmp:
        work = Path(tmp)
        (work / "main.tex").write_text(_DOC, encoding="utf-8")
        s = Settings(compile_timeout=600)
        result = await compile_latex(work, settings=s)
        print("success:", result.success)
        print("pdf:", result.pdf_path.exists() if result.pdf_path else False)
        if not result.success:
            print("errors:", result.errors[:5])
            print("log tail:", result.log_text[-800:])


if __name__ == "__main__":
    asyncio.run(main())
