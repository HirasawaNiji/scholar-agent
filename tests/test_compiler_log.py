"""Structured LaTeX log parsing + deterministic ghost-pointer repair."""

from __future__ import annotations

from pathlib import Path

from scholar_agent.latex.compiler import (
    CompileResult,
    LatexError,
    parse_latex_log,
    remove_dangling_graphics,
)


def test_file_not_found_extraction():
    log = r"! LaTeX Error: File `images/ghost_abc.jpg' not found." "\n" r"l.45 ...cludegraphics"
    errors = parse_latex_log(log)
    assert any(e.category == "file_not_found" and "ghost_abc.jpg" in e.message for e in errors)


def test_fatal_error_with_line_number():
    log = "! Undefined control sequence.\nl.12 \\badcommand"
    errors = parse_latex_log(log)
    fatal = [e for e in errors if e.category == "fatal"]
    assert fatal and fatal[0].line == 12
    assert "Undefined control sequence" in fatal[0].message


def test_overfull_extraction():
    errors = parse_latex_log("Overfull \\hbox (12.34pt too wide) in paragraph")
    assert errors and errors[0].category == "overfull"


def test_summarize_success_and_failure():
    ok = CompileResult(success=True, returncode=0)
    assert ok.summarize() == "Compilation succeeded."

    bad = CompileResult(
        success=False,
        returncode=1,
        errors=[LatexError(category="fatal", message="boom", line=3, file="main.tex")],
    )
    summary = bad.summarize()
    assert "FAILED" in summary and "boom" in summary and "line 3" in summary


def test_remove_dangling_graphics(tmp_path: Path):
    (tmp_path / "images").mkdir()
    (tmp_path / "images" / "real.png").write_bytes(b"png")
    (tmp_path / "main.tex").write_text(
        r"\documentclass{article}" "\n"
        r"\begin{document}" "\n"
        r"\begin{figure}[h]\includegraphics{images/real.png}\end{figure}" "\n"
        r"\begin{figure}[h]\includegraphics{images/ghost.png}\end{figure}" "\n"
        r"\includegraphics[max width=0.8\textwidth]{images/ghost2.png}" "\n"
        r"\end{document}",
        encoding="utf-8",
    )

    touched = remove_dangling_graphics(tmp_path)
    text = (tmp_path / "main.tex").read_text(encoding="utf-8")
    assert touched == 1
    assert "real.png" in text
    assert "ghost" not in text
