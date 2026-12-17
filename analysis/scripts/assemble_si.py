#!/usr/bin/env python3
"""Assemble a citation-ordered Supplementary Information LaTeX document from main.tex.

Scans one or more LaTeX manuscript files (following \\input / \\include recursively,
ignoring %-commented lines), records the exact order of first appearance of every
referenced SI figure (``fig:si_*``) and SI table (``tab:*``), and builds a clean
ordered ``si_ordered.tex`` (plus optional 2-pass ``pdflatex`` compilation yielding
``si_ordered.pdf`` and ``si_ordered.aux`` for ``xr-hyper``).

Also prints a complete audit report of:
  - Cited SI figures in order of first appearance (with new sequential numbers)
  - Cited SI tables in order of first appearance (with new sequential numbers)
  - Any referenced ``fig:si_*`` / ``tab:si_*`` labels not found in the SI pool
  - Uncited candidate figures & tables remaining in the SI pool

Usage:
    python analysis/scripts/assemble_si.py path/to/main.tex [methods.tex ...] --compile
    python analysis/scripts/assemble_si.py main.tex --plain-numbering --no-draft-labels --compile
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SUPP_DIR = ROOT / 'analysis' / 'results' / '00_supplementary_figs'
SI_DRAFT_DIR = SUPP_DIR / 'si_draft'
FIGS_DIR = SI_DRAFT_DIR / 'figures'
TABLES_DIR = SUPP_DIR / 'tables'


def _strip_latex_comments(text: str) -> str:
    """Remove unescaped % comments line-by-line."""
    out_lines: list[str] = []
    for line in text.splitlines():
        # Match unescaped %
        m = re.search(r'(?<!\\)(?:\\\\)*%', line)
        out_lines.append(line[:m.start()] if m else line)
    return '\n'.join(out_lines)


def _read_tex_recursive(tex_path: Path, seen: set[Path] | None = None) -> str:
    """Read a LaTeX file and recursively inline \\input{...} and \\include{...}."""
    if seen is None:
        seen = set()
    p = tex_path.resolve()
    if p in seen or not p.exists():
        return ''
    seen.add(p)
    raw = _strip_latex_comments(p.read_text(encoding='utf-8'))

    def _repl(m: re.Match[str]) -> str:
        target = m.group(1).strip()
        cand = p.parent / target
        if not cand.exists() and cand.suffix == '':
            cand = cand.with_suffix('.tex')
        if cand.exists():
            return '\n' + _read_tex_recursive(cand, seen) + '\n'
        return m.group(0)

    return re.sub(r'\\(?:input|include)\{([^}]+)\}', _repl, raw)


def _extract_ordered_refs(tex_blob: str) -> list[str]:
    """Return unique referenced labels in exact order of first appearance."""
    pat = re.compile(
        r'\\(?:ref|cref|Cref|autoref|pageref|nameref|hyperref)\s*(?:\[([^\]]+)\]|{([^}]+)})'
    )
    ordered: list[str] = []
    seen: set[str] = set()
    for m in pat.finditer(tex_blob):
        raw_arg = m.group(1) or m.group(2) or ''
        for tok in raw_arg.split(','):
            lbl = tok.strip()
            if lbl and lbl not in seen:
                seen.add(lbl)
                ordered.append(lbl)
    return ordered


def _index_si_figures() -> dict[str, Path]:
    """Map every \\label{fig:si_...} in si_draft/figures/*.tex to its fragment Path."""
    mapping: dict[str, Path] = {}
    if not FIGS_DIR.is_dir():
        return mapping
    for fp in sorted(FIGS_DIR.glob('*.tex')):
        txt = fp.read_text(encoding='utf-8')
        for m in re.finditer(r'\\label\{([^}]+)\}', txt):
            mapping[m.group(1).strip()] = fp
    return mapping


def _inject_short_captions(txt: str) -> str:
    """Safely add [Short Title] to \\caption{\\textbf{...}} using balanced brace parsing."""
    out: list[str] = []
    i = 0
    needle = r'\caption{\textbf{'
    while True:
        idx = txt.find(needle, i)
        if idx == -1:
            out.append(txt[i:])
            break
        out.append(txt[i:idx])
        j = idx + len(needle)
        depth = 1
        while j < len(txt) and depth > 0:
            if txt[j] == '{' and txt[j - 1] != '\\':
                depth += 1
            elif txt[j] == '}' and txt[j - 1] != '\\':
                depth -= 1
            j += 1
        if depth == 0:
            title_inner = txt[idx + len(needle):j - 1].strip()
            safe_short = '{' + title_inner + '}' if ']' in title_inner else title_inner
            out.append(f'\\caption[{safe_short}]{{\\textbf{{{title_inner}}}')
            i = j
        else:
            out.append(needle)
            i = idx + len(needle)
    return ''.join(out)


def _split_table_blocks(tex_path: Path) -> list[tuple[str, str, Path]]:
    """Split a table_S*.tex file into individual (label, block_tex, source_path) items."""
    txt = tex_path.read_text(encoding='utf-8')
    # Handle both \begin{table}...\end{table} and {\scriptsize...\begin{longtable}...\end{longtable}}
    pat = re.compile(
        r'(?:\{\s*\\(?:scriptsize|footnotesize|tiny|small)\b.*?\\end\{longtable\}\s*\})'
        r'|(?:\\begin\{table\}.*?\\end\{table\})'
        r'|(?:\\begin\{longtable\}.*?\\end\{longtable\})',
        flags=re.DOTALL,
    )
    items: list[tuple[str, str, Path]] = []
    for m in pat.finditer(txt):
        blk = m.group(0).strip()
        m_lbl = re.search(r'\\label\{([^}]+)\}', blk)
        if m_lbl:
            lbl = m_lbl.group(1).strip()
            blk_fmt = _inject_short_captions(blk)
            max_h = r'0.50\textheight' if len(blk_fmt) > 4500 else (r'0.56\textheight' if blk_fmt.count(r'\\') >= 30 else r'0.68\textheight')
            blk_fmt = blk_fmt.replace(
                r'\resizebox{\textwidth}{!}{%',
                f'\\adjustbox{{max width=\\textwidth,max totalheight={max_h}}}{{%',
            ).replace(
                r'\resizebox{\textwidth}{!}{',
                f'\\adjustbox{{max width=\\textwidth,max totalheight={max_h}}}{{',
            )
            blk_fmt = re.sub(r'\s*\\par\\bigskip\s*(?=\\end\{table\})', '\n', blk_fmt)
            lbl_disp = lbl.replace('_', r'\_')
            if blk_fmt.endswith(r'\end{table}'):
                blk_fmt = blk_fmt[:-len(r'\end{table}')] + f'\\draftlabeltag{{{lbl_disp}}}\n\\end{{table}}'
            else:
                blk_fmt = blk_fmt + f'\n\\begin{{center}}\\draftlabeltag{{{lbl_disp}}}\\end{{center}}'
            items.append((lbl, blk_fmt, tex_path))
    return items


def _index_si_tables() -> dict[str, tuple[str, Path]]:
    """Map every \\label{tab:...} in tables/table_S*.tex to (block_tex, source_path)."""
    mapping: dict[str, tuple[str, Path]] = {}
    if not TABLES_DIR.is_dir():
        return mapping
    for tp in sorted(TABLES_DIR.glob('table_S*.tex')):
        for lbl, blk, src in _split_table_blocks(tp):
            mapping[lbl] = (blk, src)
    return mapping


def _build_ordered_tex(
    out_tex: Path,
    cited_figs: list[tuple[str, Path]],
    cited_tables: list[tuple[str, str, Path]],
    uncited_figs: list[tuple[str, Path]],
    uncited_tables: list[tuple[str, str, Path]],
    *,
    plain_numbering: bool,
    show_draft_labels: bool,
    append_uncited: bool,
) -> None:
    # Compute relative graphicspath from out_tex.parent to SUPP_DIR
    rel_supp = Path(SUPP_DIR).resolve()
    try:
        rel_graphics = rel_supp.relative_to(out_tex.parent.resolve()).as_posix() + '/'
    except ValueError:
        import os
        rel_graphics = os.path.relpath(rel_supp, out_tex.parent.resolve()).replace('\\', '/') + '/'

    lines: list[str] = [
        r'\documentclass[10pt]{article}',
        r'\usepackage[landscape,letterpaper,margin=0.45in]{geometry}',
        r'\usepackage{booktabs,longtable,float,graphicx,adjustbox,array,amsmath,amssymb,xcolor,caption,tocloft}',
        r'\usepackage[colorlinks=true,linkcolor=blue!55!black,urlcolor=blue!55!black]{hyperref}',
        f'\\graphicspath{{{{{rel_graphics}}}}}',
        r'\captionsetup{font=small,labelfont=bf,skip=5pt}',
        r'\setlength{\parindent}{0pt}',
        r'\setlength{\parskip}{3pt}',
        r'\renewcommand{\arraystretch}{1.04}',
        '',
    ]
    if not plain_numbering:
        lines.extend([
            r'\renewcommand{\thefigure}{S\arabic{figure}}',
            r'\renewcommand{\thetable}{S\arabic{table}}',
        ])
    lines.extend([
        r'\setlength{\cftfignumwidth}{3.2em}',
        r'\setlength{\cfttabnumwidth}{3.2em}',
        r'\newif\ifshowdraftlabels',
        r'\showdraftlabelstrue' if show_draft_labels else r'\showdraftlabelsfalse',
        r'\newcommand{\draftlabeltag}[1]{%',
        r'  \ifshowdraftlabels',
        r'    \par\vspace{2pt}{\footnotesize\color{gray!75!black}\texttt{\textbackslash ref\{#1\}}}%',
        r'  \fi',
        r'}',
        '',
        r'\begin{document}',
        r'\begin{center}',
        r'{\LARGE\bfseries Supplementary Information}\\[4pt]',
        r'{\small Ordered by first citation in the manuscript.}',
        r'\end{center}',
        r'\tableofcontents',
        r'\clearpage',
        r'\listoffigures',
        r'\clearpage',
        r'\listoftables',
        r'\clearpage',
    ])

    if cited_figs:
        lines.extend([
            '',
            r'\section*{Supplementary Figures}',
            r'\addcontentsline{toc}{section}{Supplementary Figures}',
        ])
        for lbl, fp in cited_figs:
            lines.append(f'% {lbl} ({fp.name})')
            lines.append(fp.read_text(encoding='utf-8').strip())
            lines.append('')

    if cited_tables:
        lines.extend([
            '',
            r'\clearpage',
            r'\section*{Supplementary Tables}',
            r'\addcontentsline{toc}{section}{Supplementary Tables}',
        ])
        for lbl, blk, src in cited_tables:
            lines.append(f'% {lbl} ({src.name})')
            lines.append(blk)
            lines.append(r'\clearpage')
            lines.append('')

    if append_uncited and (uncited_figs or uncited_tables):
        lines.extend([
            '',
            r'\clearpage',
            r'\section*{Uncited Candidate SI Items (Draft Appendix)}',
            r'\addcontentsline{toc}{section}{Uncited Candidate SI Items (Draft Appendix)}',
        ])
        for lbl, fp in uncited_figs:
            lines.append(f'% [UNCITED] {lbl}')
            lines.append(fp.read_text(encoding='utf-8').strip())
            lines.append('')
        for lbl, blk, src in uncited_tables:
            lines.append(f'% [UNCITED] {lbl} ({src.name})')
            lines.append(blk)
            lines.append(r'\clearpage')
            lines.append('')

    lines.append(r'\end{document}')
    out_tex.parent.mkdir(parents=True, exist_ok=True)
    out_tex.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def _compile_pdf(tex_path: Path) -> Path:
    tectonic = shutil.which('tectonic') or (
        '/home/sareeves/.local/bin/tectonic'
        if Path('/home/sareeves/.local/bin/tectonic').exists() else None
    )
    if tectonic is not None:
        cmd = [tectonic, '--keep-intermediates', '-o', str(tex_path.parent), str(tex_path)]
        res = subprocess.run(cmd, cwd=tex_path.parent, capture_output=True, text=True)
        if res.returncode != 0:
            tail = '\n'.join((res.stdout + '\n' + res.stderr).splitlines()[-45:])
            raise RuntimeError(f'tectonic failed on {tex_path.name}:\n{tail}')
    elif shutil.which('pdflatex') is not None:
        cmd = ['pdflatex', '-interaction=nonstopmode', '-halt-on-error', tex_path.name]
        for run_i in (1, 2):
            res = subprocess.run(cmd, cwd=tex_path.parent, capture_output=True, text=True)
            if res.returncode != 0:
                tail = '\n'.join(res.stdout.splitlines()[-40:])
                raise RuntimeError(f'pdflatex pass {run_i} failed on {tex_path.name}:\n{tail}')
    else:
        raise RuntimeError('Neither tectonic nor pdflatex found in PATH')
    for ext in ('.log', '.out', '.toc', '.lof', '.lot', '.xdv'):
        p = tex_path.with_suffix(ext)
        if p.exists():
            p.unlink()
    return tex_path.with_suffix('.pdf')


def main() -> None:
    ap = argparse.ArgumentParser(description='Assemble citation-ordered SI LaTeX from main.tex.')
    ap.add_argument('manuscript_files', nargs='+', type=Path, help='One or more .tex files (e.g. main.tex methods.tex) in reading order.')
    ap.add_argument('--out', type=Path, default=SI_DRAFT_DIR / 'si_ordered.tex', help='Output ordered .tex path.')
    ap.add_argument('--compile', action='store_true', help='Compile output .tex to PDF + .aux with 2-pass pdflatex.')
    ap.add_argument('--append-uncited', action='store_true', help='Append uncited SI candidates at the end as a draft appendix.')
    ap.add_argument('--plain-numbering', action='store_true', help='Use 1, 2, 3 instead of S1, S2, S3.')
    ap.add_argument('--no-draft-labels', action='store_true', help='Hide muted \\ref{...} draft tags under figures.')
    args = ap.parse_args()

    fig_idx = _index_si_figures()
    tab_idx = _index_si_tables()

    blobs = [_read_tex_recursive(p) for p in args.manuscript_files]
    refs = _extract_ordered_refs('\n'.join(blobs))

    cited_figs: list[tuple[str, Path]] = []
    cited_tables: list[tuple[str, str, Path]] = []
    unknown_si_refs: list[str] = []

    for r in refs:
        if r in fig_idx:
            cited_figs.append((r, fig_idx[r]))
        elif r in tab_idx:
            blk, src = tab_idx[r]
            cited_tables.append((r, blk, src))
        elif r.startswith(('fig:si_', 'tab:si_')):
            unknown_si_refs.append(r)

    cited_fig_set = {lbl for lbl, _ in cited_figs}
    cited_tab_set = {lbl for lbl, _, _ in cited_tables}
    uncited_figs = [(lbl, fp) for lbl, fp in fig_idx.items() if lbl not in cited_fig_set]
    uncited_tables = [(lbl, blk, src) for lbl, (blk, src) in tab_idx.items() if lbl not in cited_tab_set]

    _build_ordered_tex(
        args.out,
        cited_figs,
        cited_tables,
        uncited_figs,
        uncited_tables,
        plain_numbering=args.plain_numbering,
        show_draft_labels=not args.no_draft_labels,
        append_uncited=args.append_uncited,
    )

    pfx = '' if args.plain_numbering else 'S'
    print(f'=== SI Citation-Order Assembly Report ===')
    print(f'Output LaTeX : {args.out}')
    print(f'Cited Figures: {len(cited_figs)} / {len(fig_idx)}')
    for i, (lbl, fp) in enumerate(cited_figs, 1):
        print(f'  Fig {pfx}{i:2d}: {lbl}  ({fp.name})')
    print(f'Cited Tables : {len(cited_tables)} / {len(tab_idx)}')
    for i, (lbl, _, src) in enumerate(cited_tables, 1):
        print(f'  Tab {pfx}{i:2d}: {lbl}  ({src.name})')
    if unknown_si_refs:
        print(f'\nWARNING — Unresolved SI refs ({len(unknown_si_refs)}):')
        for u in unknown_si_refs:
            print(f'  ! {u}')
    print(f'\nUncited Figures ({len(uncited_figs)}): ' + ', '.join(lbl for lbl, _ in uncited_figs))
    print(f'Uncited Tables  ({len(uncited_tables)}): ' + ', '.join(lbl for lbl, _, _ in uncited_tables))

    if args.compile:
        print('\nCompiling ordered SI PDF (2-pass pdflatex)...')
        pdf_p = _compile_pdf(args.out)
        print(f'Compiled: {pdf_p} (and {args.out.with_suffix(".aux")} for xr-hyper)')


if __name__ == '__main__':
    main()
