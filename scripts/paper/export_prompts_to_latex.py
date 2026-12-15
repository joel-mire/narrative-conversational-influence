#!/usr/bin/env python3
"""Convert a prompt_templates subdirectory to LaTeX tcolorbox blocks.

Usage:
    python scripts/paper/export_prompts_to_latex.py <subdirectory>

Example:
    python scripts/paper/export_prompts_to_latex.py stance
    python scripts/paper/export_prompts_to_latex.py empathy
"""

import re
import sys
import os
import argparse


# ---------------------------------------------------------------------------
# Inline conversion
# ---------------------------------------------------------------------------

def process_text_segment(text: str) -> str:
    """Escape LaTeX specials and handle template vars in a plain text segment."""
    # Handle double braces (Python format-string literals for literal { })
    text = text.replace('{{', '\x00LB\x00')
    text = text.replace('}}', '\x00RB\x00')

    # Escape LaTeX special characters
    text = text.replace('&', r'\&')
    text = text.replace('%', r'\%')
    text = text.replace('$', r'\$')
    text = text.replace('#', r'\#')
    text = text.replace('^', r'\^{}')
    text = text.replace('~', r'\~{}')
    text = text.replace('<', r'\textless{}')
    text = text.replace('>', r'\textgreater{}')

    # Handle template variables like {var_name}
    def replace_var(m):
        inner = m.group(1).replace('_', r'\_')
        return r'\{' + inner + r'\}'
    text = re.sub(r'\{([^{}]+)\}', replace_var, text)

    # Escape underscores not already preceded by backslash
    text = re.sub(r'(?<!\\)_', r'\\_', text)

    # Restore double braces
    text = text.replace('\x00LB\x00', r'\{')
    text = text.replace('\x00RB\x00', r'\}')

    return text


def convert_inline(text: str) -> str:
    """Convert inline markdown (bold, italic) to LaTeX; escape specials."""
    parts = []
    last = 0
    # Match **bold** before *italic* (alternation tries left-to-right at each pos)
    for m in re.finditer(r'\*\*(.+?)\*\*|\*(.+?)\*', text):
        if m.start() > last:
            parts.append(process_text_segment(text[last:m.start()]))
        if m.group(1) is not None:
            parts.append(r'\textbf{' + process_text_segment(m.group(1)) + r'}')
        else:
            parts.append(r'\textit{' + process_text_segment(m.group(2)) + r'}')
        last = m.end()
    if last < len(text):
        parts.append(process_text_segment(text[last:]))
    return ''.join(parts)


# ---------------------------------------------------------------------------
# List conversion
# ---------------------------------------------------------------------------

def get_indent(line: str) -> int:
    return len(line) - len(line.lstrip(' '))


def convert_itemize(lines: list, start: int, base_indent: int):
    """Convert a bullet list to LaTeX, returning (new_index, latex_string)."""
    n = len(lines)
    items = []  # list of (item_text, nested_lines)
    i = start

    while i < n:
        line = lines[i]
        if not line.strip():
            i += 1
            # Look ahead: if next non-blank is another list item at same level, continue
            j = i
            while j < n and not lines[j].strip():
                j += 1
            if j >= n or get_indent(lines[j]) < base_indent or not lines[j].lstrip().startswith('- '):
                break
            i = j
            continue

        indent = get_indent(line)
        stripped = line.lstrip()

        if indent < base_indent:
            break

        if indent == base_indent and stripped.startswith('- '):
            item_text = stripped[2:]
            i += 1
            nested = []
            while i < n:
                nl = lines[i]
                if not nl.strip():
                    # If next non-blank is still nested, include blank and continue
                    j = i + 1
                    while j < n and not lines[j].strip():
                        j += 1
                    if j < n and get_indent(lines[j]) > base_indent:
                        nested.append(nl)
                        i = j
                        continue
                    else:
                        break
                ni = get_indent(nl)
                if ni > base_indent:
                    nested.append(nl)
                    i += 1
                else:
                    break
            items.append((item_text, nested))
        else:
            break

    latex_lines = [r'\begin{itemize}[label={-}, leftmargin=*, nosep]']
    for item_text, nested in items:
        item_latex = convert_inline(item_text)
        if nested:
            first = next((l for l in nested if l.strip()), None)
            if first:
                fs = first.lstrip()
                fi = get_indent(first)
                if fs.startswith('- '):
                    latex_lines.append(f'  \\item {item_latex}')
                    _, sub = convert_itemize(nested, 0, fi)
                    for sl in sub.split('\n'):
                        latex_lines.append('    ' + sl)
                elif re.match(r'^\([a-z]\)\s', fs):
                    latex_lines.append(f'  \\item {item_latex}')
                    _, sub = convert_enumerate(nested, 0, fi, 'alpha')
                    for sl in sub.split('\n'):
                        latex_lines.append('    ' + sl)
                else:
                    # Continuation prose — join and append to item
                    cont = ' '.join(l.strip() for l in nested if l.strip())
                    latex_lines.append(f'  \\item {item_latex} {convert_inline(cont)}')
        else:
            latex_lines.append(f'  \\item {item_latex}')

    latex_lines.append(r'\end{itemize}')
    return i, '\n'.join(latex_lines)


def convert_enumerate(lines: list, start: int, base_indent: int, enum_type: str):
    """Convert a numbered/alpha list to LaTeX, returning (new_index, latex_string)."""
    if enum_type == 'alpha':
        begin = r'\begin{enumerate}[label={(\alph*)}, nosep]'
        item_re = re.compile(r'^\([a-z]\)\s+(.*)')
    else:
        begin = r'\begin{enumerate}[nosep]'
        item_re = re.compile(r'^\d+\.\s+(.*)')

    n = len(lines)
    items = []
    i = start

    while i < n:
        line = lines[i]
        if not line.strip():
            i += 1
            j = i
            while j < n and not lines[j].strip():
                j += 1
            if j >= n or get_indent(lines[j]) < base_indent or not item_re.match(lines[j].lstrip()):
                break
            i = j
            continue

        indent = get_indent(line)
        stripped = line.lstrip()

        if indent < base_indent:
            break

        if indent == base_indent:
            m = item_re.match(stripped)
            if not m:
                break
            item_text = m.group(1)
            i += 1
            # Collect indented continuation lines
            while i < n and lines[i].strip() and get_indent(lines[i]) > base_indent:
                item_text += ' ' + lines[i].strip()
                i += 1
            items.append(item_text)
        else:
            break

    latex_lines = [begin]
    for item_text in items:
        latex_lines.append(f'  \\item {convert_inline(item_text)}')
    latex_lines.append(r'\end{enumerate}')

    return i, '\n'.join(latex_lines)


# ---------------------------------------------------------------------------
# Block / paragraph conversion
# ---------------------------------------------------------------------------

def next_non_blank(lines: list, start: int):
    for i in range(start, len(lines)):
        if lines[i].strip():
            return lines[i]
    return None


def is_structural_start(line: str) -> bool:
    s = line.lstrip()
    return (
        s.startswith('- ')
        or bool(re.match(r'^\([a-z]\)\s', s))
        or bool(re.match(r'^#{1,6}\s', s))
    )


def convert_content(content: str) -> str:
    """Convert full markdown content to LaTeX body (no tcolorbox wrapper)."""
    lines = [l.rstrip() for l in content.split('\n')]
    output = []
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            output.append('')
            i += 1
            continue

        # Heading
        hm = re.match(r'^(#{1,6})\s+(.*)', line)
        if hm:
            text = convert_inline(hm.group(2))
            output.append(r'\noindent\textbf{' + text + r'} \\')
            i += 1
            continue

        # Top-level bullet list
        if stripped.startswith('- '):
            base = get_indent(line)
            i, latex = convert_itemize(lines, i, base)
            output.append(latex)
            continue

        # Top-level alpha list
        if re.match(r'^\([a-z]\)\s', stripped):
            base = get_indent(line)
            i, latex = convert_enumerate(lines, i, base, 'alpha')
            output.append(latex)
            continue

        # Regular text line
        text = convert_inline(stripped)
        nxt = next_non_blank(lines, i + 1)
        if nxt is None or not is_structural_start(nxt):
            text += r' \\'
        output.append(text)
        i += 1

    return '\n'.join(output)


# ---------------------------------------------------------------------------
# tcolorbox wrapper
# ---------------------------------------------------------------------------

def make_tcolorbox(body: str, title: str) -> str:
    return (
        '\\begin{tcolorbox}[\n'
        '  colback=gray!5!white,\n'
        '  colframe=gray!75!black,\n'
        f'  title={title},\n'
        '  breakable\n'
        ']\n'
        '\\small\n'
        + body + '\n'
        '\\normalsize\n'
        '\\end{tcolorbox}'
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Convert a prompt_templates subdirectory to LaTeX tcolorbox blocks.'
    )
    parser.add_argument(
        'directory',
        help='Subdirectory name within prompt_templates (e.g. "stance")'
    )
    parser.add_argument(
        '--templates-dir',
        default=None,
        help='Path to the prompt_templates directory (default: prompt_templates/ at the repo root)'
    )
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    templates_dir = args.templates_dir or os.path.join(script_dir, '..', '..', 'prompt_templates')
    target_dir = os.path.join(templates_dir, args.directory)

    if not os.path.isdir(target_dir):
        print(f'Error: directory not found: {target_dir}', file=sys.stderr)
        sys.exit(1)

    boxes = []
    for fname, title in [('system.txt', 'System'), ('prompt.txt', 'User')]:
        fpath = os.path.join(target_dir, fname)
        if os.path.exists(fpath):
            with open(fpath) as f:
                content = f.read()
            body = convert_content(content)
            boxes.append(make_tcolorbox(body, title))

    print('\n\n'.join(boxes))


if __name__ == '__main__':
    main()
