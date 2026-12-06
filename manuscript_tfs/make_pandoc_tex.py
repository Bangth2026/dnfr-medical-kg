import re, sys
s = open(sys.argv[1]).read(); old = open(sys.argv[2]).read()
tb = old[old.index('\\begin{center}\\textbf{Should'):old.index('\\end{center}', old.index('Hai Bang Truong')) + len('\\end{center}')]
t = s.replace('\\maketitle', tb, 1)
t = t.replace('\\textstyle', '').replace('\\Big', '').replace('\\begin{split}', '\\begin{aligned}').replace('\\end{split}', '\\end{aligned}')
t = t.replace('\\big(', '(').replace('\\big)', ')').replace('\\mathbb{1}', '\\mathbf{1}')
t = re.sub(r'\\multicolumn\{(\d+)\}\{@\{\}l\}', r'\\multicolumn{\1}{l}', t).replace('\\dag', '\\textdagger{}')
# Procedure box -> plain paragraphs
a = t.index('\\fbox{\\begin{minipage}'); a0 = t.rindex('\\begin{table}[t]', 0, a); b = t.index('\\end{table}', a) + len('\\end{table}')
inner = t[a:b]; inner = inner[inner.index('\\textbf{Procedure 1.}'):inner.index('\\end{minipage}')]
inner = inner.replace('\\\\[2pt]', '\n\n')
t = t[:a0] + inner + t[b:]
open(sys.argv[3], 'w').write(t)
