"""Convert a percent-format script (# %% cells) into an .ipynb using only the stdlib."""
import json, re, sys
from pathlib import Path

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
cells, cur, kind = [], [], None
def flush():
    if kind is None: return
    lines = cur[:]
    while lines and not lines[-1].strip(): lines.pop()
    if kind == "markdown": lines = [re.sub(r"^# ?", "", l) for l in lines]
    text = "\n".join(lines)
    c = {"cell_type": kind, "metadata": {}, "source": text.splitlines(keepends=True)}
    if kind == "code": c.update(execution_count=None, outputs=[])
    cells.append(c)
for line in src.read_text().splitlines():
    if line.startswith("# %%"):
        flush(); cur = []; kind = "markdown" if "[markdown]" in line else "code"
    else:
        cur.append(line)
flush()
nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
dst.write_text(json.dumps(nb, indent=1) + "\n")
print(f"{dst}: {len(cells)} cells")
