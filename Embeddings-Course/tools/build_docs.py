"""Keep the code shown in the chapters identical to the runnable scripts.

In a chapter, write:

    <!-- include: ch05_semantic_search.py -->
    <!-- /include -->

and run `python tools/build_docs.py` from the Embeddings-Course folder.
Everything between the two markers is replaced by the current contents of
code/<file> in a ```python block. Safe to run repeatedly.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PATTERN = re.compile(r"(<!-- include: (?P<file>[\w./-]+) -->\n).*?(<!-- /include -->)", re.S)

def render(match):
    code = (ROOT / "code" / match["file"]).read_text().rstrip()
    return f"{match.group(1)}```python\n# code/{match['file']}\n{code}\n```\n{match.group(3)}"

changed = 0
for md in sorted(ROOT.glob("0*/*.md")):
    text = md.read_text()
    new = PATTERN.sub(render, text)
    if new != text:
        md.write_text(new)
        changed += 1
print(f"Updated {changed} chapter file(s).")
