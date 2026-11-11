"""Git clean filter: strip outputs and execution counts from Jupyter notebooks.

Reads a notebook on stdin and writes the cleaned notebook to stdout, so the
working copy keeps its outputs while the committed version has none.
Notebook outputs in this project contain patient identifiers (PHI).

Setup (once per clone, from the repo root):
    git config filter.nbstrip.clean "python tools/strip_notebook_outputs.py"
    git config filter.nbstrip.smudge cat
    git config filter.nbstrip.required true
.gitattributes already maps *.ipynb to this filter.
"""
import json
import sys


def main() -> None:
    raw = sys.stdin.buffer.read().decode("utf-8")
    try:
        nb = json.loads(raw)
    except json.JSONDecodeError:
        sys.stdout.buffer.write(raw.encode("utf-8"))  # not valid JSON: pass through
        return

    for cell in nb.get("cells", []):
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
        meta = cell.get("metadata", {})
        for key in ("execution", "collapsed", "scrolled", "ExecuteTime"):
            meta.pop(key, None)

    nb_meta = nb.get("metadata", {})
    nb_meta.pop("widgets", None)

    out = json.dumps(nb, indent=1, ensure_ascii=False) + "\n"
    sys.stdout.buffer.write(out.encode("utf-8"))


if __name__ == "__main__":
    main()
