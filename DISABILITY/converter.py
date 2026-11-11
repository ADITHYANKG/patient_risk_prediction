import json
from pathlib import Path

def notebook_to_python(notebook_path):
    """
    Converts a Jupyter Notebook (.ipynb) into a Python script (.py)
    - Code cells become regular Python code.
    - Markdown cells become triple-quoted docstrings.
    - Output file keeps the same name as the notebook.
    """
    notebook_path = Path(notebook_path)

    if not notebook_path.exists() or notebook_path.suffix != ".ipynb":
        raise ValueError("Please provide a valid .ipynb file path")

    output_path = notebook_path.with_suffix(".py")

    # Load the notebook JSON
    with open(notebook_path, "r", encoding="utf-8") as f:
        nb_data = json.load(f)

    lines = []

    for cell in nb_data.get("cells", []):
        cell_type = cell.get("cell_type")
        source = ''.join(cell.get("source", []))

        if not source.strip():
            continue  # skip empty cells

        if cell_type == "markdown":
            md_block = f'"""\n{source.strip()}\n"""\n\n'
            lines.append(md_block)
        elif cell_type == "code":
            code_block = f"{source.strip()}\n\n"
            lines.append(code_block)

    # Write everything to the .py file
    with open(output_path, "w", encoding="utf-8") as f:
        f.writelines(lines)

    print(f"✅ Converted: {notebook_path.name} → {output_path.name}")

# Example usage
if __name__ == "__main__":
    notebook_to_python("main_catboost_period_wise_disability.ipynb")
