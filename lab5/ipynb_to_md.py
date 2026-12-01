"""Prosty konwerter .ipynb -> .md (bez nbconvert).

Kod -> bloki ```python, wyniki tekstowe -> bloki kodu,
obrazy PNG -> pliki w katalogu <nazwa>_files/ + odwołania ![](path).
"""
import base64
import json
import os
import sys

src = sys.argv[1]
name = os.path.splitext(os.path.basename(src))[0]
out_dir = os.path.dirname(os.path.abspath(src))
img_dir = os.path.join(out_dir, f"{name}_files")
os.makedirs(img_dir, exist_ok=True)

with open(src, encoding="utf-8") as f:
    nb = json.load(f)

img_count = 0
md = [f"# {name}\n"]

for cell in nb["cells"]:
    src_lines = "".join(cell.get("source", []))
    if cell["cell_type"] == "markdown":
        md.append(src_lines + "\n")
        continue
    if cell["cell_type"] == "raw":
        md.append(src_lines + "\n")
        continue
    # komórka kodu
    md.append("```python")
    md.append(src_lines)
    md.append("```\n")
    for out in cell.get("outputs", []):
        otype = out.get("output_type")
        data = out.get("data", {})
        if otype == "stream":
            text = "".join(out.get("text", []))
            md.append("```\n" + text.rstrip("\n") + "\n```\n")
        elif otype in ("execute_result", "display_data"):
            if "image/png" in data:
                img_count += 1
                fname = f"{name}_{img_count}.png"
                rel = f"{name}_files/{fname}"
                with open(os.path.join(img_dir, fname), "wb") as im:
                    im.write(base64.b64decode(data["image/png"]))
                md.append(f"![{fname}]({rel})\n")
            elif "text/plain" in data and otype == "execute_result":
                text = "".join(data["text/plain"])
                md.append("```\n" + text.rstrip("\n") + "\n```\n")
            elif "text/html" in data and otype == "execute_result":
                text = "".join(data["text/html"])
                md.append("```html\n" + text.rstrip("\n") + "\n```\n")
        elif otype == "error":
            ename = out.get("ename", "Error")
            evalue = out.get("evalue", "")
            md.append(f"```\n{ename}: {evalue}\n```\n")

# ostrzeżenia ze stream(stderr) już obsłużone jako stream

out_path = os.path.join(out_dir, f"{name}.md")
with open(out_path, "w", encoding="utf-8") as f:
    f.write("\n".join(md))

print(f"OK: {out_path} (obrazów: {img_count})")
