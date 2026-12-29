import re
from pathlib import Path

p = Path("project.py")
text = p.read_text(encoding="utf-8")
pattern = r'rows\.append\(\s*\{[^}]*product_id[^}]*\}\s*\)'
replacement = 'rows.append(dict(product_id=f"P{pid}", product_name=f"{cat} {name}", category=cat, price=price))'
new_text, count = re.subn(pattern, replacement, text, count=1)
p.write_text(new_text, encoding="utf-8")
print("REPLACED:", count)
