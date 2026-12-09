"""Build site/index.html from template.html and modules.json."""
import json
from pathlib import Path

here = Path(__file__).parent
modules = json.loads((here / "modules.json").read_text())
payload = json.dumps(modules, ensure_ascii=False).replace("</", "<\\/")
(here / "index.html").write_text((here / "template.html").read_text().replace("__MODULES__", payload))
print(f"built index.html with {len(modules)} modules, {sum(len(m.get('quiz', [])) for m in modules)} quiz questions")
