"""Re-check the licence of every model the app uses against its live Hugging Face page, and write LICENSES.md.
Run before each release:  python tools/check_licenses.py   (needs internet; exit code 1 if anything differs)."""
import json, sys, urllib.request
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import licenses

TAGS = {"CreativeML OpenRAIL-M": "creativeml-openrail-m", "CreativeML OpenRAIL++-M": "openrail++", "OpenRAIL": "openrail",
        "MIT": "mit", "Apache-2.0": "apache-2.0"}
bad = 0
rep = licenses.report()
for r in rep["models"]:
    want = TAGS.get(r["licence"])
    try:
        d = json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{r['id']}", timeout=20))
        got = (d.get("cardData") or {}).get("license")
    except Exception as e:
        got = f"ERROR {e}"
    ok = got == want
    bad += not ok
    print(("OK   " if ok else "DIFF ") + f"{r['id']}: app says {want}, Hugging Face says {got}")

lines = ["# Licences of the models and code this app uses", "", f"_{rep['disclaimer']}_", "", f"**{rep['summary']}**", "",
         "## Models (downloaded on first use)", "", "| Model | Used for | Licence | Commercial use | Conditions |", "|---|---|---|---|---|"]
for r in rep["models"]:
    lines.append(f"| `{r['id']}` | {r['role']} | {r['licence']} | {'yes' if r['commercial'] else 'CHECK'} | {r['terms']} {r['note']} |")
lines += ["", "## Your responsibilities", ""] + [f"- {x}" for x in rep["responsibilities"]]
lines += ["", "## Code libraries", ""] + [f"- {c['name']}: {c['licence']}" for c in rep["code"]]
lines += ["", "Re-verify with `python tools/check_licenses.py` before each release."]
(Path(__file__).resolve().parent.parent / "LICENSES.md").write_text("\n".join(lines) + "\n")
print("wrote LICENSES.md"); sys.exit(1 if bad else 0)
