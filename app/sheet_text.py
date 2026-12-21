"""Plain-language wording for scores, used on the result sheet and in the review page."""
import re


def _band(v, good, ok):
    return "excellent" if v >= good + 20 else "good" if v >= good else "fair" if v >= ok else "weak"


def plain_scores(o):
    """[(title, sentence)] explaining each score a result has, in words a client understands."""
    out = []
    lay, st, co = o.get("layout"), o.get("structure"), o.get("color")
    m = re.search(r"([\d.]+)% unchanged", o.get("label", ""))
    sk = re.search(r"shape kept ([\d.]+)%", o.get("label", ""))
    if m:
        out.append(("Faithfulness", f"{m.group(1)}% of your model's pixels are untouched: this image is your model with new sky, light and shadow, not a re-drawing."
                    + (" Evening and night looks change colours on purpose, so this number is lower there." if float(m.group(1)) < 60 else "")))
    if sk and lay is None:
        out.append(("Shape kept " + sk.group(1) + "%", "Walls, openings and roofline sit where your model has them."))
    if lay is not None:
        out.append(("Layout " + str(round(lay)) + "%", {"excellent": "Walls, openings and roofline sit exactly where your model has them.",
                    "good": "The overall shape matches your model; small shifts only.", "fair": "The shape is recognisable but some parts moved.",
                    "weak": "The building's shape has drifted from your model: treat as inspiration only."}[_band(lay, 75, 55)]))
    if st is not None:
        out.append(("Detail " + str(round(st)) + "%", {"excellent": "Fine lines and edges follow your model closely.",
                    "good": "Most fine lines follow your model; new materials add some extra edges.",
                    "fair": "New materials and trim changed many fine lines (normal when the style differs a lot).",
                    "weak": "Fine detail differs a lot from your model."}[_band(st, 55, 35)]))
    if co is not None:
        out.append(("Colour " + str(round(co)) + "%", {"excellent": "Colours are very close to the reference you gave.",
                    "good": "Colours are close to the reference.", "fair": "Colours are partly like the reference.",
                    "weak": "Colours differ from the reference."}[_band(co, 60, 40)]))
    return out


def what_changed(o):
    """Short list of what the tool did to this image, from its stored settings."""
    items = []
    lab = o.get("label", "")
    if "Preserved" in lab:
        items.append("No AI repaint: sky, light, shadow and glass reflections only.")
    elif o.get("kind") == "inpaint":
        items.append("Edited from an earlier result: " + (lab.split("·")[0].strip() or "edit") + ".")
    else:
        items.append("AI render guided by your model's outlines" + (" and a reference photo." if o.get("color") is not None else "."))
    for n in (o.get("notes") or [])[:5]:
        items.append(str(n))
    mats = o.get("materials") or {}
    if mats:
        items.append("Materials requested: " + ", ".join(k for k in mats) + ".")
    if o.get("prompt_dropped"):
        items.append("Some prompt words did not fit the model's limit and were left out.")
    return items
