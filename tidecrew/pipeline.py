"""Which agents are built yet? Derived from the files in views/, so nothing to update by hand."""
from pathlib import Path

VIEWS = Path(__file__).resolve().parent.parent / "views"

# (label shown in the path bar, view file that marks it as built)
PIPELINE = [("Data", "sales"), ("Review", "reviews"), ("Inventory", "inventory"),
            ("Marketing", "marketing"), ("Compliance", "compliance"), ("Concierge", "concierge"), ("Manager", "briefing")]


def pipeline_steps() -> list[tuple[str, str]]:
    """[(label, 'done' | 'current' | 'todo')]: built steps are done, the first unbuilt one is current."""
    steps, current_set = [], False
    for label, slug in PIPELINE:
        if (VIEWS / f"{slug}.py").exists():
            steps.append((label, "done"))
        elif not current_set:
            steps.append((label, "current")); current_set = True
        else:
            steps.append((label, "todo"))
    return steps
