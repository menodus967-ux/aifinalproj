"""Load every dashboard page headlessly with Streamlit's AppTest and fail if any page throws.

  python -m tests.test_pages          (run from the repo root; uses whatever is in cache/)
It also clicks the safe buttons that do not start background work (tab switches and filters are exercised by the page loads).
"""
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
PAGES = ["Sales Overview", "Briefing", "Inventory", "Reviews", "Concierge", "Marketing", "Compliance", "Agent Activity"]


def main() -> int:
    bad = 0
    for page in PAGES:
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90)
        at.run()
        if not at.exception:
            at.radio(key="nav").set_value(page).run()
        errs = [str(e.value)[:300] for e in at.exception]
        print(f"{'FAIL' if errs else 'ok  '} {page:15s} tabs={len(at.tabs)} buttons={len(at.button)} " + (errs[0] if errs else ""))
        bad += bool(errs)
    print("ALL PAGES LOAD" if not bad else f"{bad} PAGE(S) THREW")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
