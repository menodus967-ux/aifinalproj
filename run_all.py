"""Run every TideCrew agent in order and refresh the dashboard's cache.

  .venv/bin/python run_all.py                  everything (uses the local model when it is running)
  .venv/bin/python run_all.py --skip-llm       no model: template text only (fast, works anywhere)
  .venv/bin/python run_all.py --only marketing run just one agent (names below)
  .venv/bin/python run_all.py --reset-demo     clear the approvals before running (fresh demo)

Order: inventory, reviews (+ leakage check), issues (+ playbook), marketing (text for all 4 goals, no images),
ask (25-question test set), compliance, summary (morning summary for the Today tab).
  --posters                                    also make 2 sample posters (uses the image services; see README)
One agent failing never stops the others; the failure is shown in the printout, in the audit log and on the Activity page.
The dashboard always reads the cache, so this is the only thing that ever takes a while.
"""
import argparse
import os
import sys
import time
import traceback
from datetime import datetime

from agents import llm
from agents.common import log_action
from tidecrew import status

ORDER = ["inventory", "reviews", "issues", "marketing", "ask", "compliance", "summary"]
LABEL = {"inventory": "Inventory Agent", "reviews": "Review Agent + leakage check", "issues": "Issues Agent + playbook",
         "marketing": "Marketing Agent", "ask": "Ask Tidewater test set", "compliance": "Compliance Agent", "summary": "Morning summary",
         "posters": "Sample posters"}


def _call(name: str, sales):
    if name == "inventory":
        from agents import inventory; return inventory.run(sales)
    if name == "reviews":
        from agents import leakage, review
        out = review.run(sales)
        leakage.run()
        return out
    if name == "issues":
        from agents import issues; return issues.run(sales)
    if name == "marketing":
        from agents import marketing; return marketing.run("all", sales=sales)
    if name == "ask":
        from agents import ask; return ask.run()
    if name == "compliance":
        from agents import compliance; return compliance.run()
    if name == "summary":
        from agents import manager; return manager.run(sales)
    if name == "posters":
        from agents import posters
        from agents.common import load_cache
        goals = load_cache("marketing")["goals"]
        return [posters.create_poster(goals[g]["offers"][0], g) for g in ("surplus", "slow_days") if goals.get(g, {}).get("offers")]
    raise ValueError(name)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-llm", action="store_true", help="template text only, no local model")
    ap.add_argument("--only", choices=ORDER + ["posters"], help="run a single agent")
    ap.add_argument("--posters", action="store_true", help="also create 2 sample posters at the end")
    ap.add_argument("--reset-demo", action="store_true", help="clear owner approvals first")
    a = ap.parse_args(argv)
    if a.skip_llm:
        llm.set_disabled(True)
    llm.reset() if not a.skip_llm else llm.STATS.clear()
    if a.reset_demo:
        from agents.common import CACHE_DIR
        (CACHE_DIR / "approvals.json").unlink(missing_ok=True)
    from tidecrew.data import load_sales
    sales = load_sales()
    names = [a.only] if a.only else ORDER + (["posters"] if a.posters else [])
    st = {"state": "running", "pid": os.getpid(), "started_at": datetime.now().isoformat(timespec="seconds"), "finished_at": None,
          "mode": "template only (--skip-llm)" if a.skip_llm else "local model when available", "current": None,
          "steps": [{"name": n, "label": LABEL[n], "status": "waiting", "seconds": None, "error": ""} for n in names]}
    status.write(st)
    t_all = time.time()
    for i, n in enumerate(names):
        step = st["steps"][i]
        step["status"], st["current"] = "running", LABEL[n]
        status.write(st)
        print(f"[{i + 1}/{len(names)}] {LABEL[n]} ...", flush=True)
        t0 = time.time()
        try:
            _call(n, sales)
            step["status"] = "done"
        except Exception as e:                                           # noqa: BLE001  (isolate failures)
            step["status"], step["error"] = "failed", f"{type(e).__name__}: {e}"
            log_action(LABEL[n], "run_all", "failed", "AGENT_FAILED", step["error"][:200], time.time() - t0)
            traceback.print_exc()
        step["seconds"] = round(time.time() - t0, 1)
        print(f"      {step['status']} in {step['seconds']}s", flush=True)
        status.write(st)
    st.update(state="done", current=None, finished_at=datetime.now().isoformat(timespec="seconds"),
              total_seconds=round(time.time() - t_all, 1),
              llm_calls=sum(s["source"] == "llm" for s in llm.STATS), template_calls=sum(s["source"] == "template" for s in llm.STATS))
    status.write(st)
    if not a.only:
        from agents.common import save_cache
        save_cache("last_full_run", st)                                  # eval.py reads the per-agent times of the last FULL run
    failed = [s["label"] for s in st["steps"] if s["status"] == "failed"]
    print(f"Done in {st['total_seconds']}s. LLM calls: {st['llm_calls']}, template fallbacks: {st['template_calls']}."
          + (f" FAILED: {', '.join(failed)}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
