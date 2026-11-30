# Stage 2 quick reference
Run the agent (about 1 minute on the Pi):   .venv/bin/python -m agents.inventory
Start the dashboard:                         .venv/bin/streamlit run app.py   -> open the Inventory tab
New files: agents/common.py, agents/inventory.py, views/inventory.py, cache/inventory.json, cache/audit_log.jsonl
Changed: app.py, tidecrew/branding.py, tidecrew/pipeline.py, views/sales.py (your redesign, unchanged by me)
