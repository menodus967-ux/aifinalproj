"""One file per dashboard page. A page is a module with a render(sales) function.
app.py finds them by name, so a new stage only has to add its file:
    views/sales.py  views/inventory.py  views/reviews.py  views/marketing.py
    views/compliance.py  views/briefing.py  views/activity.py
"""
