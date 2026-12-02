"""Print run=true when this workflow run should go ahead.

Two GitHub schedules feed the workflow:
  * every 15 minutes on weekdays (STOCKS): runs only from 9:30 AM to 4:30 PM US Eastern;
  * once an hour, every day (CRYPTO): runs only while the stock market is closed,
    where the bot refreshes Bitcoin alone and leaves stocks at the close (the hard stop).
GitHub's scheduler works in UTC and ignores daylight saving, so this decides in Eastern
time. A manual or dispatched run (FORCE=1) always goes ahead; the bot itself then picks
a full or crypto-only refresh from the clock.
"""
import os
from datetime import datetime
from zoneinfo import ZoneInfo

STOCKS = "4,19,34,49 13-21 * * 1-5"

now = datetime.now(ZoneInfo("America/New_York"))
minutes = now.hour * 60 + now.minute
market_open = now.weekday() < 5 and 9 * 60 + 30 <= minutes <= 16 * 60 + 30
schedule = os.environ.get("SCHEDULE", "")
if os.environ.get("FORCE") == "1":
    ok = True
elif schedule == STOCKS:
    ok = market_open
else:  # hourly crypto slot
    ok = not market_open
print(f"run={'true' if ok else 'false'}")
