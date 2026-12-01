"""Print run=true while a refresh is useful: weekdays 9:30 AM to 4:30 PM US Eastern.

GitHub's scheduler works in UTC and ignores daylight saving, so the workflow fires
over a wider UTC window and this script decides in Eastern time. A manual run
(FORCE=1) always goes ahead.
"""
import os
from datetime import datetime
from zoneinfo import ZoneInfo

now = datetime.now(ZoneInfo("America/New_York"))
minutes = now.hour * 60 + now.minute
ok = os.environ.get("FORCE") == "1" or (now.weekday() < 5 and 9 * 60 + 30 <= minutes <= 16 * 60 + 30)
print(f"run={'true' if ok else 'false'}")
