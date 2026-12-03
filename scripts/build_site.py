"""Build the public website version of the app into site/.

    python scripts/build_site.py                          # relative preview image
    SITE_URL=https://jhoskins1722001.github.io/claude python scripts/build_site.py

The site needs no sign-in: the bot's data ships with it and each visitor's trades
are saved on their own device. SITE_URL makes the text-message preview image an
absolute link, which iMessage and most chat apps require.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
APP, SNAP, SITE = ROOT / "app", ROOT / "data" / "snapshot", ROOT / "site"
TITLE = "Olympus Acquisitions · Stockbot"
DESC = "The Olympus Acquisitions stock bot: plain-English trend reads for VOO and a watchlist, charts, and a private trade tracker."


def main() -> None:
    url = os.environ.get("SITE_URL", "").rstrip("/")
    img = f"{url}/thumb.jpg" if url else "thumb.jpg"
    body = (APP / "index.html").read_text()
    body = body.replace('<link rel="artifact-thumbnail" href="thumb.jpg">\n', "")
    head = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta name="theme-color" content="#0b0d10">
<meta name="description" content="{DESC}">
<meta property="og:type" content="website">
<meta property="og:site_name" content="Olympus Acquisitions">
<meta property="og:title" content="{TITLE}">
<meta property="og:description" content="{DESC}">
<meta property="og:image" content="{img}">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
{f'<meta property="og:url" content="{url}/">' if url else ''}
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="{TITLE}">
<meta name="twitter:image" content="{img}">
<link rel="icon" href="brand/emblem.png">
<link rel="apple-touch-icon" href="brand/emblem.png">
<meta name="apple-mobile-web-app-title" content="Olympus">
<meta name="apple-mobile-web-app-capable" content="yes">
<style>html,body{{margin:0}}:root{{padding:env(safe-area-inset-top,0) 0 0}}img{{max-width:100%}}[hidden]{{display:none!important}}</style>
</head>
<body>
"""
    body = body.replace("<title>Olympus Stockbot</title>", f"<title>{TITLE}</title>", 1)
    # A visible build stamp so anyone can tell whether they are seeing the latest version.
    from datetime import datetime
    from zoneinfo import ZoneInfo
    stamp = datetime.now(ZoneInfo("America/New_York")).strftime("%b %-d, %-I:%M %p ET")
    body = body.replace("<footer>Not financial advice · no brokerage access", f"<footer>Site updated {stamp} · Not financial advice · no brokerage access", 1)
    if SITE.exists():
        shutil.rmtree(SITE)
    (SITE / "data").mkdir(parents=True)
    (SITE / "index.html").write_text(head + body + "\n</body>\n</html>\n")
    shutil.copytree(APP / "brand", SITE / "brand")
    shutil.copy(APP / "thumb.jpg", SITE / "thumb.jpg")
    # Netlify headers (read from the published folder whatever the site's base directory is):
    # always fresh pages and data, and public market data readable by the Claude-hosted copy of the app.
    (SITE / "_headers").write_text(
        "/data/*\n  Cache-Control: no-cache\n  Access-Control-Allow-Origin: *\n"
        "/\n  Cache-Control: no-cache\n/index.html\n  Cache-Control: no-cache\n")
    for name in ("latest", "watch", "week", "minute", "runs", "report", "reports", "analysis", "long", "paper", "lab", "paper_momentum", "paper_claude"):
        src = SNAP / f"{name}.json"
        if src.exists():
            shutil.copy(src, SITE / "data" / f"{name}.json")
    print(f"built {SITE} (preview image: {img})")


if __name__ == "__main__":
    main()
