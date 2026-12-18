"""Build the public website version of the app into site/.

    python scripts/build_site.py                          # relative preview image
    SITE_URL=https://jhoskins1722001.github.io/claude python scripts/build_site.py

The site needs no sign-in: the bot's data ships with it and each visitor's trades
are saved on their own device. SITE_URL makes the text-message preview image an
absolute link, which iMessage and most chat apps require.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
APP, SNAP = ROOT / "app", ROOT / "data" / "snapshot"
SITE = Path(os.environ["SITE_DIR"]).resolve() if os.environ.get("SITE_DIR") else ROOT / "site"  # tests build elsewhere
TITLE = "Olympus Acquisitions · Stockbot"
KEEP = ("lab_broad.json", "lab_broad.md")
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
    from datetime import datetime
    from zoneinfo import ZoneInfo
    # results written by other workflows (the broad-list backtest) survive the rebuild
    keep = {n: (SITE / "data" / n).read_bytes() for n in KEEP if (SITE / "data" / n).exists()}
    try:
        prev = json.loads((SITE / "version.json").read_text())
    except (OSError, ValueError):
        prev = {}
    if SITE.exists():
        shutil.rmtree(SITE)
    (SITE / "data").mkdir(parents=True)
    for n, b in keep.items():
        (SITE / "data" / n).write_bytes(b)
    # cloud saves: Supabase project address and public (anon) key from GitHub secrets; safe to publish,
    # the deals table only lets each signed-in user reach their own rows
    sb_url, sb_key = os.environ.get("SUPABASE_URL", "").strip(), os.environ.get("SUPABASE_ANON_KEY", "").strip()
    if sb_url.startswith("https://") and sb_key and "service_role" not in sb_key and not sb_key.startswith("sb_secret_"):
        esc = lambda v: v.replace("&", "&amp;").replace('"', "&quot;").replace("<", "&lt;")
        head = head.replace("</head>", f'<meta name="sb-url" content="{esc(sb_url.rstrip("/"))}">\n<meta name="sb-key" content="{esc(sb_key)}">\n</head>', 1)
        # comps through the app's own RentCast key (supabase/functions/rentcast), once that function is deployed
        if os.environ.get("RC_SERVER", "").strip() == "1":
            head = head.replace("</head>", '<meta name="rc-server" content="1">\n</head>', 1)
    # The app's version changes only when the app itself changes, not on every data refresh: the page is
    # byte-for-byte the same between market-data updates, so phones don't reload and caches stay consistent.
    # The app compares this with version.json when it comes back to the screen and reloads for a newer one.
    page = head + body + "\n</body>\n</html>\n"
    digest = hashlib.sha256((page + "".join(p.name + str(p.stat().st_size) for p in sorted((APP / "brand").iterdir()))).encode()).hexdigest()[:16]
    version = prev.get("v") if prev.get("h") == digest and prev.get("v") else datetime.now(ZoneInfo("UTC")).strftime("%Y%m%d%H%M%S")
    page = page.replace("</head>", f'<meta name="build" content="{version}">\n</head>', 1)
    (SITE / "version.json").write_text(json.dumps({"v": version, "h": digest}))
    (SITE / "index.html").write_text(page)
    # same app at a second address: if a CDN edge ever holds on to a stale index.html, this one is still fresh
    (SITE / "app.html").write_text(page)
    shutil.copytree(APP / "brand", SITE / "brand")
    shutil.copy(APP / "thumb.jpg", SITE / "thumb.jpg")
    # Netlify headers (read from the published folder whatever the site's base directory is):
    # always fresh pages and data, and public market data readable by the Claude-hosted copy of the app.
    (SITE / "_headers").write_text(
        "/data/*\n  Cache-Control: no-cache\n  Access-Control-Allow-Origin: *\n"
        "/\n  Cache-Control: no-cache\n/index.html\n  Cache-Control: no-cache\n/version.json\n  Cache-Control: no-cache\n")
    for name in ("latest", "watch", "week", "minute", "runs", "report", "reports", "analysis", "long", "paper", "lab", "paper_momentum", "paper_claude"):
        src = SNAP / f"{name}.json"
        if src.exists():
            shutil.copy(src, SITE / "data" / f"{name}.json")
    print(f"built {SITE} (preview image: {img})")


if __name__ == "__main__":
    main()
