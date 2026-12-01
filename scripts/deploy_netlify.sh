#!/usr/bin/env bash
# Publish site/ straight to Netlify through its API, so the website updates on every refresh even when
# Netlify's own GitHub watching is off or pointed at another branch. Needs the repository secret
# NETLIFY_AUTH_TOKEN (a Netlify personal access token); without it this step is skipped.
set -euo pipefail
if [ -z "${NETLIFY_AUTH_TOKEN:-}" ]; then
  echo "NETLIFY_AUTH_TOKEN is not set; skipping the direct Netlify deploy."
  exit 0
fi
SITE="${NETLIFY_SITE:-olympus-stockbot.netlify.app}"
ZIP="$(mktemp -d)/site.zip"
(cd site && zip -qr "$ZIP" .)
OUT="$(mktemp)"
code=$(curl -sS --retry 3 --retry-delay 5 -o "$OUT" -w '%{http_code}' \
  -H "Content-Type: application/zip" -H "Authorization: Bearer ${NETLIFY_AUTH_TOKEN}" \
  --data-binary @"$ZIP" "https://api.netlify.com/api/v1/sites/${SITE}/deploys")
python3 - "$OUT" "$code" <<'PY'
import json, sys
body, code = open(sys.argv[1]).read(), sys.argv[2]
try:
    d = json.loads(body)
except ValueError:
    d = {}
if not code.startswith("2"):
    print(f"Netlify deploy failed (HTTP {code}): {d.get('message') or body[:200]}")
    sys.exit(1)
print(f"Netlify deploy {d.get('id')} {d.get('state')} -> {d.get('ssl_url') or d.get('url')}")
PY
