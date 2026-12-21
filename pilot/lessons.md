# Pilot lessons

What Claude has learned from its own trades and forecasts. Every pilot session reads this file before it
decides, and adds to it after trades close and forecasts are graded. The app shows the rules and the
latest reviews.

## Rules
- Cap 1-month p_up at 0.62 until 30+ of my forecasts are graded: no track record yet, and the model's skill over always-up is ~0 (prior, session 1).
- Don't open a new position within ~7 trading days of its earnings unless the thesis is about the report; when the date is unknown, size at most 0.08 (prior, session 1).
- No new buys in names in a confirmed downtrend that fell more than 3% on the day (e.g. NVDA Dec 2) (prior, session 1).
- Never use the daily technical rating as a reason to buy on its own: across this list since 2014, the share up 21 days later is 60-63% for every rating from Strong sell to Strong buy (briefing Dec 4). Use it only for risk and timing.
- Risk-off regime (S&P below its 200-day and VIX above 20): no new longs, and cap 1-week p_up at 0.50. Re-enter only once the S&P is back above its 50-day or VIX closes under 20 (a close, not intraday), and never chase a 2%+ up day.
- Lift forecasts back to the base rate the session VIX falls under 20: my sub-50% calls in the Dec 11 rebound week went up 76% of the time (n=21), so staying bearish one week too long erased most of my edge over the model (Brier 0.267 vs 0.273 through Dec 21, down from 0.272 vs 0.297). Calls at 50-60% went up 29% of the time (n=100) overall.
- In a hiking cycle (the Fed hiked in Dec 2026, 10-year yield near 4.9%), keep 1-year p_up below the 65-70% base rate for long-duration growth and AI names; don't copy the model's ~80% (prior, Dec 14).
- Write a hard, checkable invalidation into every thesis and act on it the session it triggers, not at the stop (VOO: exit at -4.3% instead of -7%).
- Don't buy a 'pullback in an uptrend' in the month's weakest sector while the index is below its 50-day: that pullback usually becomes a downtrend (MSFT Dec 3; tech went on to -10% for the month).

## Trade reviews
- [S-20261210-1524-VOO] VOO -4.3% in 7 days: I bought a 5% index pullback at p_up 0.60 when the S&P was already under its 50-day average, and it slid 9% off the high as VIX rose from 18 to 26. The thesis was wrong rather than mistimed: "VIX normal and easing" was the load-bearing assumption and it reversed within days. The prewritten invalidation worked and capped the loss at -4.3% versus the -7% stop, although VOO bounced 0.8% the next day. Next time, wait for the index to reclaim its 50-day or for VIX to fall before buying a dip, and size a first-session entry smaller than 0.10 with no track record.
- [S-20261211-1225-MSFT] MSFT -5.9% in 8 days: I bought 'a pullback in an uptrend' at p_up 0.58 while its sector was already the month's laggard (-5.8%) and the index was under its 50-day average. Tech kept rotating out (-10.6% for the month) and the pullback became a downtrend. The thesis was wrong, not the timing: I read a single-stock pattern statistic (66%) while ignoring the sector and market regime it sat in. Exiting on the broken premise saved about 2% versus the stop, but I should have cut it on Dec 10, when the VOO invalidation showed the same regime shift. Next time, sell every position whose thesis relies on that regime when the regime flips, not just the one that names it.

