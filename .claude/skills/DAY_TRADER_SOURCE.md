# Day Trader skill pack (third-party)

The eleven `trader-*` folders here are copied unchanged from
https://github.com/Jakeschincariol/day-trader-skill (MIT, by Jake Schincariol),
commit 3d0f4ef6986f4984b7c6bd46f7ff4f87744c3abd, on 2026-12-04. A copy of its LICENSE is in each folder.

Reviewed before install: every SKILL.md read in full; the Python is standard
library only, calls only public data hosts (Yahoo Finance, SEC EDGAR, House
Clerk, Nasdaq Trader, Stooq), reads only SEC_USER_AGENT from the environment,
writes only under trader/, and runs no shell (pdftotext only, as a list).
Its 315 offline tests passed here.

It is built for US stocks (Yahoo data, Alpaca or IBKR as the broker). It does
not cover oil or gold CFDs on Exness MT5. Orders need trader-risk's PASS, the
user's typed yes and Claude's own Allow card; paper trading is the default.
