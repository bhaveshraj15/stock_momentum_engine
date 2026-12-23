# Universe history (Nifty 50 point-in-time membership)

Built 2026-12-23.

**CSV files are not kept in git.** `python -m research.resmom.lists` downloads the archived
official index lists (`snapshots/`) and `symbolchange.csv`. `nifty50_changes.csv` was built by
hand and cannot be downloaded: keep a backup of it.

## Files

| File | What it is |
|---|---|
| `nifty50_changes.csv` | Nifty 50 constituent changes from 2012-04 to 2026-09. Columns: `effective_date,added,removed,source_url,notes`. Each row is one added/removed pair. One side is empty when the index went to or from 51 names (Tata Motors DVR in 2016–17, and the temporary demerger dummies JIOFIN 2023, ITCHOTELS 2025 and TMCV 2025). `effective_date` is the first trading day under the new composition (the change happens at the close of the previous day). |
| `nifty50_members_2012-11-01.txt` | Constituents as of 2012-11-01. Reconstructed by starting from the official Dec-2026 list and undoing every change back to that date. |
| `../../config/universes/nifty50_pit_superset.yaml` | Every Nifty 50 member since 2012-01-01 that yfinance still has data for: 86 of 93 names. |
| `../../config/universes/nifty50_2026-12.yaml`, `nifty_next50_2026-12.yaml`, `nifty100_2026-12.yaml` | Current lists, taken from the official niftyindices.com constituent CSVs. |
| `../../config/universes/dax40_2026-12.yaml` | Current DAX 40. |

Symbols are the yfinance symbols **as of today**, so renamed stocks appear under their new names:

- TATAMOTORS → TMPV (and the TMCV demerger)
- LTIM → LTM
- ZOMATO → ETERNAL
- Sesa Goa / Sesa Sterlite → VEDL
- Bharti Infratel (INFRATEL) → INDUSTOWER
- Indiabulls Housing (IBULHSGFIN) → SAMMAANCAP
- McDowell (MCDOWELL-N) → UNITDSPR
- TATAGLOBAL → TATACONSUM

## How the change history was checked

- Starting from the official 50 names and undoing every change back to 2012-11-01 and 2012-01-01 gives exactly 50 names each time. There were no consistency errors: every name being "added" was a member at that point, and every name being "removed" was not.
- The following changes were checked against NSE/IISL press releases:
  - 2013-04, 2013-09, 2014-09, 2015-03, 2016-04, 2017-03, 2017-05 and 2026-09
  - the March 2026 review, which made **no** Nifty 50 change
  - the ITC Hotels and TMCV dummy exits
- The rest come from the Wikipedia "NIFTY 50" index-changes table, cross-checked with news where possible.
- The Wikipedia table **leaves out** the Tata Motors DVR (added 2016-04-01 as the 51st security, removed 2017-09-29) and the temporary demerger dummies. These were added here from press releases and news.
- **Independent check against archived official constituent CSVs (Wayback Machine).** For each archived `ind_niftylist.csv` / `ind_nifty50list.csv`, I compared the snapshot with the membership the reconstruction gives for that date (renamed symbols mapped). 12 readable snapshots:
  - 11 match **exactly**: 2013-10-13, 2014-07-09, 2016-03-10, 2017-10-16, 2019-12-18, 2020-11-07, 2021-09-03, 2022-07-28, 2023-01-26, 2024-02-05 and 2024-07-01. Together with the official Dec-2026 list, this confirms net membership at all of these dates. It rules out any swap missing from the file between 2013-10 and 2026-12.
  - 1 mismatch: 2015-05-19. The snapshot still lists DLF and JINDALSTEL instead of IDEA and YESBANK. The press release and news clearly say that change took effect on 2015-03-27, so the archived file looks stale.
- Rows marked with a trailing `?` in `notes`:
  - **Wikipedia-only rows from 2014 onward:** net membership is confirmed by the snapshots, but the exact effective date only comes from Wikipedia. It could be off by a day or two.
  - **2012-04 and 2012-09:** Wikipedia only and not confirmed by any snapshot, but they come before the 2012-11-01 start.
- The pairing of added and removed names within one date has no meaning.
- `nifty50_members_2012-11-01.txt` is a plain list with one ticker per line and no header. Its provenance is this README.

## Residual survivorship bias: historical members with NO yfinance data

These 7 names were Nifty 50 members after 2012 but no longer return data on yfinance. Checks were run on both .NS and .BO symbols.

| Symbol | Company | Member during | Why the data is gone |
|---|---|---|---|
| HDFC.NS | Housing Development Finance Corp | 2012 → 2023-07-13 | Merged into HDFC Bank |
| CAIRN.NS | Cairn India | 2012 → 2016-04-01 | Merged into Vedanta in 2017 |
| IDFC.NS | IDFC Ltd | 2012 → 2015-05-29 | Merged into IDFC First Bank in 2024 |
| JPASSOCIAT.NS | Jaiprakash Associates | 2012 → 2014-03-28 | Insolvency, no data |
| RANBAXY.NS | Ranbaxy Laboratories | 2012 → 2014-03-28 | Merged into Sun Pharma in 2015 |
| STER.NS | Sterlite Industries | → 2012-09-28 | Merged into Sesa Sterlite in 2013 (before the 2012-11 start, so it does not matter) |
| TATAMTRDVR.NS | Tata Motors DVR | 2016-04-01 → 2017-09-29 | DVR shares cancelled in 2024. It was a duplicate share class of Tata Motors, so the impact is small. |

Of the **2012-11-01 membership, 5 of 50 names (10%)** have no price data: HDFC, CAIRN, IDFC, JPASSOCIAT and RANBAXY. Over time the gap shrinks. From 2016-04 onward only HDFC (to 2023-07) and TATAMTRDVR (to 2017-09) are missing. A point-in-time backtest should treat a missing member as "in the index but untradeable". Do not quietly drop the index to 44–49 names. Either way, report this as a bias. HDFC is the biggest gap because it carried a large index weight.

## Other data caveats

- **Demerger price drops are NOT adjusted in yfinance** (`auto_adjust=True` only covers dividends and splits). Examples:
  - TMPV fell from 655.3 to 392.2 on 2025-10-14 (TMCV demerger).
  - ITC fell about 4.5% on 2025-01-06 (ITC Hotels demerger).
  - RELIANCE dropped around 2023-07-20/21 (Jio Financial demerger).
  - VEDL had a multi-way demerger around 2026-05.

  These look like real crashes to a momentum signal. Consider masking or patching these dates.
- TMPV.NS carries the full Tata Motors history back to 2012. Its price history before 2025-10 is the combined company (passenger plus commercial vehicles).
- Several historical tickers are listed later than 2012, but all of them listed before they joined the Nifty: INDUSTOWER (2012-12), SAMMAANCAP (2013-07), LTM (2016-07), HDFCLIFE (2017-11), SBILIFE (2017-10), ETERNAL (2021-07) and JIOFIN (2023-08).
- Penny or distressed ex-members (RCOM, RPOWER, YESBANK, IDEA, JPASSOCIAT) can show extreme returns after they left the index. That only matters if your code looks outside the membership mask.
