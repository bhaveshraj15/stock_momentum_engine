"""Build the Residual Momentum Tracker workbook (same layout as the user's Momentum Tracker).

    python -m research.resmom.tracker     # -> output/resmom/Residual Momentum Tracker.xlsx

Sheets: Strategy (summary), Orders (this week, from live.py), Holdings, Closed, NAV (weekly
log), XIRR, Charts, Rules. Works in Google Sheets (live prices via GOOGLEFINANCE) and in
Excel (falls back to the 'Last close' column).
Needs openpyxl.
"""
from __future__ import annotations

import re
from datetime import date

import pandas as pd
from openpyxl import Workbook
from openpyxl.chart import BarChart, LineChart, Reference
from openpyxl.comments import Comment
from openpyxl.formatting.rule import CellIsRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.workbook.defined_name import DefinedName

from research.resmom import study as S

OUTFILE = S.OUT / "Residual Momentum Tracker.xlsx"
START = date(2026, 12, 28)          # first fills (Monday open)
CAPITAL = 50_000
ROWS = 60                           # pre-formatted rows in Holdings / Closed
NAV_ROWS = 160                      # ~3 years of weekly rows

HEAD = Font(bold=True, color="FFFFFF")
HEAD_FILL = PatternFill("solid", fgColor="305496")
INPUT_FILL = PatternFill("solid", fgColor="FFF2CC")      # cells the user types into
EST_FILL = PatternFill("solid", fgColor="FCE4D6")        # estimated values to replace
GREEN = PatternFill("solid", fgColor="C6EFCE")
RED = PatternFill("solid", fgColor="FFC7CE")
INR = '#,##0.00'
INR0 = '#,##0'
PCT = '0.00%'
DATE = 'dd-mmm-yyyy'


def latest_orders():
    fs = sorted((S.OUT / "paper" / "n500").glob("orders_*.md"))
    if not fs:
        return pd.DataFrame(columns=["order", "stock", "shares", "price", "value", "industry"]), ""
    txt = fs[-1].read_text(encoding="utf-8")
    rows = []
    for line in txt.splitlines():
        m = re.match(r"\| (BUY|SELL) \| (\S+) \| ([\d.]+) \| ([\d,.]+) \| ([\d,.]+) \| (.*) \|", line)
        if m:
            rows.append(dict(order=m[1], stock=m[2].replace(".NS", ""), shares=float(m[3]),
                             price=float(m[4].replace(",", "")), value=float(m[5].replace(",", "")),
                             industry=m[6].strip()))
    return pd.DataFrame(rows), txt.splitlines()[0].lstrip("# ")


def header(ws, cols, widths):
    for j, (c, w) in enumerate(zip(cols, widths), start=1):
        cell = ws.cell(row=1, column=j, value=c)
        cell.font, cell.fill = HEAD, HEAD_FILL
        cell.alignment = Alignment(wrap_text=True, vertical="center")
        ws.column_dimensions[cell.column_letter].width = w
    ws.row_dimensions[1].height = 32
    ws.freeze_panes = "A2"


def name(wb, nm, ref):
    wb.defined_names[nm] = DefinedName(nm, attr_text=ref)


def build():
    wb = Workbook()
    orders, title = latest_orders()
    buys = orders[orders.order == "BUY"]

    # ------------------------------------------------------------------ Strategy
    st = wb.active
    st.title = "Strategy"
    st.column_dimensions["A"].width = 34
    st.column_dimensions["B"].width = 16
    st.column_dimensions["C"].width = 44
    st["A1"] = "Residual Momentum - Nifty 500 (paper account)"
    st["A1"].font = Font(bold=True, size=14)
    settings = [
        ("Start date (first fills)", START, DATE, "start_date"),
        ("Starting capital (Rs)", CAPITAL, INR0, "start_capital"),
        ("Risk-free return (pa)", 0.06, PCT, "rfr"),
        ("STT (each side, delivery)", 0.001, '0.000%', "stt"),
        ("Exchange txn charge (each side)", 0.0000297, '0.00000%', "txn"),
        ("Stamp duty (buy side)", 0.00015, '0.000%', "stamp"),
        ("GST (on txn charges)", 0.18, PCT, "gst"),
        ("DP charge per sell (Rs)", 15.34, INR, "dp"),
        ("Brokerage per order (Rs)", 0, INR, "brokerage"),
    ]
    st["A3"] = "Settings (yellow = you can change)"
    st["A3"].font = Font(bold=True)
    for i, (lab, val, fmt, nm) in enumerate(settings, start=4):
        st.cell(row=i, column=1, value=lab)
        c = st.cell(row=i, column=2, value=val)
        c.number_format, c.fill = fmt, INPUT_FILL
        name(wb, nm, f"Strategy!$B${i}")
    r0 = 4 + len(settings) + 1
    st.cell(row=r0, column=1, value="Results").font = Font(bold=True)
    hv = f"SUM(Holdings!$K$2:$K${ROWS + 1})"
    stats = [
        ("Days from start", "=MAX(0,TODAY()-start_date)", "0", ""),
        ("Weeks", f"=B{r0 + 1}/7", "0.0", ""),
        ("Years", f"=B{r0 + 1}/365.25", "0.00", ""),
        ("Cash (Rs)", f"=start_capital-SUM(Holdings!$F$2:$F${ROWS + 1})-SUM(Closed!$F$2:$F${ROWS + 1})"
                      f"+SUM(Closed!$J$2:$J${ROWS + 1})", INR, "starting capital - money in open buys - closed buys + closed sale proceeds (after charges)"),
        ("Holdings market value (Rs)", f"={hv}", INR, "live prices in Google Sheets, last close in Excel"),
        ("Account value (Rs)", f"=B{r0 + 4}+B{r0 + 5}", INR, ""),
        ("Total return", f"=B{r0 + 6}/start_capital-1", PCT, ""),
        ("Annualised return", f"=IF(B{r0 + 3}<1,\"(after 1 year)\",(B{r0 + 6}/start_capital)^(1/B{r0 + 3})-1)", PCT,
         "shown once the account is a year old"),
        ("Realised P&L after charges (Rs)", f"=SUM(Closed!$K$2:$K${ROWS + 1})", INR, ""),
        ("Unrealised P&L (Rs)", f"=SUM(Holdings!$L$2:$L${ROWS + 1})", INR, ""),
        ("Unrealised P&L %", f"=IFERROR(B{r0 + 10}/SUM(Holdings!$F$2:$F${ROWS + 1}),0)", PCT, ""),
        ("Closed trades", f"=COUNT(Closed!$K$2:$K${ROWS + 1})", "0", ""),
        ("Win rate", f"=IFERROR(COUNTIF(Closed!$K$2:$K${ROWS + 1},\">0\")/B{r0 + 12},0)", PCT, ""),
        ("Average holding period (days)", f"=IFERROR(AVERAGE(Closed!$H$2:$H${ROWS + 1}),0)", "0", ""),
        ("Max drawdown (from NAV log)", f"=IFERROR(MIN(NAV!$G$2:$G${NAV_ROWS + 1}),0)", PCT, ""),
        ("Sharpe (weekly NAV, annualised)", f"=IFERROR((AVERAGE(NAV!$F$3:$F${NAV_ROWS + 1})-rfr/52)"
                                            f"/STDEV(NAV!$F$3:$F${NAV_ROWS + 1})*SQRT(52),\"(need more weeks)\")", "0.00",
         "excess weekly return / volatility x sqrt(52)"),
        ("Sortino (weekly NAV, annualised)", f"=IFERROR((AVERAGE(NAV!$F$3:$F${NAV_ROWS + 1})-rfr/52)"
                                             f"/SQRT(SUM(NAV!$I$3:$I${NAV_ROWS + 1})"
                                             f"/COUNT(NAV!$F$3:$F${NAV_ROWS + 1}))*SQRT(52),\"(need more weeks)\")", "0.00",
         "uses downside deviation (losing weeks only)"),
        ("XIRR", "=XIRR!$B$7", PCT, ""),
    ]
    for i, (lab, f, fmt, note) in enumerate(stats, start=r0 + 1):
        st.cell(row=i, column=1, value=lab)
        c = st.cell(row=i, column=2, value=f)
        c.number_format = fmt
        if note:
            st.cell(row=i, column=3, value=note).font = Font(italic=True, color="808080")
    r1 = r0 + len(stats) + 2
    st.cell(row=r1, column=1, value="What the backtest says to expect").font = Font(bold=True)
    exp = [("2021-2026", "27.7% / yr", "worst drop -15.8%; not a clean test: the version was picked on 2007-2026 data"),
           ("Jan 2025 - Dec 2026 only", "+14% in total", "before tax; Nifty 500 +6%, 6% cash about +12%"),
           ("2007-2026", "30.7% / yr", "worst drop -32.0%, before tax"),
           ("Trades per year", "about 40", "less than 1 per week; most gains are short-term (20% tax)"),
           ("Do-nothing 1/3 Nifty/gold/Nasdaq", "17.1% / yr", "2021-26, worst drop -15.4%: the bar to beat")]
    for i, (a, b, c) in enumerate(exp, start=r1 + 1):
        st.cell(row=i, column=1, value=a)
        st.cell(row=i, column=2, value=b)
        st.cell(row=i, column=3, value=c).font = Font(italic=True, color="808080")
    st.conditional_formatting.add(f"B{r0 + 7}:B{r0 + 11}", CellIsRule(operator="lessThan", formula=["0"], fill=RED))
    st.conditional_formatting.add(f"B{r0 + 7}:B{r0 + 11}", CellIsRule(operator="greaterThan", formula=["0"], fill=GREEN))

    # ------------------------------------------------------------------ Orders
    od = wb.create_sheet("Orders")
    header(od, ["Order", "Symbol", "Shares", "~Price (last close)", "~Value", "Industry", "Done? (y)"],
           [8, 16, 9, 16, 12, 34, 10])
    for i, r in enumerate(orders.itertuples(), start=2):
        od.cell(row=i, column=1, value=r.order)
        od.cell(row=i, column=2, value=r.stock)
        od.cell(row=i, column=3, value=r.shares)
        od.cell(row=i, column=4, value=r.price).number_format = INR
        od.cell(row=i, column=5, value=r.value).number_format = INR0
        od.cell(row=i, column=6, value=r.industry)
        od.cell(row=i, column=7).fill = INPUT_FILL
    n = len(orders) + 3
    od.cell(row=n, column=1, value=title).font = Font(italic=True)
    od.cell(row=n + 1, column=1, value="Place these at Monday's open (market or limit near the open). "
                                       "Then copy your actual fills into Holdings (buys) or Closed (sells).").font = Font(italic=True)

    # ------------------------------------------------------------------ Holdings
    ho = wb.create_sheet("Holdings")
    cols = ["Symbol", "Buy date", "Buy price", "Qty", "Industry", "Invested incl. charges", "Holding (days)",
            "Holding (weeks)", "Last close (fallback)", "CMP", "Market value", "P/L", "P/L %"]
    header(ho, cols, [14, 13, 11, 7, 26, 14, 10, 10, 12, 11, 13, 12, 9])
    for i in range(2, ROWS + 2):
        a = f"$A{i}"
        ho[f"F{i}"] = f'=IF({a}="","",C{i}*D{i}*(1+stt+stamp+txn*(1+gst))+brokerage)'
        ho[f"G{i}"] = f'=IF({a}="","",TODAY()-B{i})'
        ho[f"H{i}"] = f'=IF({a}="","",G{i}/7)'
        ho[f"J{i}"] = f'=IF({a}="","",IFERROR(GOOGLEFINANCE("NSE:"&{a},"price"),I{i}))'
        ho[f"K{i}"] = f'=IF({a}="","",J{i}*D{i})'
        ho[f"L{i}"] = f'=IF({a}="","",K{i}-F{i})'
        ho[f"M{i}"] = f'=IF({a}="","",L{i}/F{i})'
        for col, fmt in zip("BCFIJKLM", [DATE, INR, INR, INR, INR, INR, INR, PCT]):
            ho[f"{col}{i}"].number_format = fmt
        ho[f"G{i}"].number_format = "0"
        ho[f"H{i}"].number_format = "0.0"
        for col in "ABCDI":
            ho[f"{col}{i}"].fill = INPUT_FILL
    for i, r in enumerate(buys.itertuples(), start=2):     # this week's planned buys, prices estimated
        ho[f"A{i}"] = r.stock
        ho[f"B{i}"] = START
        ho[f"C{i}"] = r.price
        ho[f"C{i}"].fill = EST_FILL
        ho[f"C{i}"].comment = Comment("Estimated (last close). Replace with your actual fill price on Monday.", "tracker")
        ho[f"D{i}"] = r.shares
        ho[f"E{i}"] = r.industry
        ho[f"I{i}"] = r.price
    ho.conditional_formatting.add(f"L2:M{ROWS + 1}", CellIsRule(operator="lessThan", formula=["0"], fill=RED))
    ho.conditional_formatting.add(f"L2:M{ROWS + 1}", CellIsRule(operator="greaterThan", formula=["0"], fill=GREEN))

    # ------------------------------------------------------------------ Closed
    cl = wb.create_sheet("Closed")
    cols = ["Symbol", "Buy date", "Buy price", "Qty", "Industry", "Cost incl. charges", "Sell date", "Holding (days)",
            "Sell price", "Proceeds after charges", "Actual profit", "% gain", "Reason (rank drop / filter / left index)"]
    header(cl, cols, [14, 13, 11, 7, 24, 14, 13, 10, 11, 15, 13, 9, 30])
    for i in range(2, ROWS + 2):
        a = f"$A{i}"
        cl[f"F{i}"] = f'=IF({a}="","",C{i}*D{i}*(1+stt+stamp+txn*(1+gst))+brokerage)'
        cl[f"H{i}"] = f'=IF({a}="","",G{i}-B{i})'
        cl[f"J{i}"] = f'=IF({a}="","",I{i}*D{i}*(1-stt-txn*(1+gst))-dp-brokerage)'
        cl[f"K{i}"] = f'=IF({a}="","",J{i}-F{i})'
        cl[f"L{i}"] = f'=IF({a}="","",K{i}/F{i})'
        for col, fmt in zip("BCFGIJKL", [DATE, INR, INR, DATE, INR, INR, INR, PCT]):
            cl[f"{col}{i}"].number_format = fmt
        cl[f"H{i}"].number_format = "0"
        for col in "ABCDEGIM":
            cl[f"{col}{i}"].fill = INPUT_FILL
    cl.conditional_formatting.add(f"K2:L{ROWS + 1}", CellIsRule(operator="lessThan", formula=["0"], fill=RED))
    cl.conditional_formatting.add(f"K2:L{ROWS + 1}", CellIsRule(operator="greaterThan", formula=["0"], fill=GREEN))

    # ------------------------------------------------------------------ NAV (weekly log)
    nv = wb.create_sheet("NAV")
    header(nv, ["Week ending (Fri)", "Holdings value", "Cash", "Account value", "Index (start=100)",
                "Weekly return", "Drawdown", "Nifty 500 close (optional)", "Downside^2 (helper)"], [15, 14, 12, 14, 12, 12, 11, 16, 12])
    nv["A2"] = START
    nv["B2"] = 0
    nv["C2"] = CAPITAL
    for i in range(2, NAV_ROWS + 2):
        if i > 2:
            nv[f"A{i}"] = f"=A{i - 1}+7"
        nv[f"D{i}"] = f'=IF(OR(B{i}="",C{i}=""),"",B{i}+C{i})'
        nv[f"E{i}"] = f'=IF(D{i}="","",D{i}/start_capital*100)'
        if i > 2:
            nv[f"F{i}"] = f'=IF(OR(D{i}="",D{i - 1}=""),"",D{i}/D{i - 1}-1)'
        nv[f"G{i}"] = f'=IF(D{i}="","",D{i}/MAX($D$2:D{i})-1)'
        if i > 2:
            nv[f"I{i}"] = f'=IF(F{i}="","",MIN(F{i},0)^2)'
        for col, fmt in zip("ABCDEFG", [DATE, INR, INR, INR, "0.00", PCT, PCT]):
            nv[f"{col}{i}"].number_format = fmt
        for col in "BCH":
            nv[f"{col}{i}"].fill = INPUT_FILL
    nv["K2"] = "Each weekend, type Holdings value (Strategy sheet) and Cash for that Friday."
    nv["K3"] = "Weekly return, drawdown, Sharpe and Sortino then update by themselves."
    nv["K2"].font = nv["K3"].font = Font(italic=True, color="808080")

    # ------------------------------------------------------------------ XIRR
    xi = wb.create_sheet("XIRR")
    header(xi, ["Date", "Cash flow (money in = negative)", "Note"], [14, 30, 44])
    xi["A2"], xi["B2"], xi["C2"] = START, -CAPITAL, "starting capital"
    xi["A3"], xi["C3"] = None, "add more rows above row 6 if you add or withdraw money"
    xi["A5"], xi["B5"], xi["C5"] = "=TODAY()", "=Strategy!B" + str(r0 + 6), "current account value"
    xi["A7"], xi["B7"] = "XIRR", "=IFERROR(XIRR(B2:B5,A2:A5),\"(after the first weeks)\")"
    for c in ("A2", "A3", "A4", "A5"):
        xi[c].number_format = DATE
    for c in ("B2", "B3", "B4", "B5"):
        xi[c].number_format = INR
    xi["B7"].number_format = PCT

    # ------------------------------------------------------------------ Charts
    ch = wb.create_sheet("Charts")
    lc = LineChart()
    lc.title, lc.y_axis.title, lc.x_axis.title = "Account value (start = 100)", "Index", "Week"
    lc.add_data(Reference(nv, min_col=5, min_row=1, max_row=NAV_ROWS + 1), titles_from_data=True)
    lc.set_categories(Reference(nv, min_col=1, min_row=2, max_row=NAV_ROWS + 1))
    lc.width, lc.height = 26, 9
    ch.add_chart(lc, "A1")
    dc = LineChart()
    dc.title = "Drawdown"
    dc.add_data(Reference(nv, min_col=7, min_row=1, max_row=NAV_ROWS + 1), titles_from_data=True)
    dc.set_categories(Reference(nv, min_col=1, min_row=2, max_row=NAV_ROWS + 1))
    dc.width, dc.height = 26, 7
    ch.add_chart(dc, "A20")
    bc = BarChart()
    bc.title = "Profit per closed trade (Rs)"
    bc.add_data(Reference(cl, min_col=11, min_row=1, max_row=ROWS + 1), titles_from_data=True)
    bc.set_categories(Reference(cl, min_col=1, min_row=2, max_row=ROWS + 1))
    bc.width, bc.height = 26, 8
    ch.add_chart(bc, "A35")

    # ------------------------------------------------------------------ Rules
    ru = wb.create_sheet("Rules")
    ru.column_dimensions["A"].width = 110
    rules = [
        "RESIDUAL MOMENTUM - NIFTY 500 - how to run it",
        "",
        "CHECK WEEKLY: run it every weekend. The big re-shuffle happens only when the month's last trading day also",
        "ends the trading week (about 5 times a year), on the next open. Other Mondays usually have no orders; it only sells early if a holding falls below rank 20,",
        "leaves the Nifty 500, or the market filter switches to cash (and refills empty slots).",
        "",
        "Every weekend (after Friday's close):",
        "  1. python -m research.resmom.live   -> writes this week's orders (output/resmom/paper/n500/orders_<date>.md)",
        "  2. python -m research.resmom.tracker -> rebuilds this workbook's Orders sheet (or copy the orders by hand)",
        "  3. Monday open: place the orders. Copy buys into Holdings, sells into Closed (with the reason).",
        "  4. Log Friday's Holdings value and Cash in NAV.",
        "",
        "The rules (Volatility-Scaled Residual Momentum, picked by comparing versions on 2007-2026):",
        "  - Score = a stock's Sortino ratio over the last 12 months excluding the last month, after removing what",
        "    its beta to the Nifty 500 explains, divided by the stock's own volatility.",
        "  - Universe = current Nifty 500 members. Hold the top 5, at most 3 per industry.",
        "  - When the month's last trading day also ends the week: keep a holding only if it ranks in the top 10.",
        "  - Other weeks: sell only if a holding falls below rank 20 or leaves the index; refill empty slots.",
        "  - If the Nifty 500 closes a week below its 100-day average: sell everything, hold cash.",
        "  - Skip a stock if one share costs more than its slot (about Rs 10,000 with Rs 50,000).",
        "",
        "Do not change the rules after a bad month: one bad company hurts more with only 5 stocks,",
        "and results vary a lot from year to year. Judge it after 2-3 years, against the do-nothing 1/3 mix.",
        "",
        "Charges model: STT 0.1% each side, exchange 0.00297% each side + 18% GST on it, stamp duty 0.015% on",
        "buys, DP Rs 15.34 per sell. Edit them on the Strategy sheet.",
    ]
    for i, t in enumerate(rules, start=1):
        ru.cell(row=i, column=1, value=t)
    ru["A1"].font = Font(bold=True, size=13)

    wb.move_sheet("Orders", offset=-(wb.sheetnames.index("Orders") - 1))
    OUTFILE.parent.mkdir(parents=True, exist_ok=True)
    wb.save(OUTFILE)
    return OUTFILE


if __name__ == "__main__":
    print(build())
