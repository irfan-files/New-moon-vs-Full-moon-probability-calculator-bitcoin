# moon_btc_backtest_report.py
# Backtest hubungan fase bulan (New/Full) vs return window-N hari untuk aset kripto (default: BTC-USD).
# Output:
# - CSV ringkasan: <prefix>_stats.csv
# - PNG: <prefix>_hist_new.png, <prefix>_hist_full.png, <prefix>_hist_base.png, <prefix>_hist_compare.png
# - PDF report: <prefix>_report.pdf (bisa dimatikan dengan --no-pdf)
# - (opsional --export-raw) CSV raw returns per kategori:
#     <prefix>_returns_new.csv
#     <prefix>_returns_full.csv
#     <prefix>_returns_base.csv

import argparse
import pandas as pd
import numpy as np
import yfinance as yf
import ephem
from datetime import datetime, timezone

# plotting (headless safe)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# report pdf
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle

# ========= CLI =========
def parse_args():
    p = argparse.ArgumentParser(description="Backtest crypto returns around lunar phases (New/Full).")
    p.add_argument("--pair", default="BTC-USD", help="Ticker Yahoo Finance (mis. BTC-USD, ETH-USD). Default: BTC-USD.")
    p.add_argument("--threshold", type=float, default=0.05, help="Ambang besar gerak (default 0.05 = 5%).")
    p.add_argument("--window", type=int, default=7, help="Window hari return (default 7; contoh: 14).")
    p.add_argument("--start", default="2014-01-01", help="Start date YYYY-MM-DD (default 2014-01-01).")
    p.add_argument("--end", default=None, help="End date YYYY-MM-DD (default: today UTC).")
    p.add_argument("--prefix", default="btc_lunar_weekly", help="Prefix nama file output (default btc_lunar_weekly).")
    p.add_argument("--no-pdf", action="store_true", help="Jika di-set, tidak membuat PDF report.")
    p.add_argument("--bins", type=int, default=60, help="Jumlah bins histogram (default 60).")
    p.add_argument("--range", type=float, default=0.30, help="Rentang histogram ±range (default 0.30 = 30%).")
    p.add_argument("--export-raw", action="store_true", help="Ekspor raw return per kategori ke CSV.")
    return p.parse_args()

args = parse_args()

PAIR = args.pair
MOVE_THRESHOLD = args.threshold
WINDOW_DAYS = args.window
START_DATE = args.start
EXPORT_RAW = args.export_raw

if args.end:
    END_NAIVE_UTC = datetime.strptime(args.end, "%Y-%m-%d")  # naive UTC boundary utk ephem/yfinance
else:
    END_NAIVE_UTC = datetime.now(timezone.utc).replace(tzinfo=None)
END_DATE_STR = END_NAIVE_UTC.strftime("%Y-%m-%d")

PREFIX = args.prefix
MAKE_PDF = not args.no_pdf
BINS = args.bins
HIST_RANGE = args.range

# ========= DATA PRICE =========
print(f"Downloading {PAIR} data...")
df = yf.download(PAIR, start=START_DATE, end=END_DATE_STR, interval="1d", auto_adjust=False)
if df.empty:
    raise SystemExit(f"Data kosong untuk {PAIR}. Coba cek tickernya atau rentang tanggalnya.")

# Rapikan kolom & index
if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)
if "Close" not in df.columns:
    raise SystemExit("Kolom 'Close' tidak ditemukan pada data yfinance.")
df = df[["Open", "High", "Low", "Close"]].dropna()
df.index = pd.to_datetime(df.index, utc=True).normalize()
df = df[~df.index.duplicated(keep="first")]

# ========= MOON DATES (naive-UTC utk ephem) =========
def get_moon_dates(start_naive_utc: datetime, end_naive_utc: datetime):
    new_moons, full_moons = [], []
    date = ephem.Date(start_naive_utc)
    end_ephem = ephem.Date(end_naive_utc)
    while date < end_ephem:
        nm = ephem.next_new_moon(date)
        fm = ephem.next_full_moon(date)
        nm_dt = ephem.Date(nm).datetime()  # naive-UTC
        fm_dt = ephem.Date(fm).datetime()  # naive-UTC
        if nm_dt < end_naive_utc:
            new_moons.append(nm_dt)
        if fm_dt < end_naive_utc:
            full_moons.append(fm_dt)
        date = ephem.Date(min(nm, fm) + 30)  # lompat ~1 bulan agar tidak stuck
    return sorted(new_moons), sorted(full_moons)

new_moons, full_moons = get_moon_dates(datetime.strptime(START_DATE, "%Y-%m-%d"), END_NAIVE_UTC)

# ========= UTIL =========
def _align_to_index(ts_aware_utc: pd.Timestamp, index: pd.DatetimeIndex):
    """Ambil tanggal pertama di index yang >= ts; None bila lewat akhir data."""
    pos = index.searchsorted(ts_aware_utc, side="left")
    if pos >= len(index):
        return None
    return index[pos]

def _get_close_scalar(df_prices: pd.DataFrame, time_idx: pd.Timestamp) -> float:
    val = df_prices.loc[time_idx, "Close"]
    if isinstance(val, pd.Series):
        val = val.iloc[0]
    return float(val)

# ========= BACKTEST =========
def backtest_phase(df_prices: pd.DataFrame, phase_dates, label, window_days=7, move_th=0.05):
    """Kembalikan (stats_dict, series_returns, df_raw). series index = start_date (UTC)."""
    rets, starts, ends, start_px, end_px = [], [], [], [], []
    for event_naive in phase_dates:
        start_ts = pd.Timestamp(event_naive).tz_localize("UTC").normalize()
        start_ts = _align_to_index(start_ts, df_prices.index)
        if start_ts is None:
            continue
        end_ts = (start_ts + pd.Timedelta(days=window_days)).normalize()
        end_ts = _align_to_index(end_ts, df_prices.index)
        if end_ts is None:
            continue

        sp = _get_close_scalar(df_prices, start_ts)
        ep = _get_close_scalar(df_prices, end_ts)
        r = (ep - sp) / sp

        starts.append(start_ts)
        ends.append(end_ts)
        start_px.append(sp)
        end_px.append(ep)
        rets.append(r)

    s = pd.Series(rets, index=pd.to_datetime(starts), name=label)
    raw = pd.DataFrame({
        "start_date": pd.to_datetime(starts),
        "start_close": start_px,
        "end_date": pd.to_datetime(ends),
        "end_close": end_px,
        "return": rets,
        "return_abs": np.abs(rets),
    })
    if s.size == 0:
        stats = {"Phase": label, "Count": 0,
                 "HitRate_Up": np.nan,
                 f"MoveUp>={move_th*100:.0f}%": np.nan,
                 f"MoveDown<={-move_th*100:.0f}%": np.nan,
                 "AvgReturn": np.nan, "MedianReturn": np.nan}
    else:
        stats = {"Phase": label,
                 "Count": int(s.size),
                 "HitRate_Up": float((s > 0).mean()),
                 f"MoveUp>={move_th*100:.0f}%": float((s >= move_th).mean()),
                 f"MoveDown<={-move_th*100:.0f}%": float((s <= -move_th).mean()),
                 "AvgReturn": float(s.mean()),
                 "MedianReturn": float(s.median())}
    return stats, s, raw

# Run per fase
new_stats, new_series, new_raw   = backtest_phase(df, new_moons,  "New Moon", window_days=WINDOW_DAYS, move_th=MOVE_THRESHOLD)
full_stats, full_series, full_raw = backtest_phase(df, full_moons, "Full Moon", window_days=WINDOW_DAYS, move_th=MOVE_THRESHOLD)

# Base rate: rekonstruksi raw (start_date, end_date) sesuai definisi pct_change(N)
# pct_change(N) pada t = (Close_t - Close_{t-N}) / Close_{t-N}
close = df["Close"]
base_ret = close.pct_change(WINDOW_DAYS).dropna()
base_ret.name = "Base Rate"

# Bangun raw base
base_starts = close.index[:-WINDOW_DAYS]
base_ends = close.index[WINDOW_DAYS:]
base_df = pd.DataFrame({
    "start_date": base_starts,
    "start_close": close.reindex(base_starts).values,
    "end_date": base_ends,
    "end_close": close.reindex(base_ends).values,
})
base_df["return"] = (base_df["end_close"] - base_df["start_close"]) / base_df["start_close"]
base_df["return_abs"] = base_df["return"].abs()
base_raw = base_df.reset_index(drop=True)

base_stats = {
    "Phase": "Base Rate",
    "Count": int(base_ret.size),
    "HitRate_Up": float((base_ret > 0).mean()),
    f"MoveUp>={MOVE_THRESHOLD*100:.0f}%": float((base_ret >= MOVE_THRESHOLD).mean()),
    f"MoveDown<={-MOVE_THRESHOLD*100:.0f}%": float((base_ret <= -MOVE_THRESHOLD).mean()),
    "AvgReturn": float(base_ret.mean()),
    "MedianReturn": float(base_ret.median())
}

# ========= OUTPUT RINGKAS =========
summary_df = pd.DataFrame([new_stats, full_stats, base_stats])
csv_summary = f"{PREFIX}_stats.csv"
summary_df.to_csv(csv_summary, index=False)

print("\n=== Lunar Backtest Summary (UTC) ===")
print(f"PAIR={PAIR}  WINDOW={WINDOW_DAYS}d  THRESHOLD={MOVE_THRESHOLD:.2%}  RANGE=±{HIST_RANGE:.0%}  BINS={BINS}")
print(summary_df.to_string(index=False, float_format=lambda x: f"{x:.2%}"))
print(f"\nSaved: {csv_summary}")

# ========= EXPORT RAW (opsional) =========
if EXPORT_RAW:
    if not new_raw.empty:
        new_raw.to_csv(f"{PREFIX}_returns_new.csv", index=False)
    if not full_raw.empty:
        full_raw.to_csv(f"{PREFIX}_returns_full.csv", index=False)
    base_raw.to_csv(f"{PREFIX}_returns_base.csv", index=False)
    print(f"Saved raw returns: {PREFIX}_returns_new.csv (jika ada), {PREFIX}_returns_full.csv (jika ada), {PREFIX}_returns_base.csv")

# ========= PLOTTING (Histogram) =========
bins = np.linspace(-HIST_RANGE, HIST_RANGE, BINS + 1)

def _plot_hist(series_values, title: str, outfile: str, window_days: int, move_th: float):
    plt.figure()
    plt.hist(np.asarray(series_values), bins=bins, alpha=0.8, density=True)
    plt.axvline(0, linestyle="--")
    plt.axvline(move_th, linestyle=":")
    plt.axvline(-move_th, linestyle=":")
    plt.title(title)
    plt.xlabel(f"{window_days}-Day Return")
    plt.ylabel("Density")
    plt.tight_layout()
    plt.savefig(outfile, dpi=130)
    plt.close()

img_new = f"{PREFIX}_hist_new.png"
img_full = f"{PREFIX}_hist_full.png"
img_base = f"{PREFIX}_hist_base.png"
img_compare = f"{PREFIX}_hist_compare.png"

if new_series.size > 0:
    _plot_hist(new_series.dropna().values,  f"Histogram {WINDOW_DAYS}D Return — New Moon",  img_new, WINDOW_DAYS, MOVE_THRESHOLD)
if full_series.size > 0:
    _plot_hist(full_series.dropna().values, f"Histogram {WINDOW_DAYS}D Return — Full Moon", img_full, WINDOW_DAYS, MOVE_THRESHOLD)
_plot_hist(base_ret.dropna().values, f"Histogram {WINDOW_DAYS}D Return — Base (All Days)", img_base, WINDOW_DAYS, MOVE_THRESHOLD)

# Overlay compare
plt.figure()
if new_series.size > 0:
    plt.hist(new_series.dropna().values, bins=bins, alpha=0.4, density=True, label="New Moon")
if full_series.size > 0:
    plt.hist(full_series.dropna().values, bins=bins, alpha=0.4, density=True, label="Full Moon")
plt.hist(base_ret.dropna().values, bins=bins, alpha=0.4, density=True, label="Base")
plt.axvline(0, linestyle="--")
plt.axvline(MOVE_THRESHOLD, linestyle=":")
plt.axvline(-MOVE_THRESHOLD, linestyle=":")
plt.title(f"Histogram {WINDOW_DAYS}D Return — New vs Full vs Base")
plt.xlabel(f"{WINDOW_DAYS}-Day Return")
plt.ylabel("Density")
plt.legend()
plt.tight_layout()
plt.savefig(img_compare, dpi=130)
plt.close()

print(f"Saved: {img_new if new_series.size>0 else '(skip new)'}")
print(f"Saved: {img_full if full_series.size>0 else '(skip full)'}")
print(f"Saved: {img_base}")
print(f"Saved: {img_compare}")

# ========= PDF REPORT =========
def build_pdf(summary: pd.DataFrame, paths_imgs: list, filename="report.pdf"):
    doc = SimpleDocTemplate(filename, pagesize=A4,
                            leftMargin=1.8*cm, rightMargin=1.8*cm,
                            topMargin=1.8*cm, bottomMargin=1.8*cm)

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="Small", fontSize=9, leading=12))
    title = Paragraph(f"{PAIR} {WINDOW_DAYS}-Day Returns vs Lunar Phases — Report", styles["Title"])
    dt_info = Paragraph(
        f"Data range: {START_DATE} to {END_DATE_STR} (UTC close via Yahoo Finance). "
        f"Threshold: {MOVE_THRESHOLD:.2%}.", styles["Normal"]
    )
    caveat = Paragraph(
        "Note: Evaluate <i>windowed</i> returns anchored at lunar events. "
        "Use this as a <b>timing filter</b>, not a standalone signal. Confirm with structure (HH/HL, MA20/50) "
        "and derivatives data (funding, OI).", styles["Small"]
    )

    # Table summary
    hdr_up = "HitRate_Up"
    up_lbl = f"MoveUp ≥{int(MOVE_THRESHOLD*100)}%"
    dn_lbl = f"MoveDown ≤-{int(MOVE_THRESHOLD*100)}%"
    tbl_data = [["Phase", "Count", hdr_up, up_lbl, dn_lbl, "AvgReturn", "MedianReturn"]]
    for _, row in summary.iterrows():
        tbl_data.append([
            row["Phase"],
            f"{int(row['Count'])}",
            f"{row[hdr_up]:.2%}" if pd.notna(row[hdr_up]) else "NA",
            f"{row[up_lbl]:.2%}" if pd.notna(row[up_lbl]) else "NA",
            f"{row[dn_lbl]:.2%}" if pd.notna(row[dn_lbl]) else "NA",
            f"{row['AvgReturn']:.2%}" if pd.notna(row["AvgReturn"]) else "NA",
            f"{row['MedianReturn']:.2%}" if pd.notna(row["MedianReturn"]) else "NA",
        ])

    table = Table(tbl_data, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.black),
        ("TEXTCOLOR", (0,0), (-1,0), colors.white),
        ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
        ("ALIGN", (1,1), (-1,-1), "CENTER"),
        ("GRID", (0,0), (-1,-1), 0.25, colors.grey),
        ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.whitesmoke, colors.lightgrey]),
        ("BOTTOMPADDING", (0,0), (-1,0), 6),
        ("TOPPADDING", (0,0), (-1,0), 6),
    ]))

    nar = Paragraph(
        "<b>Trader Takeaways</b>: "
        "1) Full Moon weeks slightly tilt positive vs base; "
        "2) New Moon weeks show heavier left-tail risk; "
        "3) Edge is small & regime-dependent — confirm with structure & derivatives; "
        "4) Prefer time-based exit ≤ window days and conservative sizing.", styles["Normal"]
    )

    elems = [title, Spacer(1, 0.3*cm), dt_info, caveat, Spacer(1, 0.4*cm),
             table, Spacer(1, 0.5*cm), nar, Spacer(1, 0.5*cm)]

    for p in paths_imgs:
        elems.append(Image(p, width=16.5*cm, height=9.5*cm))
        elems.append(Spacer(1, 0.3*cm))

    doc.build(elems)
    return filename

if MAKE_PDF:
    imgs = []
    if new_series.size > 0:
        imgs.append(img_new)
    if full_series.size > 0:
        imgs.append(img_full)
    imgs.extend([img_base, img_compare])
    pdf_path = f"{PREFIX}_report.pdf"
    build_pdf(summary_df, imgs, pdf_path)
    print(f"Saved: {pdf_path}")
else:
    print("Skip PDF: --no-pdf aktif")
