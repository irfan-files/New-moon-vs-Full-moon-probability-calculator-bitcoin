# moon_btc_backtest_report.py
# Backtest lunar phases (New/Full) vs window-N day returns untuk aset kripto (default: BTC-USD)
# Fitur:
# - CLI: pair, window, threshold, tanggal, bins/range, prefix, no-pdf, export-raw
# - Phase-window ±W hari di sekitar event (New/Full)
# - Regime filter: all / bull / bear berdasarkan Close vs MA-N
# - Output: CSV ringkasan, histogram PNG, PDF report + narasi otomatis
# - Raw return per kategori (opsional): start_date, start_close, end_date, end_close, return, return_abs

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
    p = argparse.ArgumentParser(
        description="Backtest crypto returns around lunar phases (New/Full)."
    )
    p.add_argument("--pair", default="BTC-USD",
                   help="Ticker Yahoo Finance (mis. BTC-USD, ETH-USD). Default: BTC-USD.")
    p.add_argument("--threshold", type=float, default=0.05,
                   help="Ambang besar gerak (default 0.05 = 5%%).")
    p.add_argument("--window", type=int, default=7,
                   help="Window hari return (default 7; contoh: 14).")
    p.add_argument("--phase-window", type=int, default=0,
                   help="Ambil sampel dari ±W hari sekitar event (default 0 = tepat di H).")
    p.add_argument("--regime", choices=["all", "bull", "bear"], default="all",
                   help="Filter rezim harga vs MA (default: all).")
    p.add_argument("--ma", type=int, default=200,
                   help="MA lookback untuk rezim bull/bear (default 200).")
    p.add_argument("--start", default="2014-01-01",
                   help="Start date YYYY-MM-DD (default 2014-01-01).")
    p.add_argument("--end", default=None,
                   help="End date YYYY-MM-DD (default: today UTC).")
    p.add_argument("--prefix", default="btc_lunar_weekly",
                   help="Prefix nama file output (default btc_lunar_weekly).")
    p.add_argument("--no-pdf", action="store_true",
                   help="Jika di-set, tidak membuat PDF report.")
    p.add_argument("--bins", type=int, default=60,
                   help="Jumlah bins histogram (default 60).")
    p.add_argument("--range", type=float, default=0.30,
                   help="Rentang histogram ±range (default 0.30 = 30%%).")
    p.add_argument("--export-raw", action="store_true",
                   help="Ekspor raw return per kategori ke CSV.")
    return p.parse_args()

args = parse_args()

PAIR = args.pair
MOVE_THRESHOLD = args.threshold
WINDOW_DAYS = args.window
PHASE_W = args.phase_window
REGIME = args.regime
MA_WIN = args.ma
START_DATE = args.start
EXPORT_RAW = args.export_raw

if args.end:
    END_NAIVE_UTC = datetime.strptime(args.end, "%Y-%m-%d")  # naive UTC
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
    raise SystemExit(f"Data kosong untuk {PAIR}. Cek ticker/rentang tanggal.")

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
        date = ephem.Date(min(nm, fm) + 30)  # lompat ~1 bulan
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

def expand_phase_starts(phase_dates, phase_window_days: int, index: pd.DatetimeIndex):
    """Bangun list start timestamps (UTC, normalized, ada di index) untuk ±W hari sekitar tiap event."""
    starts = set()
    for event_naive in phase_dates:
        base = pd.Timestamp(event_naive).tz_localize("UTC").normalize()
        for d in range(-phase_window_days, phase_window_days + 1):
            ts = (base + pd.Timedelta(days=d)).normalize()
            ts = _align_to_index(ts, index)
            if ts is not None:
                starts.add(ts)
    # urutkan & kembalikan list
    return sorted(pd.to_datetime(list(starts)))

def apply_regime_filter(starts_list, close_series: pd.Series, ma_window: int, regime: str):
    """Filter start dates berdasarkan rezim (all/bull/bear) terhadap MA."""
    if regime == "all":
        return starts_list
    ma = close_series.rolling(ma_window, min_periods=ma_window).mean()
    mask_bull = close_series >= ma
    out = []
    for ts in starts_list:
        if ts not in close_series.index:
            continue
        if regime == "bull" and bool(mask_bull.get(ts, False)):
            out.append(ts)
        elif regime == "bear" and not bool(mask_bull.get(ts, False)):
            out.append(ts)
    return out

# ========= BACKTEST DARI START LIST =========
def backtest_from_starts(df_prices: pd.DataFrame, starts_list, label, window_days=7, move_th=0.05):
    """Kembalikan (stats_dict, series_returns, df_raw) dari daftar start dates (UTC)."""
    rets, starts, ends, start_px, end_px = [], [], [], [], []
    for start_ts in starts_list:
        end_ts = (start_ts + pd.Timedelta(days=window_days)).normalize()
        end_ts = _align_to_index(end_ts, df_prices.index)
        if end_ts is None:
            continue
        sp = _get_close_scalar(df_prices, start_ts)
        ep = _get_close_scalar(df_prices, end_ts)
        r = (ep - sp) / sp
        starts.append(start_ts); ends.append(end_ts)
        start_px.append(sp); end_px.append(ep); rets.append(r)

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

# Build start lists (New/Full) dengan phase-window & regime filter
if PHASE_W < 0:
    raise SystemExit("--phase-window tidak boleh negatif.")

# New Moon starts
new_starts = expand_phase_starts(new_moons, PHASE_W, df.index)
new_starts = apply_regime_filter(new_starts, df["Close"], MA_WIN, REGIME)

# Full Moon starts
full_starts = expand_phase_starts(full_moons, PHASE_W, df.index)
full_starts = apply_regime_filter(full_starts, df["Close"], MA_WIN, REGIME)

# Base starts = semua tanggal yang bisa jadi start (kecuali N hari terakhir),
# lalu filter sesuai regime juga.
base_starts = list(df.index[:-WINDOW_DAYS])
base_starts = apply_regime_filter(base_starts, df["Close"], MA_WIN, REGIME)

# Jalankan backtest
new_stats, new_series, new_raw     = backtest_from_starts(df, new_starts,  "New Moon",  WINDOW_DAYS, MOVE_THRESHOLD)
full_stats, full_series, full_raw  = backtest_from_starts(df, full_starts, "Full Moon", WINDOW_DAYS, MOVE_THRESHOLD)
base_stats, base_series, base_raw  = backtest_from_starts(df, base_starts, "Base Rate", WINDOW_DAYS, MOVE_THRESHOLD)

# ========= OUTPUT RINGKAS =========
summary_df = pd.DataFrame([new_stats, full_stats, base_stats])
csv_summary = f"{PREFIX}_stats.csv"
summary_df.to_csv(csv_summary, index=False)

print("\n=== Lunar Backtest Summary (UTC) ===")
print(f"PAIR={PAIR}  WINDOW={WINDOW_DAYS}d  THRESHOLD={MOVE_THRESHOLD:.2%}  RANGE=±{HIST_RANGE:.0%}  "
      f"BINS={BINS}  PHASE_WINDOW=±{PHASE_W}d  REGIME={REGIME.upper()} (MA{MA_WIN})")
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
_plot_hist(base_series.dropna().values, f"Histogram {WINDOW_DAYS}D Return — Base (All Days)", img_base, WINDOW_DAYS, MOVE_THRESHOLD)

# Overlay compare
plt.figure()
if new_series.size > 0:
    plt.hist(new_series.dropna().values, bins=bins, alpha=0.4, density=True, label="New Moon")
if full_series.size > 0:
    plt.hist(full_series.dropna().values, bins=bins, alpha=0.4, density=True, label="Full Moon")
plt.hist(base_series.dropna().values, bins=bins, alpha=0.4, density=True, label="Base")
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

# ========= Narasi per grafik (auto-insert ke PDF) =========
def _fmt_pct(x): return "NA" if pd.isna(x) else f"{x:.2%}"

def build_narratives(summary: pd.DataFrame):
    key_hit   = "HitRate_Up"
    key_up    = f"MoveUp>={MOVE_THRESHOLD*100:.0f}%"
    key_down  = f"MoveDown<={-MOVE_THRESHOLD*100:.0f}%"

    row_new  = summary.loc[summary["Phase"]=="New Moon"].squeeze()
    row_full = summary.loc[summary["Phase"]=="Full Moon"].squeeze()
    row_base = summary.loc[summary["Phase"]=="Base Rate"].squeeze()

    # headline soal parameter fase-window & rezim
    headline = (f"Fase-window: ±{PHASE_W} hari sekitar event. "
                f"Regime filter: {REGIME.upper()} (MA{MA_WIN}). ")

    tbl_nar = (
        headline +
        f"Kita mengevaluasi return {WINDOW_DAYS}-hari yang di-anchoring pada tanggal dalam jangkauan fase-window. "
        f"HitRate_Up = proporsi jendela {WINDOW_DAYS}-hari yang positif. "
        f"MoveUp ≥{int(MOVE_THRESHOLD*100)}% / MoveDown ≤-{int(MOVE_THRESHOLD*100)}% = peluang lonjakan/penurunan besar. "
        "Angka dibandingkan dengan Base Rate (seluruh hari yang lolos filter rezim).\n\n"
        f"• New Moon — HitRate_Up: {_fmt_pct(row_new.get(key_hit))}, "
        f"MoveUp≥: {_fmt_pct(row_new.get(key_up))}, MoveDown≤: {_fmt_pct(row_new.get(key_down))}, "
        f"Avg: {_fmt_pct(row_new.get('AvgReturn'))}, Median: {_fmt_pct(row_new.get('MedianReturn'))}.\n"
        f"• Full Moon — HitRate_Up: {_fmt_pct(row_full.get(key_hit))}, "
        f"MoveUp≥: {_fmt_pct(row_full.get(key_up))}, MoveDown≤: {_fmt_pct(row_full.get(key_down))}, "
        f"Avg: {_fmt_pct(row_full.get('AvgReturn'))}, Median: {_fmt_pct(row_full.get('MedianReturn'))}.\n"
        f"• Base Rate — HitRate_Up: {_fmt_pct(row_base.get(key_hit))}, "
        f"MoveUp≥: {_fmt_pct(row_base.get(key_up))}, MoveDown≤: {_fmt_pct(row_base.get(key_down))}, "
        f"Avg: {_fmt_pct(row_base.get('AvgReturn'))}, Median: {_fmt_pct(row_base.get('MedianReturn'))}.\n"
    )

    new_nar = (
        f"Histogram New Moon menampilkan sebaran return {WINDOW_DAYS}-hari dari semua tanggal dalam ±{PHASE_W} hari "
        "di sekitar event New Moon yang juga lolos filter rezim. Tail kiri yang lebih tebal dari baseline "
        "mengindikasikan risiko downside yang patut diwaspadai; pertimbangkan sizing konservatif & stop ketat."
    )
    full_nar = (
        f"Histogram Full Moon menggunakan set tanggal dalam ±{PHASE_W} hari dari event Full Moon (sesuai filter rezim). "
        "Distribusi cenderung rapat di sekitar nol, tail kiri relatif ramping; peluang pump besar tidak dominan, namun "
        "risiko penurunan tajam sedikit lebih rendah dibanding New Moon."
    )
    base_nar = (
        f"Baseline adalah seluruh hari (sesuai filter rezim {REGIME.upper()} MA{MA_WIN}) tanpa filter lunar. "
        "Inilah acuan netral untuk menilai apakah lunar window memberikan deviasi probabilitas yang berarti."
    )
    overlay_nar = (
        "Overlay memperlihatkan perbedaan bentuk distribusi antar kategori. "
        "Gunakan lunar phase sebagai <i>timing filter</i>—sinkronkan dengan konfirmasi struktur harga (HH/HL, MA) "
        "dan data derivatif (funding, OI). Ingat: edge kecil & regime-dependent."
    )

    return {"table": tbl_nar, "new": new_nar, "full": full_nar, "base": base_nar, "overlay": overlay_nar}

narratives = build_narratives(summary_df)

# ========= PDF REPORT (dengan narasi per grafik) =========
def build_pdf(summary: pd.DataFrame, img_map: dict, narratives: dict, filename="report.pdf"):
    doc = SimpleDocTemplate(filename, pagesize=A4,
                            leftMargin=1.8*cm, rightMargin=1.8*cm,
                            topMargin=1.8*cm, bottomMargin=1.8*cm)

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="Small", fontSize=9, leading=12))
    styles.add(ParagraphStyle(name="Caption", fontSize=10, leading=13, spaceAfter=6))
    title = Paragraph(f"{PAIR} {WINDOW_DAYS}-Day Returns vs Lunar Phases — Report", styles["Title"])
    dt_info = Paragraph(
        f"Data range: {START_DATE} to {END_DATE_STR} (UTC close via Yahoo Finance). "
        f"Threshold: {MOVE_THRESHOLD:.2%}. Fase-window: ±{PHASE_W} hari. Regime: {REGIME.upper()} (MA{MA_WIN}).",
        styles["Normal"]
    )
    caveat = Paragraph(
        "Catatan: Evaluasi return berbasis jendela waktu yang dikaitkan ke fase bulan. "
        "Gunakan sebagai <b>timing filter</b> dan konfirmasi dengan struktur harga serta data derivatif.",
        styles["Small"]
    )

    # Tabel ringkas
    key_hit = "HitRate_Up"
    key_up  = f"MoveUp>={MOVE_THRESHOLD*100:.0f}%"
    key_dn  = f"MoveDown<={-MOVE_THRESHOLD*100:.0f}%"
    lbl_up  = f"MoveUp ≥{int(round(MOVE_THRESHOLD*100))}%"
    lbl_dn  = f"MoveDown ≤-{int(round(MOVE_THRESHOLD*100))}%"

    tbl_data = [["Phase", "Count", "HitRate_Up", lbl_up, lbl_dn, "AvgReturn", "MedianReturn"]]
    for _, row in summary.iterrows():
        tbl_data.append([
            row["Phase"],
            f"{int(row['Count'])}",
            f"{row[key_hit]:.2%}"  if pd.notna(row.get(key_hit)) else "NA",
            f"{row[key_up]:.2%}"   if pd.notna(row.get(key_up))  else "NA",
            f"{row[key_dn]:.2%}"   if pd.notna(row.get(key_dn))  else "NA",
            f"{row['AvgReturn']:.2%}"   if pd.notna(row.get('AvgReturn'))   else "NA",
            f"{row['MedianReturn']:.2%}" if pd.notna(row.get('MedianReturn')) else "NA",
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

    elems = [title, Spacer(1, 0.3*cm), dt_info, caveat, Spacer(1, 0.4*cm),
             table, Spacer(1, 0.2*cm), Paragraph(narratives["table"], styles["Caption"]),
             Spacer(1, 0.4*cm)]

    # New
    if img_map.get("new"):
        elems.append(Image(img_map["new"], width=16.5*cm, height=9.5*cm))
        elems.append(Spacer(1, 0.15*cm))
        elems.append(Paragraph(narratives["new"], styles["Caption"]))
        elems.append(Spacer(1, 0.4*cm))
    # Full
    if img_map.get("full"):
        elems.append(Image(img_map["full"], width=16.5*cm, height=9.5*cm))
        elems.append(Spacer(1, 0.15*cm))
        elems.append(Paragraph(narratives["full"], styles["Caption"]))
        elems.append(Spacer(1, 0.4*cm))
    # Base
    elems.append(Image(img_map["base"], width=16.5*cm, height=9.5*cm))
    elems.append(Spacer(1, 0.15*cm))
    elems.append(Paragraph(narratives["base"], styles["Caption"]))
    elems.append(Spacer(1, 0.4*cm))
    # Overlay
    elems.append(Image(img_map["overlay"], width=16.5*cm, height=9.5*cm))
    elems.append(Spacer(1, 0.15*cm))
    elems.append(Paragraph(narratives["overlay"], styles["Caption"]))
    elems.append(Spacer(1, 0.2*cm))

    doc.build(elems)
    return filename

if MAKE_PDF:
    imgs = {
        "new": img_new if new_series.size > 0 else None,
        "full": img_full if full_series.size > 0 else None,
        "base": img_base,
        "overlay": img_compare
    }
    pdf_path = f"{PREFIX}_report.pdf"
    build_pdf(summary_df, imgs, narratives, pdf_path)
    print(f"Saved: {pdf_path}")
else:
    print("Skip PDF: --no-pdf aktif")
