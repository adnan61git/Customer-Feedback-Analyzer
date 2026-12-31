"""Customer Feedback Analyzer: works with any CSV of reviews.

    python feedback_analyzer.py reviews.csv
    python feedback_analyzer.py reviews.csv --text-col Review --rating-col Rating
    python feedback_analyzer.py reviews.csv --collect          # type in new reviews first
    python feedback_analyzer.py reviews.csv --api-url URL      # any JSON API
"""
import argparse
import csv
import json
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

POSITIVE = set("""good great excellent love loved loves like liked amazing awesome best perfect
happy comfortable reliable smooth nice fantastic wonderful recommend satisfied enjoy enjoyed
fun powerful quiet solid pleased fast easy helpful friendly quality superb impressed""".split())
NEGATIVE = set("""bad poor terrible awful worst hate hated problem problems issue issues broke
broken fail failed failure expensive noisy rough slow disappointed disappointing leak leaks
replace replaced repair repairs junk uncomfortable difficult rude defective useless refund
waste""".split())
NEGATIONS = {"not", "no", "never", "don't", "didn't", "isn't", "wasn't", "can't", "won't"}
STOPWORDS = set("""the a an and or but is was are were be been it its this that these those i my
we our you your he she they them of to in on for with at from as so have has had do did does not
no very just all also would could will can than then there here when what which who if out up
one get got me am more only other some even after about over into too""".split())


# ---------- 1. Collect ----------
def collect_reviews(df, text_col, rating_col):
    """Ask for new reviews in the terminal and add them to the data."""
    rows = []
    print("Enter new reviews (leave the text blank to finish).")
    while True:
        text = input("Review: ").strip()
        if not text:
            break
        row = {text_col: text}
        if rating_col:
            row[rating_col] = input("Rating: ").strip()
        rows.append(row)
    return pd.concat([df, pd.DataFrame(rows)], ignore_index=True) if rows else df


# ---------- Loading and column detection ----------
def load_csv(path):
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            with open(path, encoding=encoding, newline="") as f:
                sample = f.read(20000)
            try:
                sep = csv.Sniffer().sniff(sample.split("\n")[0], delimiters=",;\t|").delimiter
            except csv.Error:
                sep = ","
            return pd.read_csv(path, sep=sep, encoding=encoding, dtype=str,
                               on_bad_lines="warn", engine="python")
        except UnicodeDecodeError:
            continue
    sys.exit("Could not read the file with any supported encoding.")


def find_column(df, keywords):
    for key in keywords:
        for col in df.columns:
            if key == str(col).strip().lower():
                return col
    for key in keywords:
        for col in df.columns:
            if key in str(col).lower():
                return col
    return None


def detect_text_column(df):
    col = find_column(df, ["review", "review_text", "reviewtext", "feedback", "comment",
                           "comments", "text", "content", "description"])
    if col is not None:
        return col
    lengths = {c: df[c].dropna().str.len().mean() for c in df.columns}
    lengths = {c: n for c, n in lengths.items() if n == n}
    return max(lengths, key=lengths.get) if lengths else None


# ---------- 3. Clean ----------
def clean_data(df, text_col, rating_col, scale):
    stats = {"rows_loaded": len(df)}
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")].copy()
    for col in df.columns:
        df[col] = (df[col].str.replace(r"\\[rnt]|\s+", " ", regex=True)
                   .str.strip().replace("", pd.NA))

    df = df.dropna(how="all")
    stats["empty_rows_removed"] = stats["rows_loaded"] - len(df)

    before = len(df)
    df = df.drop_duplicates()
    stats["duplicates_removed"] = before - len(df)

    stats["invalid_ratings_cleared"] = 0
    if rating_col:
        raw = df[rating_col]
        # accepts "4", "4.5", "4,5", "4/5", "4 stars"
        num = pd.to_numeric(raw.str.replace(",", ".").str.extract(r"(-?\d+(?:\.\d+)?)")[0],
                            errors="coerce")
        if scale is None:
            top = num.quantile(0.99) if num.notna().any() else 5
            scale = 5 if top <= 5 else 10 if top <= 10 else 100
        num = num.where(num.between(0, scale))
        stats["invalid_ratings_cleared"] = int((raw.notna() & num.isna()).sum())
        df[rating_col] = num

    # a row is useful only if it has review text or a rating
    useful = [c for c in (text_col, rating_col) if c is not None]
    before = len(df)
    df = df.dropna(subset=useful, how="all")
    stats["rows_without_review_or_rating"] = before - len(df)
    stats["rows_kept"] = len(df)
    return df.reset_index(drop=True), stats, scale or 5


# ---------- 4. Sentiment ----------
def words_of(text):
    return re.findall(r"[a-z']+", text.lower())


def text_score(text):
    score, words = 0, words_of(text)
    for i, word in enumerate(words):
        value = (word in POSITIVE) - (word in NEGATIVE)
        if value and NEGATIONS & set(words[max(0, i - 2):i]):
            value = -value
        score += value
    return score


def classify(row, text_col, rating_col, scale):
    """Use the rating if there is one, otherwise judge the words."""
    if rating_col and pd.notna(row[rating_col]):
        share = row[rating_col] / scale
        return "positive" if share >= 0.8 else "negative" if share <= 0.5 else "neutral"
    if text_col and pd.notna(row[text_col]):
        score = text_score(row[text_col])
        return "positive" if score > 0 else "negative" if score < 0 else "neutral"
    return "neutral"


def common_words(series, n=10):
    counts = Counter()
    for text in series.dropna():
        counts.update({w for w in words_of(text) if len(w) > 2 and w not in STOPWORDS})
    return counts.most_common(n)


# ---------- 6. API ----------
def default_api_url(df):
    """For vehicle data, look up the most common make in the free NHTSA database."""
    col = find_column(df, ["vehicle_title", "vehicle", "car"])
    if col is None:
        return None
    makes = df[col].dropna().str.extract(r"^(?:19|20)\d{2}\s+(\S+)")[0].dropna()
    if makes.empty:
        return None
    return ("https://vpic.nhtsa.dot.gov/api/vehicles/getmodelsformake/"
            f"{makes.mode()[0].lower()}?format=json")


def fetch_api(url):
    if not url:
        return {"status": "skipped", "reason": "no --api-url given"}
    try:
        response = requests.get(url, timeout=15)
        response.raise_for_status()
        return {"status": "ok", "url": url, "data": response.json()}
    except (requests.RequestException, ValueError) as error:
        return {"status": "failed", "url": url, "reason": str(error)}


# ---------- 7. Report ----------
def build_report(source, df, stats, text_col, rating_col, scale, api):
    total = len(df)
    lines = ["# Customer Feedback Report", "",
             f"Source: {source}  ", f"Generated: {datetime.now():%Y-%m-%d %H:%M}  ",
             f"Review column: {text_col}; rating column: {rating_col}", "",
             "## Data cleaning", ""]
    lines += [f"- {k.replace('_', ' ').capitalize()}: {v}" for k, v in stats.items()]

    lines += ["", "## Sentiment", ""]
    for label in ("positive", "neutral", "negative"):
        count = int((df["sentiment"] == label).sum())
        lines.append(f"- {label.capitalize()}: {count} ({count / total:.1%})")

    lines += ["", "## Ratings", ""]
    if rating_col and df[rating_col].notna().any():
        r = df[rating_col].dropna()
        lines += [f"- Average: {r.mean():.2f} out of {scale}",
                  f"- Median: {r.median():.2f}", f"- Rated reviews: {len(r)}"]
        group = find_column(df.drop(columns=[rating_col, "sentiment"]),
                            ["product", "vehicle_title", "item", "category", "branch"])
        if group is not None:
            top = df.groupby(group)[rating_col].agg(["mean", "count"])
            top = top[top["count"] >= 5].sort_values("mean", ascending=False)
            for title, part in (("Best rated", top.head(5)), ("Worst rated", top.tail(5)[::-1])):
                if len(part):
                    lines += ["", f"### {title} (at least 5 ratings)", ""]
                    lines += [f"- {name}: {row['mean']:.2f} ({int(row['count'])})"
                              for name, row in part.iterrows()]
    else:
        lines.append("No rating data found.")

    if text_col:
        lines += ["", "## Frequent words", ""]
        for label in ("positive", "negative"):
            words = common_words(df.loc[df["sentiment"] == label, text_col])
            lines.append(f"- In {label} reviews: " +
                         (", ".join(f"{w} ({c})" for w, c in words) or "none"))

    lines += ["", "## API information", "", f"- Status: {api['status']}"]
    if api["status"] == "ok":
        data = api["data"]
        results = data.get("Results") if isinstance(data, dict) else data
        lines.append(f"- Source: {api['url']}")
        if isinstance(results, list):
            lines.append(f"- Records returned: {len(results)}")
    else:
        lines.append(f"- Reason: {api['reason']}")
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description="Analyze customer reviews in any CSV file.")
    p.add_argument("csv_file", nargs="?")
    p.add_argument("--text-col")
    p.add_argument("--rating-col")
    p.add_argument("--scale", type=float, help="maximum rating, e.g. 5 or 10")
    p.add_argument("--api-url")
    p.add_argument("--collect", action="store_true")
    p.add_argument("--out", default="output")
    args = p.parse_args()

    if not args.csv_file:  # e.g. started with the Run button
        args.csv_file = input("Path to your CSV file: ").strip().strip("&'\" ")
    if not Path(args.csv_file).is_file():
        sys.exit(f"File not found: {args.csv_file}")
    df = load_csv(args.csv_file)
    text_col = args.text_col or detect_text_column(df)
    rating_col = args.rating_col or find_column(df, ["rating", "ratings", "stars", "score"])
    for col in (text_col, rating_col):
        if col is not None and col not in df.columns:
            sys.exit(f"Column '{col}' not found. Available: {', '.join(df.columns)}")
    if args.collect:
        df = collect_reviews(df, text_col, rating_col)

    df, stats, scale = clean_data(df, text_col, rating_col, args.scale)
    if df.empty:
        sys.exit("No usable reviews found after cleaning.")
    df["sentiment"] = df.apply(classify, axis=1, args=(text_col, rating_col, scale))
    api = fetch_api(args.api_url or default_api_url(df))

    # ---------- 2. Store ----------
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "cleaned_reviews.csv", index=False)
    df.to_json(out / "cleaned_reviews.json", orient="records", indent=2, force_ascii=False)
    (out / "api_data.json").write_text(json.dumps(api, indent=2), encoding="utf-8")
    report = build_report(Path(args.csv_file).name, df, stats, text_col, rating_col, scale, api)
    (out / "report.md").write_text(report, encoding="utf-8")
    print(report)
    print(f"Files saved in: {out.resolve()}")


if __name__ == "__main__":
    main()