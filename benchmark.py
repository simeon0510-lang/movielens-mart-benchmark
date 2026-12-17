"""Benchmark full and incremental updates of a MovieLens ratings summary."""

from argparse import ArgumentParser
from csv import DictWriter
from datetime import datetime
import hashlib
from pathlib import Path
import json
import platform
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from zipfile import ZipFile

import duckdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
SIZES = (10_000, 40_000, 80_000)
BATCHES = (100, 1_000, 10_000)
REPEATS = 9

AGGREGATE = """
SELECT film_id, rating_day, count(*) AS rating_count, sum(rating) AS rating_sum
FROM {source}
GROUP BY film_id, rating_day
"""
FULL = ["DELETE FROM mart", "INSERT INTO mart " + AGGREGATE.format(source="events")]
INCREMENTAL = ["""
INSERT INTO mart
""" + AGGREGATE.format(source="batch") + """
ON CONFLICT (film_id, rating_day) DO UPDATE SET
    rating_count = mart.rating_count + excluded.rating_count,
    rating_sum = mart.rating_sum + excluded.rating_sum
"""]


def load(con, archive_path):
    with ZipFile(archive_path) as archive:
        raw = archive.read("ml-100k/u.data")
    rows = [tuple(map(int, row.split())) for row in raw.splitlines()]
    assert len(rows) == 100_000 and all(1 <= row[2] <= 5 for row in rows)
    # Pass the dataset through a temporary CSV once. Later timings start in DuckDB.
    with TemporaryDirectory(prefix="movielens-benchmark-") as directory:
        source = Path(directory) / "ratings.tsv"
        source.write_bytes(raw)
        con.execute("""
            CREATE TABLE source AS
            WITH input AS (
                SELECT row_number() OVER () AS source_row, *
                FROM read_csv(?, delim='\t', header=false,
                    columns={'user_id':'INTEGER','film_id':'INTEGER',
                             'rating':'INTEGER','event_ts':'BIGINT'},
                    parallel=false)
            )
            SELECT row_number() OVER (ORDER BY event_ts, source_row) AS event_id,
                film_id, DATE '1970-01-01' + CAST(event_ts // 86400 AS INTEGER) AS rating_day,
                rating
            FROM input
        """, [str(source)])
    return {
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "ratings": len(rows),
        "users": len({row[0] for row in rows}),
        "films": len({row[1] for row in rows}),
        "first_date": str(con.execute("SELECT min(rating_day) FROM source").fetchone()[0]),
        "last_date": str(con.execute("SELECT max(rating_day) FROM source").fetchone()[0]),
    }


def setup(con, history, size, scenario):
    if scenario == "late":
        # Hold out the first size events from the baseline history.
        first, last, batch_first, batch_last = size, history + size, 0, size
    else:
        first, last, batch_first, batch_last = 0, history, history, history + size
    con.execute("CREATE OR REPLACE TABLE baseline AS SELECT * FROM source WHERE event_id > ? AND event_id <= ?", [first, last])
    con.execute("CREATE OR REPLACE TABLE batch AS SELECT * FROM source WHERE event_id > ? AND event_id <= ?", [batch_first, batch_last])
    con.execute("CREATE OR REPLACE TABLE baseline_mart AS " + AGGREGATE.format(source="baseline"))
    con.execute("CREATE OR REPLACE TABLE after_batch AS SELECT * FROM baseline UNION ALL SELECT * FROM batch")
    assert con.execute("SELECT count(*), count(DISTINCT event_id) FROM after_batch").fetchone() == (history + size, history + size)
    expected = con.execute(
        AGGREGATE.format(source="after_batch") + " ORDER BY film_id, rating_day"
    ).fetchall()
    key_counts = con.execute("""
        SELECT count(*), count(b.film_id)
        FROM (SELECT DISTINCT film_id, rating_day FROM batch) AS k
        LEFT JOIN baseline_mart AS b USING (film_id, rating_day)
    """).fetchone()
    return expected, key_counts


def run_method(con, statements, expected):
    con.execute("CREATE OR REPLACE TABLE events AS SELECT * FROM baseline")
    con.execute("DROP TABLE IF EXISTS mart")
    con.execute("""
        CREATE TABLE mart (
            film_id INTEGER, rating_day DATE, rating_count BIGINT, rating_sum HUGEINT,
            PRIMARY KEY (film_id, rating_day)
        )
    """)
    con.execute("INSERT INTO mart SELECT * FROM baseline_mart")
    start = perf_counter_ns()
    con.execute("BEGIN")
    con.execute("INSERT INTO events SELECT * FROM batch")
    for statement in statements:
        con.execute(statement)
    con.execute("COMMIT")
    elapsed = (perf_counter_ns() - start) / 1e6
    actual = con.execute("SELECT * FROM mart ORDER BY film_id, rating_day").fetchall()
    assert actual == expected, "The materialized aggregate differs from the reference."
    return elapsed


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def figures(summary, output):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    chosen = [r for r in summary if r["scenario"] == "chronological" and r["batch"] == 1_000]
    fig, ax = plt.subplots(figsize=(7, 3.7), layout="constrained")
    for name, label, marker in [("full", "Полный пересчёт", "o"), ("incremental", "Инкрементальное обновление", "s")]:
        med = np.array([r[f"{name}_median_ms"] for r in chosen])
        q1 = np.array([r[f"{name}_q1_ms"] for r in chosen])
        q3 = np.array([r[f"{name}_q3_ms"] for r in chosen])
        ax.errorbar(SIZES, med, yerr=[med - q1, q3 - med], marker=marker, capsize=4, label=label)
    ax.set(xlabel="Оценок в истории", ylabel="Время обновления, мс", xticks=SIZES)
    ax.grid(alpha=.22)
    ax.legend()
    fig.savefig(output / "01_history.png", dpi=210)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.7), layout="constrained")
    for history, marker in zip(SIZES, ["o", "s", "^"]):
        chosen = [r for r in summary if r["scenario"] == "chronological" and r["history"] == history]
        ax.plot(BATCHES, [r["speedup"] for r in chosen], marker=marker, label=f"История {history:,}".replace(",", " "))
    late = next(r for r in summary if r["scenario"] == "late")
    ax.scatter(late["batch"], late["speedup"], c="black", marker="D", label="Поздняя порция, история 80 000")
    ax.axhline(1, color="gray", linestyle="--", linewidth=1)
    ax.set(xscale="log", xlabel="Оценок в порции", ylabel="Отношение медиан", xticks=BATCHES, xticklabels=BATCHES)
    ax.grid(alpha=.22)
    ax.legend()
    fig.savefig(output / "02_batch.png", dpi=210)
    plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path, help="Path to the MovieLens 100K ZIP archive")
    parser.add_argument("--output", type=Path, default=HERE / "run", help="Directory for a new set of results")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    records, summary = [], []
    with duckdb.connect(config={"threads": 1}) as con:
        metadata = load(con, args.archive)
        scenarios = [("chronological", h, b) for h in SIZES for b in BATCHES]
        scenarios.append(("late", 80_000, 1_000))
        for scenario, history, size in scenarios:
            expected, (affected, existing) = setup(con, history, size, scenario)
            # One warm-up for each method, then alternate method order.
            run_method(con, FULL, expected)
            run_method(con, INCREMENTAL, expected)
            times = {"full": [], "incremental": []}
            for repeat in range(REPEATS):
                order = (("full", FULL), ("incremental", INCREMENTAL))
                if repeat % 2:
                    order = order[::-1]
                for order_index, (method, statements) in enumerate(order, 1):
                    ms = run_method(con, statements, expected)
                    times[method].append(ms)
                    records.append(dict(scenario=scenario, history=history, batch=size,
                                        repeat=repeat + 1, order=order_index, method=method, ms=ms))
            item = dict(scenario=scenario, history=history, batch=size, keys=affected,
                        existing_keys=existing, mart_rows=len(expected), checks=2 * (REPEATS + 1))
            for method, samples in times.items():
                q1, median, q3 = np.quantile(samples, [.25, .5, .75])
                item.update({f"{method}_q1_ms": q1, f"{method}_median_ms": median, f"{method}_q3_ms": q3})
            item["speedup"] = item["full_median_ms"] / item["incremental_median_ms"]
            summary.append(item)
    metadata.update(dict(duckdb=duckdb.__version__, python=platform.python_version(),
                         matplotlib=matplotlib.__version__, numpy=np.__version__, os=platform.platform(),
                         cpu=platform.processor(), repeats=REPEATS, threads=1,
                         generated_at=datetime.now().astimezone().isoformat(timespec="seconds")))
    write_csv(output / "timings.csv", records)
    write_csv(output / "summary.csv", summary)
    (output / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    figures(summary, output)


if __name__ == "__main__":
    main()

