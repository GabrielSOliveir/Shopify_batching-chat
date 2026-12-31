"""Send stock questions (20 by default) to /chat at the same time and save one row per shopper."""

import argparse
import asyncio
import csv
import time
from pathlib import Path

import httpx

COLUMNS = [
    "question_id", "sku", "size", "shop",
    "decision", "units_in_stock", "restock_date",
    "reply", "reply_source", "model_reply", "reply_agrees", "wait_seconds",
    "prompt_tokens", "reply_tokens", "status",
]


def load_questions(path, shoppers):
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["needs_stock_lookup"] == "True"]
    if len(rows) < shoppers:
        raise SystemExit(f"Need {shoppers} stock questions, found {len(rows)}.")
    return rows[:shoppers]


async def ask(client, url, question):
    row = {
        "question_id": question["question_id"],
        "sku": question["product_sku"],
        "size": question["variant_size"],
        "shop": question["shop_domain"],
    }
    body = {"question": question["question_text"], **{k: row[k] for k in ("sku", "size", "shop")}}
    start = time.perf_counter()
    try:
        response = await client.post(url, json=body)
        response.raise_for_status()
        row |= {k: v for k, v in response.json().items() if k in COLUMNS}
        row["status"] = "ok"
    except httpx.HTTPStatusError as error:
        row["status"] = f"error {error.response.status_code}"
    except httpx.HTTPError as error:
        row["status"] = f"error {type(error).__name__}"
    row["wait_seconds"] = round(time.perf_counter() - start, 2)
    return row


async def run(url, questions):
    async with httpx.AsyncClient(timeout=120) as client:
        start = time.perf_counter()
        rows = await asyncio.gather(*(ask(client, url, q) for q in questions))
        return rows, time.perf_counter() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay_csv")
    parser.add_argument("--shoppers", type=int, default=20)
    parser.add_argument("--url", default="http://127.0.0.1:8010/chat")
    parser.add_argument("--out", default="results/20_shoppers.csv")
    args = parser.parse_args()

    rows, total = asyncio.run(run(args.url, load_questions(args.replay_csv, args.shoppers)))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    waits = [r["wait_seconds"] for r in rows]
    print(f"Rows: {len(rows)} | ok: {sum(r['status'] == 'ok' for r in rows)}")
    print(f"Model replies that match the catalog decision: {sum(r.get('reply_agrees') is True for r in rows)}/{len(rows)}")
    print(f"Replaced by a fixed sentence: {sum(r.get('reply_source') == 'code' for r in rows)}")
    print(f"Total: {total:.2f} s | average wait: {sum(waits) / len(waits):.2f} s | worst wait: {max(waits):.2f} s")


if __name__ == "__main__":
    main()
