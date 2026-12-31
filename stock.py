"""Stock facts, decided by code and never by the model."""

import csv
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime

IN_STOCK, SOLD_OUT, NOT_FOUND = "in stock", "sold out", "not found"


@dataclass(frozen=True)
class StockFact:
    decision: str
    product: str | None = None
    units: int | None = None
    restock_date: str | None = None


class Catalog:
    def __init__(self, path):
        self._title_by_sku = {}
        self._variants = defaultdict(list)
        with open(path, newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                self._title_by_sku[row["sku"]] = row["product_title"]
                key = (row["shop_domain"], row["product_title"], row["variant_size"])
                self._variants[key].append(row)

    def look_up(self, sku, size, shop):
        """Find the SKU's product in the requested size, in that shop.

        The SKU only identifies the product: its own size is often not the size
        the shopper asked for. Colors of the same size are added together.
        """
        product = self._title_by_sku.get(sku)
        variants = self._variants.get((shop, product, size), [])
        if not variants:
            return StockFact(NOT_FOUND, product)
        units = sum(int(v["stock_on_hand"]) for v in variants)
        if units > 0:
            return StockFact(IN_STOCK, product, units)
        dates = [v["restock_date"] for v in variants if v["restock_date"]]
        return StockFact(SOLD_OUT, product, 0, min(dates, default=None))


# Checked in this order: "not in stock" must not be read as "in stock".
_REPLY_PATTERNS = [
    (NOT_FOUND, r"(can(?:no|')t|could(?: not|n't)|unable to|not able to) (?:\w+ )?(confirm|find|verify|check)"
                r"|n't have any information"),
    (SOLD_OUT, r"sold out|\bout of\b|(?:not|n't|no longer)(?: \w+)? (?:in stock|available|have|carry)|unavailable"),
    (IN_STOCK, r"in stock|available|we have|we do have"),
]


def read_decision(reply):
    """Return the stock status a reply states, or None if it states none."""
    text = reply.lower().replace("\u2019", "'")
    for decision, pattern in _REPLY_PATTERNS:
        if re.search(pattern, text):
            return decision
    return None


def read_dates(reply):
    """Return the dates in a reply, written as 2026-11-18 or November 18, 2026."""
    dates = re.findall(r"\d{4}-\d{2}-\d{2}", reply)
    for text in re.findall(r"[A-Z][a-z]+ \d{1,2}, \d{4}", reply):
        try:
            dates.append(datetime.strptime(text, "%B %d, %Y").date().isoformat())
        except ValueError:
            pass
    return dates


def reply_agrees(reply, fact):
    """True if the reply states the same status and no date other than the real one."""
    dates = read_dates(reply)
    return read_decision(reply) == fact.decision and all(d == fact.restock_date for d in dates)
