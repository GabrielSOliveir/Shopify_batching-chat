"""Tests with a made-up catalog and a fake model, so they need no GPU."""

import asyncio
import os
import tempfile
from types import SimpleNamespace

import httpx
import pytest

CATALOG = """sku,shop_domain,product_title,variant_size,stock_on_hand,restock_date
A1,one.example,Wool Hat,S,5,
A2,one.example,Wool Hat,M,0,2030-02-01
A3,one.example,Wool Hat,M,0,2030-01-15
A4,one.example,Wool Hat,L,0,
A5,one.example,Wool Hat,XL,0,2030-01-01
A6,one.example,Wool Hat,XL,3,
B1,two.example,Rain Coat,S,9,
"""
_file = tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False)
_file.write(CATALOG)
_file.close()
os.environ["CATALOG_PATH"] = _file.name

import app as endpoint  # noqa: E402
from stock import IN_STOCK, NOT_FOUND, SOLD_OUT, StockFact, reply_agrees  # noqa: E402


@pytest.mark.parametrize("sku,size,shop,expected", [
    ("A1", "S", "one.example", StockFact(IN_STOCK, "Wool Hat", 5)),
    ("A1", "M", "one.example", StockFact(SOLD_OUT, "Wool Hat", 0, "2030-01-15")),
    ("A1", "L", "one.example", StockFact(SOLD_OUT, "Wool Hat", 0)),
    ("A1", "XL", "one.example", StockFact(IN_STOCK, "Wool Hat", 3)),
    ("A1", "XS", "one.example", StockFact(NOT_FOUND, "Wool Hat")),
    ("A1", "S", "two.example", StockFact(NOT_FOUND, "Wool Hat")),
    ("ZZ", "S", "one.example", StockFact(NOT_FOUND)),
])
def test_code_decides_the_fact(sku, size, shop, expected):
    assert endpoint.catalog.look_up(sku, size, shop) == expected


@pytest.mark.parametrize("reply,fact,agrees", [
    ("Yes, the hat is in stock!", StockFact(IN_STOCK), True),
    ("Sorry, it is not in stock.", StockFact(IN_STOCK), False),
    ("Sorry, it's currently not available.", StockFact(SOLD_OUT), True),
    ("It is sold out, back on 2030-01-15.", StockFact(SOLD_OUT, restock_date="2030-01-15"), True),
    ("It is sold out, back on 2030-01-16.", StockFact(SOLD_OUT, restock_date="2030-01-15"), False),
    ("It is sold out.", StockFact(NOT_FOUND), False),
    ("We couldn\u2019t confirm if it is available.", StockFact(NOT_FOUND), True),
    ("Yes, it is available.", StockFact(SOLD_OUT), False),
    ("Thanks for asking!", StockFact(IN_STOCK), False),
    ("We're currently out of hats in M.", StockFact(SOLD_OUT), True),
    ("Sold out until January 15, 2030.", StockFact(SOLD_OUT, restock_date="2030-01-15"), True),
    ("Sold out until January 16, 2030.", StockFact(SOLD_OUT, restock_date="2030-01-15"), False),
    ("We don't currently carry that size.", StockFact(NOT_FOUND), False),
])
def test_reply_check(reply, fact, agrees):
    assert reply_agrees(reply, fact) is agrees


class FakeModel:
    """Repeats the stock status and records how many requests overlap."""

    def __init__(self):
        self.running = self.peak = 0
        self.chat = SimpleNamespace(completions=self)

    async def create(self, messages, **_):
        self.running += 1
        self.peak = max(self.peak, self.running)
        await asyncio.sleep(0.05)
        self.running -= 1
        status = messages[-1]["content"].split("Verified status: ")[1]
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=status))],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20),
        )


def test_20_shoppers_at_once_match_the_catalog(monkeypatch):
    model = FakeModel()
    monkeypatch.setattr(endpoint, "llm", model)
    sizes = ["S", "M", "L", "XL", "XS"] * 4

    async def send_all():
        transport = httpx.ASGITransport(app=endpoint.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await asyncio.gather(*(
                client.post("/chat", json={"question": "In stock?", "sku": "A1", "size": s, "shop": "one.example"})
                for s in sizes
            ))

    responses = asyncio.run(send_all())
    assert model.peak == 20
    for size, response in zip(sizes, responses):
        assert response.status_code == 200
        body = response.json()
        fact = endpoint.catalog.look_up("A1", size, "one.example")
        assert (body["decision"], body["units_in_stock"], body["restock_date"]) == (fact.decision, fact.units, fact.restock_date)
        assert body["reply_agrees"]
        assert body["reply_source"] == "model"


@pytest.mark.parametrize("fact,expected", [
    (StockFact(IN_STOCK, "Wool Hat", 5), "Yes, we have the Wool Hat in size M in stock."),
    (StockFact(SOLD_OUT, "Wool Hat", 0, "2030-01-15"),
     "Sorry, the Wool Hat in size M is sold out. It should be back in stock on 2030-01-15."),
    (StockFact(SOLD_OUT, "Wool Hat", 0),
     "Sorry, the Wool Hat in size M is sold out, and we don't have a restock date yet."),
    (StockFact(NOT_FOUND, "Wool Hat"), "I couldn't confirm size M for the Wool Hat right now."),
    (StockFact(NOT_FOUND), "I couldn't confirm size M for this item right now."),
])
def test_fixed_replies_pass_the_same_check(fact, expected):
    reply = endpoint.fixed_reply(fact, "M")
    assert reply == expected
    assert reply_agrees(reply, fact)


def test_wrong_model_reply_never_reaches_the_shopper(monkeypatch):
    class WrongModel(FakeModel):
        async def create(self, messages, **kwargs):
            completion = await super().create(messages, **kwargs)
            completion.choices[0].message.content = "Sorry, that is sold out."
            return completion

    monkeypatch.setattr(endpoint, "llm", WrongModel())
    request = endpoint.ChatRequest(question="In stock?", sku="A1", size="S", shop="one.example")
    response = asyncio.run(endpoint.chat(request))
    assert response.reply == "Yes, we have the Wool Hat in size S in stock."
    assert response.reply_source == "code"
    assert response.model_reply == "Sorry, that is sold out."
    assert not response.reply_agrees
