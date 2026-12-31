"""POST /chat: the code decides the stock fact, Qwen only writes the sentence."""

import os

from fastapi import FastAPI, HTTPException
from openai import AsyncOpenAI, OpenAIError
from pydantic import BaseModel, Field

from stock import IN_STOCK, SOLD_OUT, Catalog, reply_agrees

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
MAX_REPLY_TOKENS = 80
SYSTEM_PROMPT = (
    "You write replies for an online clothing store. "
    "Rewrite the stock status as a friendly reply to the shopper, in one or two short sentences. "
    "Keep the status exactly as given and add no other facts. Write dates as YYYY-MM-DD."
)

catalog = Catalog(os.environ.get("CATALOG_PATH", "Product Stock Catalog.csv"))
llm = AsyncOpenAI(
    base_url=os.environ.get("VLLM_URL", "http://127.0.0.1:8000/v1"),
    api_key="not-needed",
    timeout=60,
    max_retries=0,
)
app = FastAPI(title="Batching chat endpoint")


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=300)
    sku: str
    size: str
    shop: str


class ChatResponse(BaseModel):
    reply: str
    decision: str
    units_in_stock: int | None
    restock_date: str | None
    reply_agrees: bool
    prompt_tokens: int
    reply_tokens: int


def describe(fact, size):
    item = f"{fact.product or 'this item'} in size {size}"
    if fact.decision == IN_STOCK:
        return f"{item} is in stock."
    if fact.decision == SOLD_OUT:
        if fact.restock_date:
            return f"{item} is sold out. It is expected back on {fact.restock_date}."
        return f"{item} is sold out. There is no restock date yet."
    return f"We could not confirm whether {item} is available in this shop."


@app.post("/chat")
async def chat(request: ChatRequest) -> ChatResponse:
    fact = catalog.look_up(request.sku, request.size, request.shop)
    try:
        # While this waits, other shoppers' questions reach vLLM, which batches them.
        completion = await llm.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Shopper: {request.question}\nStock status: {describe(fact, request.size)}"},
            ],
            temperature=0,
            seed=0,
            max_tokens=MAX_REPLY_TOKENS,
        )
    except OpenAIError as error:
        raise HTTPException(502, "The model server did not answer.") from error
    reply = completion.choices[0].message.content.strip()
    return ChatResponse(
        reply=reply,
        decision=fact.decision,
        units_in_stock=fact.units,
        restock_date=fact.restock_date,
        reply_agrees=reply_agrees(reply, fact),
        prompt_tokens=completion.usage.prompt_tokens,
        reply_tokens=completion.usage.completion_tokens,
    )
