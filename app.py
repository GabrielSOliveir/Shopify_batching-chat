"""POST /chat: the code decides the stock fact, Qwen only writes the sentence.

If Qwen's sentence does not match the fact, the shopper gets a fixed one instead.
"""

import os

from fastapi import FastAPI, HTTPException
from openai import AsyncOpenAI, OpenAIError
from pydantic import BaseModel, Field

from stock import IN_STOCK, SOLD_OUT, Catalog, reply_agrees

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
MAX_REPLY_TOKENS = 80
SYSTEM_PROMPT = (
    "You write replies for an online clothing store. "
    "Each message has a shopper's question and the verified stock status. "
    "Tell the shopper that status in one or two short, friendly sentences. "
    "The status is always right: never contradict it and never add other facts."
)
# One made-up example per status. A small model follows examples better than rules.
EXAMPLES = [
    ("Do you have this in S?", "IN STOCK. Birch Rain Hat in size S is in stock.",
     "Yes, the Birch Rain Hat in size S is in stock!"),
    ("Is the L in stock right now?", "SOLD OUT. Birch Rain Hat in size L is sold out. It is expected back on 2030-03-05.",
     "Sorry, the Birch Rain Hat in size L is sold out. We expect it back on 2030-03-05."),
    ("Will the M be back soon?", "NOT CONFIRMED. We could not confirm whether Birch Rain Hat in size M is available in this shop.",
     "Sorry, I could not confirm whether the Birch Rain Hat in size M is available in this shop."),
]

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
    reply: str  # what the shopper reads
    reply_source: str  # "model", or "code" when the model's reply was replaced
    model_reply: str
    decision: str
    units_in_stock: int | None
    restock_date: str | None
    reply_agrees: bool  # whether the model's reply matches the decision
    prompt_tokens: int
    reply_tokens: int


def describe(fact, size):
    item = f"{fact.product or 'this item'} in size {size}"
    if fact.decision == IN_STOCK:
        return f"IN STOCK. {item} is in stock."
    if fact.decision == SOLD_OUT:
        if fact.restock_date:
            return f"SOLD OUT. {item} is sold out. It is expected back on {fact.restock_date}."
        return f"SOLD OUT. {item} is sold out. There is no restock date yet."
    return f"NOT CONFIRMED. We could not confirm whether {item} is available in this shop."


def fixed_reply(fact, size):
    """The sentence sent when the model's reply does not match the fact."""
    item = f"the {fact.product}" if fact.product else "this item"
    if fact.decision == IN_STOCK:
        return f"Yes, we have {item} in size {size} in stock."
    if fact.decision == SOLD_OUT:
        if fact.restock_date:
            return f"Sorry, {item} in size {size} is sold out. It should be back in stock on {fact.restock_date}."
        return f"Sorry, {item} in size {size} is sold out, and we don't have a restock date yet."
    return f"I couldn't confirm size {size} for {item} right now."


def user_message(question, status):
    return f"Shopper: {question}\nVerified status: {status}"


def build_messages(question, status):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for example_question, example_status, example_reply in EXAMPLES:
        messages.append({"role": "user", "content": user_message(example_question, example_status)})
        messages.append({"role": "assistant", "content": example_reply})
    messages.append({"role": "user", "content": user_message(question, status)})
    return messages


@app.post("/chat")
async def chat(request: ChatRequest) -> ChatResponse:
    fact = catalog.look_up(request.sku, request.size, request.shop)
    try:
        # While this waits, other shoppers' questions reach vLLM, which batches them.
        completion = await llm.chat.completions.create(
            model=MODEL,
            messages=build_messages(request.question, describe(fact, request.size)),
            temperature=0,
            seed=0,
            max_tokens=MAX_REPLY_TOKENS,
        )
    except OpenAIError as error:
        raise HTTPException(502, "The model server did not answer.") from error
    model_reply = completion.choices[0].message.content.strip()
    agrees = reply_agrees(model_reply, fact)
    return ChatResponse(
        reply=model_reply if agrees else fixed_reply(fact, request.size),
        reply_source="model" if agrees else "code",
        model_reply=model_reply,
        decision=fact.decision,
        units_in_stock=fact.units,
        restock_date=fact.restock_date,
        reply_agrees=agrees,
        prompt_tokens=completion.usage.prompt_tokens,
        reply_tokens=completion.usage.completion_tokens,
    )
