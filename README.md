# Batching chat endpoint

A chat endpoint that answers many shoppers at once, with replies based on real stock data. It uses [vLLM](https://docs.vllm.ai/) and FastAPI on a Colab T4 GPU.

A chatbot that answers one question at a time makes every shopper wait for the whole queue ahead of them. Batching lets the model work on many questions together.

*Learning project based on a simulated Shopify scenario. Not affiliated with Shopify.*

## How it works

1. A shopper's question arrives at `POST /chat` with the SKU, size and shop.
2. **The code decides the stock fact**: it looks for the same product in the requested size, in that shop, and returns *in stock*, *sold out* (with the restock date, if there is one) or *not found*.
3. **Qwen only writes the sentence.** Its prompt has the question and that one fact.
4. The code checks whether the reply states the same fact. If it does not, the shopper gets a fixed sentence written by the code instead.

The endpoint is async, so it sends each question to vLLM without waiting for the previous reply. vLLM batches them as they arrive.

**Why not look up by SKU alone?** In 82% of the replay questions, the size the shopper wants is not the size listed for that SKU. A SKU-only lookup could tell a shopper the shop has a size it does not have.

**Why "not found" is not "we don't have it".** The catalog is an extract, so a missing size is reported as something the shop could not confirm.

## Results

### One at a time vs all at once

The same 20 questions, sent straight to the model on a Colab T4 (one run):

| | One at a time | All at once |
|---|---|---|
| Total time | 13.67 s | 1.51 s |
| Average wait | 7.36 s | 1.14 s |
| Longest wait | 13.67 s | 1.51 s |
| Reply tokens | 867 | 870 |
| Most requests running at once | 1 | 20 |

All 20 shoppers arrive at the same moment, so each wait includes time in the queue. The total time fell by about 9x for nearly the same amount of generated text.

### 20 shoppers through the endpoint

20 stock questions sent at the same moment, with the code in commit `03cfd79`. There is one row per shopper in [`results/20_shoppers.csv`](results/20_shoppers.csv).

| | |
|---|---|
| Answered | 20 of 20 |
| Model replies that match the catalog | 20 of 20, so no reply had to be replaced |
| Total time | 2.45 s |
| Average wait | 2.22 s |
| Worst wait | 2.42 s |
| Longest prompt + reply | 339 tokens, under the 512 limit |

**What the first run caught.** With an instruction-only prompt, the model contradicted the stock fact in some replies, such as saying an item in stock was not available. `reply_agrees` flagged them. Adding one made-up example per status to the prompt fixed these 20.

**A wider check.** Because the prompt was adjusted after seeing those 20, all 500 stock questions in the replay were also sent at once. All 500 were answered. The model's reply passed the check in 495, and the other 5 were replaced by a fixed sentence. For example, the model wrote "No more M sizes are available until after Black Friday" for an item due back on 2026-11-04, and the shopper got "Sorry, the Cobalt Trail Runner in size M is sold out. It should be back in stock on 2026-11-04."

One T4 took 38 s to clear that burst of 500, with a worst wait of 36 s.

In the results file, `reply` is what the shopper reads, `model_reply` is what the model wrote, and `reply_source` says which of the two wrote the final reply.

## How to run it

1. Open [the notebook in Google Colab](https://colab.research.google.com/github/GabrielSOliveir/Shopify_batching-chat/blob/main/batching_vllm_colab.ipynb).
2. Choose **Runtime > Change runtime type > T4 GPU**, then **Runtime > Run all**.
3. When asked, upload the Shopper Question Replay CSV, and later the Product Stock Catalog CSV. The data files are not in this repo.

The tests use a made-up catalog and a fake model, so they need no GPU:

```
pip install -r requirements.txt pytest
pytest
```

## Settings

| Setting | Value | Why |
|---|---|---|
| Model | Qwen2.5-1.5B-Instruct | |
| GPU | Colab T4 | |
| vLLM | 0.36.0 | |
| Context length | 512 tokens | The longest prompt + reply in the replay data is 356 tokens |
| Precision | float16 | The T4 does not support bfloat16 |
| Temperature, seed | 0, 0 | Keeps the wording as repeatable as possible. Stock decisions repeat because code makes them |
| Prefix cache | off | Otherwise a repeated question would look faster than it is |

## Limits

- The endpoint only answers stock questions. Sizing, shipping and returns are not covered.
- The check looks for key phrases. A correct reply in unusual words can be replaced, and a wrong one in unusual words could get through.
- The catalog is loaded from a file when the app starts, not looked up live.

## Files

| File | What it does |
|---|---|
| `app.py` | The `POST /chat` endpoint |
| `stock.py` | Stock lookup and reply check |
| `run_20_shoppers.py` | Sends 20 stock questions at once and saves one row per shopper |
| `test_endpoint.py` | Tests |
| `batching_vllm_colab.ipynb` | Serves the model, compares one at a time with all at once, and runs the endpoint |
