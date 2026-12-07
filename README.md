# Kuro-Hack

Our solution for the Langfuse × Kuro Hackathon: a client that reads the legend of a construction drawing (PDF) and counts how many times each legend symbol appears on the plan. The solver lives in `python/src/client` (see `python/SOLUTION.md`); training drawings are in `dataset/`.

---

# 📐 Langfuse × Kuro Hackathon: team guide

Construction drawings are full of symbols, and every drawing comes with a **legend** that explains them.
During the evaluation, the hackathon server sends your client a drawing. Your client has to:

1. **Read the legend** to work out which symbols this drawing uses.
2. **Count** how many times each one appears on the plan.

You get the drawing and nothing else: no list of symbols to look for. Working that out is part of the challenge.

## 📁 What's in here

| folder | what it is |
| --- | --- |
| [`typescript/`](typescript) | Starter client in TypeScript (Bun). |
| [`python/`](python) | Starter client in Python (uv, FastAPI). |
| [`dataset/`](dataset) | Training drawings with their true counts, and the **rules for counting**. |
| [`team/`](team) | Your team name and icon, shared by both starters. |

## 👥 Set up your team

Set your team name (and an icon, if you like) in **[`team/config.toml`](team/config.toml)**. You can leave the rest as it is:

```toml
[team]
name = "Your team name"    # this is how you show up on the leaderboard
iconPath = "team_icon.png" # absolute, or relative to the team folder
```

To use your own icon, drop an image into `team/` and point `iconPath` at it.

Then pick **one** starter and follow its README to get it running. Both do the same thing: they keep your team online, receive drawings and send back your counts. You only write `solve()`.

---

## 🔌 How your client talks to the server

```mermaid
sequenceDiagram
    participant C as Your client
    participant S as Hackathon server

    Note over C: only if .env has no key
    C->>S: POST /api-key (team name)
    S-->>C: your team's gateway key, saved in .env

    loop every 5 seconds
        C->>S: POST /heartbeat (team name, icon)
        S-->>C: OK, you're online
    end

    C->>S: GET /jobs (any drawing for us?)
    Note over S: Admin starts the evaluation
    S-->>C: drawing PDF + request_id (⏱️ starts)
    Note over C: solve(pdf)<br/>read the legend, count the symbols
    C->>S: POST /answer { "counts": { "socket": 14, ... } } (⏱️ stops)
    Note over S: scored 🏆
```

**0. Your key.** First set your team name in [`team/config.toml`](team/config.toml): nothing works until you do. Then start the starter, and it fills in your keys in `.env` automatically.

**1. Heartbeat.** The starter registers your team when it starts, then again every 5 seconds. If the server doesn't hear from you for 15 seconds, it marks you offline, and **offline teams don't get drawings**, so keep the client running.

**2. Drawing.** Your client always connects out to the server, so it works from any network and nothing has to reach your laptop. The starter keeps asking the server for the next drawing (`GET /jobs`), and the server answers as soon as there is one: the PDF, plus a `request_id` that tags your model calls, so their cost counts for this drawing. You get one drawing at a time.

**3. Answer.** The starter runs your `solve()` and sends the result back (`POST /answer`): one entry per symbol in the legend, keyed by the legend's word (upper or lower case doesn't matter):

```json
{ "counts": { "socket": 14, "switch": 6, "light": 9 } }
```

**Your time** for a drawing runs on the server, from the moment it hands you the PDF until your answer arrives. Each drawing is handed out once: if your client restarts while solving it, that drawing is lost. With several machines running under one team name, only one of them gets each drawing.

Try it with a training drawing. The starter also listens on your own machine for this (it prints its port when it starts):

```bash
curl -F file=@dataset/plan-1.pdf -F request_id=test-1 http://localhost:<port>/upload
```

---

## 🤖 Calling models

Each starter has ready-made OpenAI and Anthropic clients. They go through the **Langfuse AI Gateway** with your team key (`LANGFUSE_GATEWAY_KEY` in `.env`, filled in automatically when it's missing), and every call made while answering a drawing counts toward that drawing's cost.

To see which models your key can use (pass a model's `id` as `model`):

```bash
curl https://gateway.cloud.langfuse.com/openai/v1/models -H "Authorization: Bearer <your key>"
curl https://gateway.cloud.langfuse.com/anthropic/v1/models -H "Authorization: Bearer <your key>"
```

> 💸 Your key has a **budget**. When it runs out, every call with it fails, including your solution's. The Build screen shows what each team has spent so far.

---

## 🏆 Scoring

There are two winners: **Accuracy** and **Composite**.

**Accuracy.** Each symbol on each drawing scores 100% for an exact count, minus the share you're off by. 8 instead of 10 is 80%, 13 instead of 10 is 70%, and off by 10 or more is 0%. Your accuracy is the average over every symbol on every drawing.

- A symbol you leave out counts as a count of 0.
- A symbol that isn't in the legend scores 0% if you count it above 0.
- An error, a malformed answer, or no answer within **5 minutes** scores 0% for every symbol on that drawing.

**Composite.** Your accuracy, minus up to 25% of it for speed and up to 25% for cost. The fastest team loses nothing for speed and the slowest loses 25%. Everyone else is spaced evenly by rank in between. Cost works the same way, using your average cost per drawing.

What counts as a symbol (doors, multipliers, scope boundaries, demolished items, …) is in the [rules for counting](dataset/README.md#rules-for-counting).

---

## 🧰 Using your key with coding tools

**Claude Code:** run `claude /logout` once, then start it with:

```bash
ANTHROPIC_BASE_URL="https://gateway.cloud.langfuse.com/anthropic" ANTHROPIC_AUTH_TOKEN="<your key>" ANTHROPIC_API_KEY="" claude
```

**Codex:** add this to `~/.codex/config.toml`, and `export LANGFUSE_GATEWAY_KEY=<your key>` before running `codex`:

```toml
model_provider = "langfuse"

[model_providers.langfuse]
name = "Langfuse"
base_url = "https://gateway.cloud.langfuse.com/openai/v1"
env_key = "LANGFUSE_GATEWAY_KEY"
wire_api = "responses"
```

> ⚠️ Coding tools spend from the **same budget** as your solution.

---

## 🛠️ Good to know

- Feel free to restructure the code, swap the framework, or add files. Just keep the heartbeat and the loop that fetches drawings working.
- Your team key is in your starter's `.env`. **Don't share it**: everything spent with it counts against your budget. Delete that line to fetch it again from the server.

Good luck, and happy counting! ⚡
