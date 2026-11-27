<div align="center">

# Triage Desk

**A help-desk inbox that reads every support ticket, sends it to the right team and drafts the first reply.**
<br>
Fast machine learning handles the easy tickets. An AI assistant helps only with the hard ones, and a person always has the final say.

[![CI](https://github.com/ice-user/triage-desk/actions/workflows/ci.yml/badge.svg)](https://github.com/ice-user/triage-desk/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1C3C3C?logo=langchain&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-003B57?logo=sqlite&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)
![Tests](https://img.shields.io/badge/tests-49%20passing-2ea44f)

[**Deploy your own**](#deploy) · [How it works](#how-it-works) · [Results](#results) · [Run it locally](#run-it-locally)

<br>

<img src="docs/screenshots/inbox.png" alt="Triage Desk inbox: ticket list on the left, a ticket with an AI suggestion and draft reply on the right" width="100%">

</div>

<br>

## What it does

Support teams lose hours every day just deciding *who* should handle each ticket. Triage Desk does that sorting the moment a ticket arrives:

| | |
|---|---|
| 📥 **Auto-routing** | Every new ticket gets a team, a type (incident, request, problem, change) and a priority in about 20 ms. |
| 🔁 **Remembers repeats** | If a near-identical ticket was solved before, it reuses that route, and is right **99.5%** of the time. |
| 🚩 **Knows when it's unsure** | Low-confidence tickets go to **Needs review** with a best guess, instead of being routed blindly. |
| 🤖 **AI second opinion** | On a flagged ticket, one click asks an AI assistant. It searches past tickets, then suggests a team, a priority and a reply, with its reason. |
| ✍️ **Ready-to-send replies** | Each ticket gets a draft reply based on how similar tickets were answered. Edit it, then copy it. |
| 🧾 **Full history** | Accept, change, resolve or reopen. Every decision is logged on the ticket. |
| 📄 **Bulk import** | Drop in a CSV of hundreds of tickets and they're all triaged at once. |
| 🔒 **Privacy first** | Emails, phone numbers, IP addresses, links and card numbers are masked before any model sees the text. |

## How it works

The cheap, explainable steps run first. Only tickets that are both **new** and **unclear** reach the AI.

```mermaid
flowchart LR
    A([New ticket]) --> B[Clean up &<br>mask personal data]
    B --> C{Seen a near-identical<br>ticket before?}
    C -- "yes, ≥ 70% alike" --> R([✅ Routed automatically])
    C -- no --> D{Model confident?}
    D -- "yes, ≥ 60%" --> R
    D -- no --> N([🚩 Needs review])
    N -. optional .-> AI[🤖 AI assistant<br>searches past tickets<br>and suggests a team]
    AI -.-> H([👤 A person accepts<br>or changes it])
    N --> H
```

1. **Clean up.** Strips HTML and template junk, and masks personal details.
2. **Seen before?** Compares the ticket with 9,500+ past tickets (TF-IDF + cosine similarity). Close match → reuse its team.
3. **Model.** A TF-IDF + logistic regression classifier predicts team, type and priority, and shows the words that drove the decision.
4. **Needs review.** Anything uncertain waits for a person, who can ask the AI assistant for a suggestion. The assistant is a **LangGraph agent** running open-weight **GPT-OSS 120B** on Groq's free API (see below).

### The AI agent (LangGraph)

```mermaid
flowchart LR
    S([start]) --> A[agent<br>LLM with 2 tools]
    A -- "search_similar_tickets" --> T[search<br>past tickets]
    T --> A
    A -- "submit_decision" --> D{decide<br>valid team?}
    D -- yes --> E([end])
    D -- "no: tell the model why" --> A
    A -- "invented a tool:<br>nudge" --> A
```

- **State machine, not a prompt chain.** A `StateGraph` with three nodes (`agent`, `search`, `decide`) and conditional edges. The state carries the message history, every search the agent ran and the turn count.
- **Two tools.** `search_similar_tickets` looks up how comparable past tickets were routed. `submit_decision` returns the team, priority, reason and draft reply as structured arguments.
- **Self-correction.** If the model names a team that doesn't exist, the `decide` node rejects it, sends the reason back as a tool result and lets the model try again.
- **Bounded.** At most 4 model calls. On the last one the model is forced to call `submit_decision`, so it always ends with an answer or a clean failure.
- **Every step is recorded.** Each search the agent ran is stored on the ticket and shown in the UI under "Why this answer".

<div align="center">
<img src="docs/screenshots/about.png" alt="About page with the four steps and accuracy numbers" width="85%">
</div>

## Results

Tested on **2,384 tickets** the system never saw during training.

<table>
<tr>
<td align="center"><h2>43%</h2>of tickets routed<br>with no human</td>
<td align="center"><h2>80%</h2>accuracy on those<br>automatic routes</td>
<td align="center"><h2>99.5%</h2>accuracy on<br>repeat tickets</td>
<td align="center"><h2>~20 ms</h2>per ticket<br>on a normal CPU</td>
</tr>
</table>

Picking the right team for **brand-new issues** (out of 10 teams):

| Approach | Accuracy |
|---|---:|
| Always guess the most common team | 28.6% |
| Keyword rules | 31.0% |
| **Triage Desk model** | **40.9%** |

Ticket type is predicted correctly **78.9%** of the time (baseline 38.7%).

> **Why 41% on new issues isn't the whole story:** the dataset's team labels are noisy, so no model gets close to 100%. That's why Triage Desk only acts alone when it's confident (80% accurate there) and hands the rest to a person.

## Engineering highlights

- **Caught a data leak most projects miss.** 37% of tickets in the dataset are reworded copies of another ticket. With a normal random split, a ticket's twin sits in the training set and inflates accuracy from 41% to 54%. I grouped near-duplicates (cosine ≥ 0.7, connected components) and used `StratifiedGroupKFold`, so the reported numbers reflect truly new issues.
- **Agentic workflow with LangGraph.** The assistant is a stateful graph with tool calling, conditional routing, a self-correction loop for invalid answers and recovery when the model invents a tool that doesn't exist (a real quirk of GPT-OSS on Groq that I hit in testing).
- **Guardrails on the LLM.** Structured output through a `submit_decision` tool, answers validated against the real team list, a capped number of steps, per-visitor rate limiting, and the API key kept on the server. If the AI fails, nothing else breaks.
- **Model-agnostic AI layer.** Built on LangChain's `ChatOpenAI`, so it works with any OpenAI-compatible API: Groq by default, or fully offline with Ollama by changing one setting.
- **Quality gate in CI.** GitHub Actions retrains the model on every push, fails the build if auto-routed accuracy drops below 75% or the model stops beating keyword rules, runs the 49 tests and builds the Docker image.
- **Reply cleanup.** Past answers are full of placeholders like `Dear [Your Name]` and `<tel_num>`. A cleaner rewrites them into natural sentences. It was checked against all 9,536 past replies.

## Run it locally

**Windows, easiest:** double-click **`start.bat`**. The first time, it asks for your free Groq key (or press Enter to skip the AI). It trains the model if needed and opens http://localhost:8010.

**Any OS:**

```bash
git clone https://github.com/ice-user/triage-desk.git
cd triage-desk
pip install -r requirements.txt
python -m triage.train                  # prepare data + train the model (~40 s)
export GROQ_API_KEY=gsk_...             # optional: turns on the AI assistant
uvicorn api.main:app --port 8000        # open http://localhost:8000
```

Then click **Load sample tickets** to fill the inbox.

**Free AI key:** create one at [console.groq.com/keys](https://console.groq.com/keys). Everything except the AI assistant works without it.

<details>
<summary><b>Run the AI fully offline with Ollama</b></summary>

Install [Ollama](https://ollama.com), run `ollama pull llama3.1`, then start the app with:

```bash
export LLM_BASE_URL=http://localhost:11434/v1
export LLM_MODEL=llama3.1
uvicorn api.main:app --port 8000
```

No key needed.
</details>

<details>
<summary><b>Settings</b></summary>

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | *(none)* | Turns on the AI assistant |
| `LLM_MODEL` | `openai/gpt-oss-120b` | Which model to use |
| `LLM_BASE_URL` | `https://api.groq.com/openai/v1` | Any OpenAI-compatible server, e.g. Ollama |
| `AGENT_LIMIT_PER_HOUR` | `40` | AI calls allowed per visitor per hour |
| `DB_PATH` | `instance/tickets.db` | Where tickets are saved (SQLite) |

</details>

<details>
<summary><b>Docker</b></summary>

```bash
docker build -t triage-desk .
docker run -p 8000:8000 -e GROQ_API_KEY=$GROQ_API_KEY triage-desk
```

The model is trained during the build, so the image is self-contained.
</details>

<details>
<summary><b>Run the tests</b></summary>

```bash
pytest -q        # 49 tests: cleaning, routing, inbox API, the LangGraph agent with a fake model, reply cleanup
```
</details>

## Deploy

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/ice-user/triage-desk)

Click the button, sign in with GitHub, and paste your Groq key when asked. `render.yaml` sets up the rest. The first build takes about 5 minutes.

On Render's free plan the app sleeps after 15 minutes idle (the first visit then takes about a minute), and the inbox resets on each redeploy, which is fine for a demo.

<details>
<summary><b>Hugging Face Spaces instead</b></summary>

Create a **Docker** Space, push this repo to it, add `GROQ_API_KEY` as a secret and set the variable `PORT=7860`.
</details>

## API

Interactive docs are served at **`/docs`**.

<details>
<summary><b>Endpoints</b></summary>

| Method | Path | What it does |
|---|---|---|
| `GET` | `/api/tickets?status=&team=&q=` | Inbox, newest first, with counts per status |
| `POST` | `/api/tickets` | Add a ticket (`subject`, `body`, `requester`); triaged straight away |
| `POST` | `/api/tickets/bulk` | Add up to 500 tickets at once |
| `POST` | `/api/tickets/demo` | Load ~25 sample tickets |
| `GET` | `/api/tickets/{id}` | One ticket, with its triage details and history |
| `PATCH` | `/api/tickets/{id}` | Change `team`, `priority`, `type`, `reply` or `status` |
| `POST` | `/api/tickets/{id}/ai` | Ask the AI assistant for a suggestion |
| `DELETE` | `/api/tickets/{id}` | Delete a ticket |
| `GET` | `/api/teams` | The 10 team names |
| `POST` | `/api/triage` | Triage text without saving it |
| `POST` | `/api/triage/batch` | Triage up to 500 texts without saving |
| `GET` | `/api/metrics` · `/api/health` | Model evaluation and service status |

</details>

## Project structure

```
triage/   data cleaning + PII masking, model, routing rules, similar-ticket search, training
api/      FastAPI app, ticket storage (SQLite), LangGraph AI agent, reply cleanup
web/      the inbox UI: plain HTML, CSS and JavaScript, no framework
tests/    49 pytest tests
```

## Data

About 12,000 English tickets from a public **synthetic** dataset: *customer-support-tickets* by Tobias Bueck (CC BY-NC 4.0). To use real data, export tickets from ServiceNow or Jira with the columns `subject, body, answer, type, queue, priority` and retrain.
