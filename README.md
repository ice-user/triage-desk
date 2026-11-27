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
![Postgres](https://img.shields.io/badge/Postgres-4169E1?logo=postgresql&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)
![Tests](https://img.shields.io/badge/tests-115%20passing-2ea44f)
![ruff](https://img.shields.io/badge/code%20style-ruff-261230)
![mypy: checked](https://img.shields.io/badge/mypy-checked-2a6db2)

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
| 🤖 **AI agent team** | On a flagged ticket, one click sends it to three AI agents: a dispatcher picks the team, a reply writer drafts the answer and a reviewer checks both before a person decides. |
| ✍️ **Ready-to-send replies** | Each ticket gets a draft reply based on how similar tickets were answered. Edit it, then copy it. |
| 🧾 **Full history** | Accept, change, resolve or reopen. Every decision is logged on the ticket. |
| 📄 **Bulk import** | Drop in a CSV of hundreds of tickets and they're all triaged at once. |
| 🔐 **Sign-in and roles** | Admin, agent and viewer roles with secure sessions. A one-click demo login lets visitors try the app without an account. |
| ⚡ **Live agent view** | Watch each AI agent work as it happens: who is thinking, which tool it calls and what it decided. |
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
4. **Needs review.** Anything uncertain waits for a person, who can ask the AI agent team for a suggestion: three **LangGraph** agents running open-weight **GPT-OSS 120B** on Groq's free API (see below).

### The AI agent team (multi-agent, LangGraph)

```mermaid
flowchart LR
    S([start]) --> SUP{supervisor}
    SUP -- "1. route" --> D[🧭 dispatcher<br>searches past tickets,<br>picks team + priority]
    SUP -- "2. draft" --> W[✍️ reply writer<br>reads that team's<br>past replies]
    SUP -- "3. check" --> R[🔍 reviewer<br>checks team + reply]
    D --> SUP
    W --> SUP
    R --> SUP
    SUP -- "approved" --> E([👤 person accepts])
    SUP -. "rejected: send back<br>with feedback (max 1)" .-> D
    SUP -.-> W
```

| Agent | Job | Tools |
|---|---|---|
| **Supervisor** | Decides who works next and handles send-backs. A rule-based LangGraph router, so it costs no model calls. | – |
| **Dispatcher** | Reads the ticket and the classifier's guesses, checks how similar past tickets were routed, picks the team and priority with a reason. | `search_similar_tickets`, `submit_decision` |
| **Reply writer** | Looks up how *the chosen team* answered similar tickets and writes a 2–4 sentence reply with no placeholders. | `find_past_replies`, `submit_reply` |
| **Reviewer** | Checks that the team fits the ticket and the reply answers it. Approves, or sends the work back to the dispatcher (routing issue) or the writer (reply issue) with feedback. | `submit_review` |

- **Each agent is its own LangGraph subgraph** (`agent → tools → decide`) with structured output through a submit tool, a turn limit, and a forced submit on the last turn.
- **Self-correction at two levels.** Inside an agent, an invalid answer (such as a team that doesn't exist) is sent back to that model with the reason. Across agents, the reviewer can send work back once.
- **Recovers from a real model quirk:** GPT-OSS sometimes calls a tool that doesn't exist; the agent is nudged and retries.
- **Fully traced.** The ticket stores every agent's step and tool call, and the UI shows the timeline under "Why this answer".
- **Typical run:** 5 model calls and about 9 seconds per ticket on Groq's free tier.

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
- **Multi-agent system with LangGraph.** A supervisor graph coordinates three specialist agents (dispatcher, reply writer, reviewer), each a tool-calling subgraph with structured output. The reviewer can send work back to the agent at fault, and every agent corrects its own invalid answers and recovers when the model invents a tool that doesn't exist (a real quirk of GPT-OSS on Groq that I hit in testing).
- **Guardrails on the LLM.** Structured output through a `submit_decision` tool, answers validated against the real team list, a capped number of steps, per-visitor rate limiting, and the API key kept on the server. If the AI fails, nothing else breaks.
- **Model-agnostic AI layer.** Built on LangChain's `ChatOpenAI`, so it works with any OpenAI-compatible API: Groq by default, or fully offline with Ollama by changing one setting.
- **Quality gate in CI.** GitHub Actions retrains the model on every push, fails the build if auto-routed accuracy drops below 75% or the model stops beating keyword rules, runs ruff, mypy and the 115 tests with a coverage gate, and builds the Docker image.
- **Reply cleanup.** Past answers are full of placeholders like `Dear [Your Name]` and `<tel_num>`. A cleaner rewrites them into natural sentences. It was checked against all 9,536 past replies.

## Production features

Beyond the model, the app is built like something you could put in front of a real team.

- **Secure sessions.** Passwords are hashed with `scrypt` and a random salt. A login creates a random session token that is stored only as a hash and sent in an `HttpOnly`, `SameSite=Lax` cookie (marked `Secure` over HTTPS), so scripts in the page can't read it. Failed logins are rate limited per IP (10 per 15 minutes).
- **Role-based access control.** Every endpoint checks the signed-in user's role:

  | Role | Can do |
  |---|---|
  | **Viewer** | Read tickets, stats and history. Cannot change anything. |
  | **Agent** | Everything a viewer can, plus create tickets, edit, accept or resolve them, and ask the AI team. |
  | **Admin** | Everything an agent can, plus delete tickets, bulk import, load sample tickets and manage users. |

- **Demo mode.** With `DEMO_MODE=true`, the login page shows a "Try the demo" button that signs visitors in as a shared agent account, so anyone can try the public deployment without registering. That account can't be used with a password.
- **Audit trail.** Each ticket's history records who did what ("Accepted · by Asha"), while automatic routing is logged as a system action.
- **Postgres or SQLite.** Storage uses SQLAlchemy 2. Set `DATABASE_URL` to a Postgres database (a free Neon one works) so tickets survive restarts; with no value it uses a local SQLite file for development.
- **Live agent streaming.** `POST /api/tickets/{id}/ai/stream` sends the LangGraph agents' progress as server-sent events (`thinking`, `tool`, `step`, then the updated `ticket`), so the UI shows each agent working in real time. If a run fails, the ticket is left unchanged.
- **Usage tracking.** Each AI run records tokens and model time per agent. A live usage panel on the About page shows runs, p50 and p95 latency, average model calls and tokens, and the reviewer's approval rate.
- **CI.** Every push runs `ruff` (lint), `mypy` (types), the tests with an 80% coverage gate, the model quality gate and a Docker build.

## Run it locally

**Windows, easiest:** double-click **`start.bat`**. The first time, it asks for your free Groq key (or press Enter to skip the AI). It trains the model if needed and opens http://localhost:8010. It also turns on `DEMO_MODE`, so the login page has a **Try the demo** button and you don't need an account.

**Any OS:**

```bash
git clone https://github.com/ice-user/triage-desk.git
cd triage-desk
pip install -r requirements.txt
python -m triage.train                  # prepare data + train the model (~40 s)
export GROQ_API_KEY=gsk_...             # optional: turns on the AI assistant
uvicorn api.main:app --port 8000        # open http://localhost:8000
```

**Signing in.** The first time you need a login. Pick one:

- Set `ADMIN_EMAIL` and `ADMIN_PASSWORD` before starting (the admin is created on startup if it doesn't exist), or
- create a user from the command line (it asks for a password):

  ```bash
  python -m api.users create --email you@example.com --name "You" --role admin
  ```

- or set `DEMO_MODE=true` and click **Try the demo** on the login page.

Then sign in as an admin and click **Load sample tickets** to fill the inbox.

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
| `DATABASE_URL` | *(none)* | Postgres connection string (`postgres://` and `postgresql://` URLs are accepted). If empty, SQLite is used |
| `DB_PATH` | `instance/tickets.db` | SQLite file used when `DATABASE_URL` is empty |
| `ADMIN_EMAIL` | *(none)* | With `ADMIN_PASSWORD`, creates this admin on startup if it doesn't exist |
| `ADMIN_PASSWORD` | *(none)* | Password for that admin (at least 8 characters) |
| `DEMO_MODE` | `false` | Adds a "Try the demo" button that signs visitors in as a shared agent |
| `SESSION_DAYS` | `7` | How long a login lasts |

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
pytest -q        # 115 tests: cleaning, routing, inbox API, sign-in and roles, the agent team and its streaming with a fake model, reply cleanup
```
</details>

## Deploy

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/ice-user/triage-desk)

Click the button, sign in with GitHub, and paste your Groq key when asked. Also fill in `ADMIN_EMAIL` and `ADMIN_PASSWORD` (your admin login) and `DATABASE_URL` (below). `render.yaml` sets up the rest, including `DEMO_MODE=true` so visitors can click "Try the demo". The first build takes about 5 minutes.

On Render's free plan the app sleeps after 15 minutes idle (the first visit then takes about a minute). Without a database URL the inbox resets on each redeploy, which is fine for a quick demo, but a free Postgres database keeps it:

1. Sign up at [neon.tech](https://neon.tech) (free).
2. Create a project and copy its connection string.
3. Paste it as the `DATABASE_URL` environment variable on Render. Never commit it to the repo.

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
| `POST` | `/api/tickets/{id}/ai/stream` | Same, streamed as server-sent events (`thinking`, `tool`, `step`, `ticket`, `error`) |
| `DELETE` | `/api/tickets/{id}` | Delete a ticket |
| `GET` | `/api/teams` | The 10 team names |
| `POST` | `/api/triage` | Triage text without saving it |
| `POST` | `/api/triage/batch` | Triage up to 500 texts without saving |
| `GET` | `/api/metrics` · `/api/health` | Model evaluation and service status |
| `GET` | `/api/stats` | Live numbers: ticket counts, auto-routed share, AI latency (p50/p95), tokens, approval rate |
| `POST` | `/api/auth/login` · `/api/auth/logout` | Sign in with email and password, or sign out |
| `POST` | `/api/auth/demo` | Sign in as the shared demo agent (only when `DEMO_MODE=true`) |
| `GET` | `/api/auth/me` · `/api/auth/config` | The signed-in user, and whether demo mode is on |
| `GET` `POST` | `/api/users` | List or add users (admin only) |

Most endpoints need a session (sign in first; the cookie is set automatically), and writes depend on your role. Without a session they return `401`, and with the wrong role `403`. Public: `/api/health`, `/api/metrics`, `/api/teams`, `/api/samples` and `/api/auth/*`.

</details>

## Project structure

```
triage/   data cleaning + PII masking, model, routing rules, similar-ticket search, training
api/      FastAPI app, ticket storage (SQLAlchemy: Postgres or SQLite), sign-in and roles (auth.py, users.py), LangGraph multi-agent team, reply cleanup
web/      the inbox UI: plain HTML, CSS and JavaScript, no framework
tests/    115 pytest tests
scripts/  eval_agents.py: compares the AI team with the classifier on held-out hard tickets
```

## Data

About 12,000 English tickets from a public **synthetic** dataset: *customer-support-tickets* by Tobias Bueck (CC BY-NC 4.0). To use real data, export tickets from ServiceNow or Jira with the columns `subject, body, answer, type, queue, priority` and retrain.
