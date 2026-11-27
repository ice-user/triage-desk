# Service Desk Triage Agent

A ticket inbox for support teams. Every new ticket is read as it arrives, sent to the right team, given a type and priority, and gets a draft first reply. Simple, fast checks handle the easy tickets on their own; only the unclear ones are flagged for a person, with an optional AI suggestion (OpenAI's open-weight GPT-OSS 120B, via Groq's free API).

## What a support agent does with it

- **New tickets are sorted automatically.** Add one ticket, upload a CSV of many, or load the demo tickets. Each is triaged the moment it is saved.
- **Unsure ones wait in "Needs review".** If the system has not seen a similar ticket and the model is not confident, the ticket is flagged with its best guess instead of being routed blindly.
- **Ask the AI.** On a flagged ticket, the AI searches past tickets and suggests a team, a priority and a reply, with its reason. Nothing changes until you accept it.
- **Edit and copy the reply.** The draft starts from the most similar past ticket's answer, with template placeholders removed. Change it as needed and copy it into your mail or helpdesk tool.
- **Accept or resolve.** Change the team or priority if needed, then accept (routed) or mark it resolved. Every change is kept in the ticket's history.

```
ticket ─► 1. clean up + hide personal data ─► 2. seen this before? ─► 3. text classifier ─► 4. AI agent
                                                                      (confident?)         (searches past tickets)
```

## Results

Measured on 2,384 tickets the system never saw during training.

| What | Result |
|---|---:|
| Tickets routed automatically, with no human | 42.9% |
| Accuracy on those automatic routes | 80.5% |
| Accuracy on repeat tickets (matched to a past ticket) | 99.5% |
| Accuracy on brand-new issues: this model | **40.9%** |
| Accuracy on brand-new issues: keyword rules | 31.0% |
| Accuracy on brand-new issues: always pick the most common team | 28.6% |
| Ticket type (incident, request, problem, change) | 78.9% |

Tickets that are not routed automatically wait in "Needs review", where a person can ask the AI for a suggestion or decide themselves.

## Run it locally

**On Windows:** double-click `start.bat`. The first time, it asks for your free Groq key (or leave it blank to run without the AI), then opens the app at http://localhost:8010.

**Anywhere:**

```bash
pip install -r requirements.txt
python -m triage.train                  # prepares data and trains the model (~40 s)
export GROQ_API_KEY=gsk_...             # optional: turns on the AI agent
uvicorn api.main:app --port 8000        # open http://localhost:8000
pytest -q                               # run the tests
```

**Free AI key:** sign up at [console.groq.com/keys](https://console.groq.com/keys) and create a key. Without one, everything except the AI agent still works.

**Or run the AI fully offline with Ollama:** install [Ollama](https://ollama.com), run `ollama pull llama3.1`, then start the app with `LLM_BASE_URL=http://localhost:11434/v1` and `LLM_MODEL=llama3.1`. No key needed.

| Setting | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | (none) | Turns on the AI agent |
| `LLM_MODEL` | `openai/gpt-oss-120b` | Which model to use |
| `LLM_BASE_URL` | `https://api.groq.com/openai/v1` | Any OpenAI-compatible server, e.g. Ollama |
| `AGENT_LIMIT_PER_HOUR` | `40` | AI calls allowed per visitor per hour |
| `DB_PATH` | `instance/tickets.db` | Where tickets are saved |

Tickets are stored in a single SQLite file, `instance/tickets.db`, created on first use (kept out of git). Delete it to start with an empty inbox.

With Docker: `docker build -t triage . && docker run -p 8000:8000 -e GROQ_API_KEY=$KEY triage`

## Deploy

**Render (free tier):** push to GitHub, then on Render choose New → Blueprint and pick the repo. `render.yaml` sets up the service and health check and asks for `GROQ_API_KEY`.

**Hugging Face Spaces:** create a Docker Space, push this repo to it, add `GROQ_API_KEY` as a secret and a `PORT=7860` variable.

The free Render tier sleeps after inactivity, so the first request can take about a minute. Its disk is wiped on every redeploy, so saved tickets there are a demo store only; use a paid disk (and point `DB_PATH` at it) to keep them.

## How it stays safe and cheap

- The AI only sees the hard tickets; the rest are handled in about 20 ms on a normal CPU, for free, with the words that drove each decision shown.
- The AI must pick one of the 10 real teams, or its answer is thrown out. If it fails, the rest of the app keeps working.
- Emails, phone numbers, IP addresses, links and card numbers are hidden before any model sees the ticket.
- AI calls are limited per visitor, and the API key stays on the server.
- Automated checks block a release if accuracy drops.

## Tech stack

Python, FastAPI, scikit-learn, GPT-OSS 120B on Groq (via the OpenAI Python SDK), plain HTML/CSS/JavaScript, Docker, GitHub Actions, Render.

## Technical details

- Classifier: TF-IDF features with logistic regression. Repeat tickets are found by cosine similarity (≥ 0.7) to past tickets; the classifier routes on its own only at confidence ≥ 0.6.
- About 37% of the dataset's tickets are reworded copies of another ticket. To keep the "brand-new issues" numbers honest, near-copies are kept on the same side of the train/test split (grouped cross-validation, `StratifiedGroupKFold`).
- The AI agent uses tool calling with one tool, `search_similar_tickets`, a capped number of steps, and strict JSON output.
- Each ticket stores the full triage result, the AI's answer (if run) and a plain-English history of every change.

## API

Interactive docs at `/docs`.

| Method | Path | What it does |
|---|---|---|
| GET | `/api/tickets?status=&team=&q=&limit=200` | Inbox, newest first, with counts per status |
| POST | `/api/tickets` | Add a ticket (`subject`, `body`, `requester`); it is triaged straight away |
| POST | `/api/tickets/bulk` | Add up to 500 tickets at once |
| POST | `/api/tickets/demo` | Load about 25 held-out example tickets |
| GET | `/api/tickets/{id}` | One ticket |
| PATCH | `/api/tickets/{id}` | Change `team`, `priority`, `type`, `reply` or `status` (`routed` = accept, `resolved` = done) |
| POST | `/api/tickets/{id}/ai` | Ask the AI for a suggestion (the ticket still needs accepting) |
| DELETE | `/api/tickets/{id}` | Delete a ticket |
| GET | `/api/teams` | The 10 team names |
| POST | `/api/triage` | Triage one ticket without saving it |
| POST | `/api/triage/batch` | Triage up to 500 tickets without saving them |
| POST | `/api/agent` | Run the AI on any text |
| GET | `/api/metrics`, `/api/health` | Model results and service status |

## Data

About 12,000 English tickets from a public **synthetic** dataset (Tobias Bueck, *customer-support-tickets*, CC BY-NC 4.0). Its team labels are noisy, which limits how accurate any model can be. To use real data, export tickets from ServiceNow or Jira with the columns `subject, body, answer, type, queue, priority` and retrain.
