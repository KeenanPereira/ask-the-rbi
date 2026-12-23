# RBI Compliance Q&A Desk

**For compliance teams at banks, NBFCs and fintechs.** When a colleague asks "how long must we keep recovery-call recordings?", someone on the team searches the regulator's site, opens several near-identical circulars and reads until they find the clause. This does that search: it gives a short answer with the exact circular cited, and says so when no circular covers the question.

**On 50 held-out questions it answered 30 of the 40 answerable ones correctly with the right circular cited, and refused all 10 that no circular covers.** That would save a team about 5.5 hours a week (an estimate, worked out below).

## Results

Measured on 22 and 23 Dec 2026 on a laptop CPU (Intel i7-1355U, no GPU), over 174 circulars (150 RBI, 24 SEBI). The answers come from **Phi-3 mini** (Microsoft, 3.8 billion parameters, 4-bit), running locally. The test is 50 held-out questions: 40 that a circular answers and 10 that none does.

| | Keyword search alone (baseline) | This tool |
|---|---|---|
| Right circular found or cited | 33 of 40 (top hit) | 35 of 40 cited |
| Right answer written out, right circular cited | none, a person reads the circular | **30 of 40 (75%)** |
| Refused when no circular covers it | never, it always returns something | **10 of 10** |
| Time per question | under a second | 27 s median, 51 s at the 95th percentile |
| Cost per question | about zero | under 1 paisa of electricity (estimate: 45 W at Rs 8 a unit) |

What the numbers say:

- **When it answers, it is right 5 times in 6.** It showed 36 answers and 30 were right. Of the other 6, one cited the wrong circular and five cited the right one but missed or garbled the fact. That is why every answer comes with the clause to check.
- **It missed 4 questions it should have answered.** On two of them Phi-3 wrote the correct "no, that is not allowed" and then marked it as "not found".
- **One wrong answer was dangerous.** Asked when an exemption ends, it quoted 30 September 2026. The cited circular exists to change that date to 31 August.
- **The small model is the weak link, not the search.** Search put the right circular first for 37 of the 40 questions, and the answer step got 30 right. A stronger model should close part of that gap, but I have not measured one.
- **Most refusals never reach the LLM.** 9 of the 10 stopped at the search score, in about 2 seconds.

Every question, the extracts shown and the model's raw reply are in [`results/answers.jsonl`](results/answers.jsonl), the scores in [`results/answers-score.json`](results/answers-score.json). How search alone performs (four modes, 71 other questions) is in [`docs/search.md`](docs/search.md).

## Business case (estimate)

Nobody has used this at work. The accuracy is measured. Everything else is an assumption, so change it to fit your team.

| Assumption | Value |
|---|---|
| Staff questions a week that a circular answers | 40 |
| Time to find and read the circular by hand | 15 minutes |
| Time to check the tool's answer against the cited clause | 3 minutes, on every question |
| Right answers (measured) | 75% |
| When the answer is wrong or missing | the 3 minutes are lost and the full 15 are still spent |

By hand: 40 x 15 minutes = 10 hours a week. With the tool: 40 x 3 minutes of checking, plus 10 questions x 15 minutes done by hand = 4.5 hours. **Saved: about 5.5 hours a week per team (estimate).** The volumes and minutes are my assumptions, not figures from a published source. The sum also assumes the checker spots every wrong answer.

## How it works

```mermaid
flowchart LR
  F[RBI feed, weekly] --> P[Parse and split] --> DB[(Postgres + pgvector)]
  Q[Question] --> S[Keyword + vector search] --> R[Rerank] --> G{Good enough match?}
  DB --> S
  G -- no --> X[Refuse]
  G -- yes --> L[LLM reads 3 short extracts] --> C{Does an extract back the answer?}
  C -- no --> X
  C -- yes --> A[Answer + circular number, date, link]
```

- **Search** merges keyword and meaning-based results, then a second model reorders them. If the question names one kind of bank, circulars for other kinds are dropped.
- **The LLM** gets three 80-word extracts and returns a short answer, or "not found".
- **Code writes the citation, not the LLM.** It looks for the extract that holds every number and at least half the words of the answer. If there is none, the answer is thrown away.
- **It refuses** for three reasons: weak search match, the model says "not found", or no extract backs the answer.
- **A weekly GitHub Action** fetches RBI notifications newer than the last one seen and records them in [`data/manifest.jsonl`](data/manifest.jsonl). Its first run, on 23 Dec 2026, added 12. The job loads them into a temporary database to prove they parse; `python -m asktherbi update` brings your own database up to date. SEBI is not updated weekly.
- **CI** replays the 50 saved replies through today's checks on every push and fails if the scores fall.

## Run it

Needs Python 3.11 or newer. No Docker needed.

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows. On Linux or macOS: source .venv/bin/activate
pip install -e ".[dev,local]"     # "local" adds Postgres + pgvector from pip

pytest
python -m asktherbi load          # the 6-circular sample, or the full set after `fetch`
python -m asktherbi gate          # re-score the saved answers, no LLM needed
```

Answering needs an LLM behind any OpenAI-compatible chat API. Set three variables, and swap providers by changing them:

```bash
export LLM_BASE_URL=http://127.0.0.1:8089/v1   # for example a llama.cpp server
export LLM_API_KEY=none
export LLM_MODEL=phi-3-mini

python -m asktherbi ask "who can monitor cassette swaps in ATMs"
uvicorn asktherbi.api:app         # POST /ask, GET /stats (speed and cost), GET /health
```

The full set and the full test:

```bash
python -m asktherbi fetch --rbi-count 150 --sebi-count 25   # about 200 polite requests, 7 minutes
python -m asktherbi load
python -m asktherbi answers       # 50 questions, about 20 minutes on a CPU. Resumes if stopped
python -m asktherbi update        # load RBI notifications newer than the manifest
```

`fetch` takes the newest circulars, so a later run gets a different set from the one measured here. `scripts/weekly-update.ps1` runs the update on a Windows PC.

## Limits

- **It can be wrong with a real citation.** The checks prove that the words and numbers of an answer appear in the cited extract, not that it reads the rule correctly (see the replaced date above).
- **Small model.** Phi-3 mini runs on a laptop with no key, and it is the main source of wrong answers. All answer figures here are limited by it.
- **Slow.** About half a minute per answer on this CPU, one question at a time.
- **Written by the builder.** Claude wrote the questions after reading the circulars, so they are easier than a stranger's. 50 questions is a small test.
- **Recent circulars only.** About five months. Master directions, older circulars, annexures and scanned PDFs are not loaded, so "no circular covers that" means "none in this collection".
- **CI does not re-run search or the LLM on the full set.** It replays saved replies, so it catches changes to the checks, not to search or the prompt.
- **No live demo.** The API runs locally.
- **Not legal advice.** A person should open the cited circular before acting on an answer.

## Sources and licences

| Source | What is used | Terms |
|---|---|---|
| Reserve Bank of India, [notifications feed](https://www.rbi.org.in/notifications_rss.xml) and pages | 150 notifications (HTML), plus new ones weekly | RBI's [copyright policy](https://www.rbi.org.in/Scripts/Disclaimer.aspx) allows accurate reproduction with RBI acknowledged as the source. |
| SEBI, [circulars list](https://www.sebi.gov.in/sebiweb/home/HomeAction.do?doListing=yes&sid=1&ssid=7&smid=0) | 24 circulars (PDF) | Copyright SEBI. I could not open SEBI's terms page, so only short excerpts are kept here, each with a link. |

The repository holds a six-circular sample, metadata and the short extracts used in the test, not a bulk copy. Requests go one at a time, 2 seconds apart. Not affiliated with or endorsed by RBI or SEBI.

Models: `bge-small-en-v1.5` (MIT), `ms-marco-MiniLM-L-6-v2` (Apache 2.0), Phi-3 mini (MIT). Libraries: psycopg 3, pgvector, fastembed, FastAPI, pypdf, httpx, Beautiful Soup, pytest, pgserver.

What was chosen, what was turned down and why: [`docs/decisions.md`](docs/decisions.md).

Built with Claude Code. Part of my builds: https://www.keenan-pereira.in/builds/
