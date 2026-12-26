[← Back to the README](../README.md)

# Architecture

## How the parts fit together

```mermaid
flowchart LR
    U([User]) --> UI["server.py + app.py + ui/<br/>Streamlit"]
    UI --> G["graph.py<br/>LangGraph<br/>agent_node ↔ tool_node"]
    CLI["agent.py<br/>CLI"] --> G

    subgraph CORE["opscompanion package"]
        G
        P["prompting/<br/>system prompt,<br/>context window"]
        L["llm/<br/>backend selector,<br/>rate limiter"]
        TL["tools/<br/>tools.py memory tools,<br/>data.py data tools"]
        MCPS["mcp_server.py<br/>data tools for MCP clients"]
        MS["memory/<br/>memory_store.py"]
        GR["guardrails/<br/>verify_response,<br/>contracts"]
        OB["telemetry/<br/>observability.py"]
        SET["settings.py<br/>switches"]
        TC["usage/tool_cache.py<br/>(TOOL_CACHE)"]
        ACC["auth/accounts.py<br/>sign-in"]
        SES["auth/sessions.py<br/>stay signed in"]
        TH["storage/threads.py<br/>conversations"]
        LIM["usage/limits.py<br/>usage and sign-in limits"]
    end

    subgraph CFG["config and templates"]
        TPL["templates/system_prompt.j2"]
        REG["config/tool_registry.yaml"]
        RULES["config/guardrail_rules.yaml"]
    end

    subgraph EXT["services"]
        OL[("Ollama<br/>self-hosted")]
        GQ[("Groq API")]
        DB[("SQLite<br/>data/olist.db")]
        QD[("Qdrant<br/>memory")]
        PX[("Phoenix<br/>traces")]
        PG[("Postgres<br/>accounts, conversations")]
        RD[("Redis<br/>limits, sessions, cache")]
    end

    G --> P
    G --> L
    G --> TC
    TC --> TL
    TC -.-> RD
    G --> GR
    G -.-> OB
    SET -.-> G
    TL --> DB
    TL --> MS
    MS --> QD
    L --> OL
    L -. fallback .-> GQ
    OB --> PX
    TPL --> P
    REG --> P
    RULES --> P
    RULES --> GR
    UI --> ACC
    UI --> SES
    UI --> TH
    UI --> LIM
    ACC --> PG
    TH --> PG
    G -. checkpoints .-> PG
    SES --> RD
    LIM --> RD
    REG -. tool order .-> G
    MCPC(["MCP client<br/>stdio, or HTTP + key"]) --> MCPS
    MCPS --> TL
```

## How a question is answered

(one user turn; guardrails are shaded, and the repair retry happens at most once per turn)

```mermaid
flowchart TD
    Q(["User message"]) --> IN{"New request about the business?<br/>(topic word, not a context statement)"}
    IN -->|"yes: graph searches memory first"| AM["Automatic search_memory call<br/>(memory-first)"]
    IN -->|"no: the model decides what to call"| CTX

    subgraph TOOLS["tool_node: runs every tool call"]
        TN["🛡️ Input guardrail: validate_tool_input<br/>coerces each argument to its type"] --> RUN["Run the tool<br/>(read-only SQL or memory)"]
        RUN --> TAG["Result truncated if long,<br/>tagged T# (data) or M# (memory)"]
    end

    AM -->|"runs as a tool call"| TN
    TAG -->|"results go back to the model"| CTX

    CTX["Build the model input, every time:<br/>system prompt + digest of older turns' arguments<br/>+ last 3 turns in full (incl. this turn's tool results),<br/>older results and answers shortened<br/>+ relevant memories as background"] --> LLM["agent_node: model call"]
    LLM --> TC{"Did the model ask<br/>for tools?"}
    TC -->|"yes: tool calls"| TN
    TC -->|"no: it answered"| V["🛡️ Output guardrail: verify_response<br/>citations valid, save claims, tool contracts"]
    V --> BR{"Contract broken<br/>and no retry yet this turn?"}
    BR -->|"yes"| RP["Repair note sent to the model<br/>(one retry per turn)"]
    RP -->|"model answers again,<br/>or asks for tools"| LLM
    BR -->|"no"| A(["Final answer with T# citations<br/>anything still broken is logged, span ERROR"])

    classDef guard fill:#fff4e5,stroke:#e8a33d,color:#222
    class TN,V,BR,RP guard
```

The model is called in a loop: each call either asks for tools, which run and feed their results into the next call, or gives an answer. Every call gets the full input, rebuilt each time. The guardrails sit at two points in that loop:

- **Before a tool runs** (`guardrails/guardrails.py`, `validate_tool_input`, a decorator on every tool): each argument is coerced to the type the tool declares, for example a category given as the number `4471` becomes the text `"4471"`. It never raises; a value it can't coerce is passed on unchanged.
- **After the model answers** (`verify_response`, called from `agent_node` in `graph.py`): code first puts supplier ranking tables right (`guardrails/ranking_tables.py`, `RANKING_TABLE_FIX`): one that lists a seller or figure the ranking didn't return is filled in from the tool result, without a model call. Then the answer is checked against the tool calls made this turn. Invalid `[T#]`/`[M#]` citations and uncited data results are logged. The contracts in `config/guardrail_rules.yaml` decide what gets repaired: reorder advice needs `suggest_reorder`, a named seller ID must reach a tool (`ID_PASSTHROUGH`), an answer built on tool results must cite one (`CITATION_REPAIR`), and a claimed or requested save needs `save_memory` (`SAVE_REPAIR`). A broken contract sends the model back once with the contract's repair note; whatever is still broken after that is logged and its span marked ERROR.
- **Inside the tools**, category names are matched loosely and an unknown one returns close suggestions instead of an empty result.
- **Content filter** (`guardrails/content_filter.py`, `CONTENT_FILTER` and `CONTENT_FILTER_BLOCK` on). Four checkpoints: the user's new message (before memory-first or any model call), the free text inside each data tool result (strings of four or more words; IDs, categories and cities are data), the fact passed to `save_memory`, and the final answer. Each runs patterns first (instruction overrides in English and Portuguese, "developer mode", requests for the system prompt, and, inside data only, text telling the assistant to call a tool; for answers, any 10-word run copied from the system prompt). Text the patterns don't flag goes to a safety model with a written policy for its stage (`gpt-oss-safeguard-20b` on Groq; on Ollama the agent's own model unless `CONTENT_FILTER_OLLAMA_MODEL` is set, so the GPU never swaps models), which answers in JSON. Memory search results are checked by patterns only, since their facts were checked when saved. Every check is a `content_safety` span (`safety.stage`, `safety.flagged`, `safety.source`, `safety.category`, `safety.blocked`, `safety.model_ms`), marked ERROR when it flags an attack, and each attack also gets a `content_safety` annotation in Phoenix (label `attack`, from code or LLM), sent a few seconds later in the background. With `CONTENT_FILTER_BLOCK` on, a flagged message ends the turn with a fixed refusal; in a flagged data tool result each free-text string becomes `[text removed]` and the rows stay, so the answer can still use and cite them (a flagged memory search result is withheld whole); a flagged save isn't made and a flagged answer is replaced; with it off, the filter only records and annotates. A failed or unreadable model check lets the text through and is recorded as `safety.source = error`. The classifier's tokens are not counted against the user's budgets.
- **Runtime checks, log only** (`guardrails/runtime_checks.py`). Each data tool result, as the model sees it, is checked against its output contract: a `tool_output_contract` span with `contract.ok` and `contract.violations`, marked ERROR if the contract is broken. Each final answer gets a `numeric_grounding` span listing the numbers found in no tool result, tool argument or the question (`grounding.ok`, `grounding.ungrounded`; filter on `grounding.ok == false` in Phoenix). Neither check changes what the model sees or blocks an answer. Numbers are compared as values, so rounding (64 for 64.3), thousands separators, `k` and a typographic minus are understood, and whole numbers up to 20 (ranks, "top 10") are not checked. Replayed over the stored `fit` sweep, it flags 35 of 1,070 answers, and 4 of the 6 numeric slips the judge confirmed; it is a review flag, since a correct share or sum the model worked out is flagged too (`tests/test_grounding.py` pins both numbers).

Two separate limits keep a turn bounded:

- **One repair retry per turn.** Only the output guardrail's repair counts here; if several contracts are broken, their repair notes go into that one retry together.
- **A step limit per turn** (`RECURSION_LIMIT`, 15 by default, in `graph.py`). Every run of `agent_node` (one model call) and every run of `tool_node` (one round of tool calls) is a step, so after the memory-first search a turn has room for about six rounds of tools before its answer. These are not retries: the model chooses each call. A turn that reaches the limit ends with `GraphRecursionError` and no answer.
- Each model call also has a hard timeout (`LLM_CALL_HARD_TIMEOUT`, 180 s). All model calls share four threads, and a call that timed out keeps its thread until its HTTP client gives up too, so every Ollama and Groq client has a timeout that ends with the caller's wait (`_ollama_http` and `_groq_timeout` in `graph.py`); an Ollama machine that can't be reached is given up after 10 s.
- **Ollama → Groq fallback** (`MODEL_FALLBACK`, on by default; `llm/circuit_breaker.py`). When the app chose Ollama at startup in `auto` mode and a Groq key is set, a model call that fails on Ollama (timeout, connection error or HTTP 5xx) is re-run on Groq at once, so the question still gets an answer. Two failures in a row (`BREAKER_FAILURES`), or one while the host doesn't accept connections, open the breaker: every call then goes straight to Groq for 120 s (`BREAKER_COOLDOWN`). After that, one call checks Ollama's model list (3 s, `BREAKER_PROBE_TIMEOUT`); if it answers, calls go back to Ollama and the next failure opens the breaker again. State changes are logged, and each model call made with the fallback available has a `model.backend` span with `llm.backend`, `llm.fallback` and `breaker.state`. An explicit `OPSCOMPANION_BACKEND=ollama` or `groq` never falls back, and the eval scripts set `MODEL_FALLBACK=0`, so a sweep never mixes models. Fallback calls spend the shared Groq budget (see [Cost control](governance.md#-cost-control)).
- **Tool results are capped** at 2,500 characters before the model sees them (`TOOL_RESULT_FIT`), so a top-10 result fits whole. A longer result is cut at a whole row, with a note to use the rows shown rather than call the tool again (see [Findings](evaluation.md#findings)).

## Context management

The conversation is stored whole (Postgres checkpointer), but the model never sees it whole. `agent_node` rebuilds the input for every model call from the stored messages, in this order; none of these steps changes what is stored.

```mermaid
flowchart LR
    DB[("Stored conversation<br/>(Postgres, whole)")] --> W["Window<br/>last 3 turns in full<br/>+ older turns that state a preference"]
    W -->|"dropped turns"| D["Digest<br/>latest category, seller_id,<br/>state, days_lookback"]
    W --> S["Old-result stubs<br/>(off)"]
    S --> P["Pruning<br/>older results → 300 chars<br/>older answers → 400 chars"]
    D --> SP["System prompt + digest"]
    Q["Latest question"] --> M["Memory search<br/>≤3 hits, score ≥0.3, 200 chars each"]
    SP --> IN(["Model input"])
    P --> IN
    M --> IN
```

1. **Window** (`prepare_context` in `prompting/context.py`). The messages are split into turns, each starting at a user message. The last three turns (`WINDOW_TURNS`) go in full, tool calls and results included. An older turn is kept only if its question states a preference or a fact about the user ("from now on", "I prefer", "our main category…", "we mostly sell…": the `IMPORTANT` pattern), and then only as its question and final answer. Every other older turn is dropped.
2. **Digest** (`build_digest`). From the dropped turns, the latest value of each key tool argument (`category`, `seller_id`, `state`, `days_lookback`) is added to the end of the system prompt as "Established context from earlier in this conversation". It lists arguments, not results, so the model has to run the tool again for figures. It is built without a model call, so the same history always gives the same digest.
3. **Old-result stubs** (`stub_earlier_results`, `OLD_RESULT_STUBS`, off; rejected in the `stubs` sweep, see [Evaluation](evaluation.md)). Data results from before the latest question become a one-line stub naming the tool and its arguments.
4. **Pruning** (`_prune_stale_history` in `graph.py`, always on). Of what is left, only the last two tool results and the last two answers stay whole. Older tool results are cut to 300 characters and older answers to 400, each with a note that it was shortened; an older answer's tool calls are kept.
5. **Tool result cap** (`_truncate_tool_content`, `TOOL_RESULT_FIT`). Applied when a tool runs, so it holds for every later call too: a result over 2,500 characters is cut at a whole row and still parses up to its note.
6. **Memories** (`_retrieve_and_format_memories`). The latest question is searched in long-term memory: at most three memories (`MAX_MEMORIES_INJECTED`) scoring at least 0.3 (`MEMORY_MIN_SCORE`), each cut to 200 characters. They go in as a second system message labelled as background to check with a tool, or, with `MEMORY_AS_NOTES` (off), attached to the user's message as unverified notes. This is separate from memory-first, where the graph itself calls `search_memory` as a tool and its result is an ordinary `M#` tool result.

Across conversations, context is carried by long-term memory. The agent saves a decision or fact itself when that is all a message says. One mentioned next to a question ("We'll hold off on garden tools until March. What else is at risk?") is picked up when the user leaves the conversation (`memory/session_summary.py`, called from `close_session`):

1. Code lists the sentences in which the user states something, and marks the ones already saved. What a sentence points at ("the second one") is worked out from the answer before it and written behind it as an ID, category or state; where that isn't certain, the sentence is left out.
2. A tool-free model call picks the ones worth keeping, by number, or replies `NONE`. It sees only those sentences, so no text from an answer or a tool result can become a memory. A conversation of questions only needs no call.
3. The user's own sentence is saved, after the same masking and content check as any other save. It is dated when the conversation was last used, so a late one can't undo a setting changed since.

This runs in the background (`threads.summarize_in_background`); conversations left by closing the tab are handled at the next sign-in, see [Limitations](limitations.md).

What bounds the input is the number of turns and characters, not a token count. The Ollama context is `OLLAMA_NUM_CTX` (16,384); with the window on, the largest call measured was 5,185 tokens ([Limitations](limitations.md)), but a few unusually long turns could still overflow it, and Ollama then drops the oldest tokens silently. On 15-turn threads the window cut input from 227,314 to 153,256 tokens per run (−33%) and removed every failed turn ([Findings](evaluation.md#findings)). The parts that change per question (digest, memories, tool results) are not in the prompt snapshot.

## Where the code lives

```
opscompanion/        the package. At the top: graph.py (the agent), mcp_server.py (data tools for
                     MCP clients), settings.py (switches) and paths.py
  actions/           reorder requests, approvals and draft orders
  auth/              accounts, sign-in sessions, teams and roles
  memory/            long-term memory, keys for saved settings, conversation summaries
  storage/           the Olist database, conversations, personal data vault and audit log
  usage/             usage limits and the tool-result cache (Redis)
  telemetry/         Phoenix traces and user feedback
  llm/               backend choice, circuit breaker and rate limiting
  prompting/         system prompt and context window
  guardrails/        response checks, tool contracts, safety checks and the content filter
  tools/             tool definitions and registry
server.py            app entry point: app.py plus the session-cookie routes
app.py, ui/          the Streamlit app
agent.py             command-line chat (one local user; questions and answers only between turns)
config/              tool registry and tool contracts (YAML)
templates/           what is rendered into the prompt (system_prompt.j2)
eval/                evaluation scripts to run, results/ and sql.py (DuckDB queries over every sweep)
  questions/         question sets, red-team probes and ground truth
  support/           helpers the eval scripts share
  logs/              console output of past runs (not in git)
tests/               pytest suite
scripts/             database setup and manual smoke scripts that call the live agent
docs/                screenshots and the detailed pages linked from the README
```

- **`config/`** holds settings the code reads: the tool registry and the tool contracts. The contracts feed both the system prompt (as rule 3a, 3b, …) and the guardrail check, so an instruction and its enforcement can't drift apart. Point `GUARDRAIL_RULES` at a different file to use other rules.
- **`opscompanion/settings.py`** is the one list of behaviour switches and their defaults (see [Switches](evaluation.md#switches)). Each is read through `enabled()`, so it can be overridden with an environment variable of the same name.
- **`opscompanion/paths.py`** resolves `config/`, `templates/` and `data/` from the repository root, so nothing depends on the working directory.
- **`tools/`** keeps each tool's own description (its docstring), which becomes the schema sent to the model. The five data tools live in one module, `tools/data.py` (with the shared seller query and category matching), and need only the database: importing them loads neither Qdrant nor the embedding model. `mcp_server.py` serves them to MCP clients (stdio, or HTTP on 127.0.0.1 behind a Bearer key) with the agent's own schemas. The memory tools stay in `tools/tools.py` next to `_memory_store`, which the eval and red-team scripts swap for their own collection; `tools.py` also re-exports the data tools, and `graph.TOOLS` is built from the registry (`config/tool_registry.yaml`).

## Tool consistency

The two seller tools share one per-order query, so their figures for the same seller always agree (checked by `tests/test_tool_consistency.py`). Tools that take a category accept small variations in the name (case, underscores, spaces) and suggest close matches when a name doesn't exist.

**Tool output contracts** (`tools/contracts.py`). Each data tool's rows have a strict pydantic model: the exact columns and their types, the fixed values of risk level, quality tier and confidence, and which fields may be null and why. For example, `avg_review_score` is null only when none of the seller's orders was reviewed, and then the tier is `UNRATED`; `category` is null only in `check_stock_risk`, for products with no category name. An added or renamed column, or a number sent as text, breaks the contract. A tool with no rows replies exactly `{"result": …}` (plus `did_you_mean` for an unknown category), and a tool that fails reaches the model as `{"error": …}`. `check_output(tool, text)` lists the problems in a result without changing it; the app runs it on every data tool result (see the runtime checks under [How a question is answered](#how-a-question-is-answered)). `tests/test_tool_contracts.py` checks every tool on a small test database that the tests build (`tests/olist_fixture.py`), with the awkward rows real data has: a seller with no reviews, an order never delivered, a delivered order with no delivery date, a product with no category, a category with no sales and an order reviewed twice. A result cut for the context budget must still parse up to its truncation note. The contract, consistency and category tests run on the test database in CI, and on `data/olist.db` as well when it exists.

**What the model is told is snapshotted** (`tests/test_model_input_snapshot.py`). The tool schema the model receives is generated by LangChain from each tool's name, docstring and argument types, and the system prompt is rendered from `templates/system_prompt.j2`, the contracts and the tool registry, so a change to either is easy to miss in a diff. Both are saved in `tests/snapshots/` (`tool_schema.json`, `system_prompt.txt`), built with the shipped switch defaults, and a test fails with a diff when they no longer match, including after a library upgrade that changes the generated schema. Both backends are checked to receive the same schema. A mismatch is a model-facing change: run a sweep, then update the snapshot in the same commit (see [Run the tests](setup.md)). Parts that change per question (memories, the context digest, tool results) are not snapshotted.

## Features in detail

- **Tool-calling ReAct agent** built with LangGraph, using five business tools plus long-term memory.
- **Citation tags and guardrails.** Deterministic checks for missing or invalid citations, false "I saved that" claims, and tool inputs.
- **Contracts with automatic repair.** Rules such as "reorder advice requires `suggest_reorder`", "a seller ID named in the question must reach a tool call" and "an answer built on tool results must cite them" live in `config/guardrail_rules.yaml`. When an answer breaks one, the agent is sent back once to fix it. In evaluation this removed all unbacked reorder advice (6 of 570 answers → 0) and all dropped seller IDs (23 calls → 0 of 290), and restored missing citation tags.
- **Saves are checked, not just claimed.** If an answer says it saved or will remember something ("I'll record that"), or the user asked it to remember something, and `save_memory` wasn't called, the agent is sent back once to save it.
- **Memory-first by construction.** For in-scope questions the graph calls `search_memory` itself before the model runs, so the check can't be skipped.
- **Context statements are saved, not acted on.** When the user only states context ("Our main category is beleza_saude"), the agent acknowledges it and saves it to memory instead of running data tools. In evaluation, data-tool calls on such statements fell from 15 of 40 to 0, and saves rose from 0 to 35. If it acknowledges the statement without calling `save_memory`, it's asked once more: this goes by what was called, not by what the answer claims.
- **Newest facts win.** Memory search lists saved facts newest first, with the time each was saved, and the prompt says a newer fact replaces an older one. When a user changes a fact ("our main category is now moveis_decoracao") and comes back in a new conversation, the agent uses the new one. Memory search also looks up each "my/our …" phrase in the question on its own ("my team's region"), so a fact about the user is found however it was worded when saved.
- **Rolling context window.** Long conversations keep the last three turns in full, older turns that state a preference or a fact about the user (question and answer only), and a digest of the arguments used earlier (see [Context management](#context-management)). On 15-turn threads this cut input tokens by a third and removed every failed turn (see [Evaluation](evaluation.md)).
- **Tool registry.** `config/tool_registry.yaml` records each tool's kind (data or memory) and its one-line prompt description; tests check it matches the tools the agent actually binds.
- **Live progress.** Each tool call appears as it starts and finishes, with a timer and rotating tips.
- **Stop and Edit.** Cancel a running answer, or edit an earlier question and rerun from that point.
- **Data tab.** Browse the raw tables the tools query, with paging, sorting and CSV download.
- **Multi-user, with nothing shared between accounts.** Users sign in with a user ID and password, and each account gets a random tenant ID that scopes everything it touches: long-term memory, stored conversations, usage budgets, its session and its traces. Passwords are stored only as Argon2 hashes, and repeated failed sign-ins lock that user ID for a few minutes with a visible countdown. Isolation is tested down to a full agent run (see [Multi-user and isolation](governance.md#-multi-user-and-isolation)).
- **Conversations kept per user.** Each conversation is stored in Postgres with its full tool history, so the agent sees earlier tool results on later turns, and the sidebar lists past conversations to reopen, rename or delete. A stopped or failed turn never becomes part of the conversation. When the user leaves a conversation, decisions and facts they mentioned along the way go into their long-term memory, in their own words.
- **Stay signed in.** A signed session token in an HttpOnly cookie keeps the user signed in across reloads and tabs for 8 hours; signing out revokes it on the server.
- **Cost control.** Per-account limits on questions and model tokens per minute and per day, sign-in rate limits, and an optional tool-result cache, all in Redis, with cost per user and per conversation visible in Phoenix (see [Cost control](governance.md#-cost-control)).
- **Memory-aware suggestions.** Follow-up chips come from long-term memory (Qdrant) first, then from the tools just used.
- **Tool trace.** Expand any answer to see the exact arguments and raw results of every tool call.
- **Thinking mode.** Toggle higher reasoning effort.
- **Dual backend with auto-failover.** Self-hosted Ollama when reachable, otherwise Groq.
- **Observability.** Arize Phoenix tracing via OpenTelemetry. Every request is a trace, with the token counts of each model call and the latency of each step. In evaluation, each question run is its own trace with a pass/fail annotation, every metric is attached to its span, and each sweep records the code commit, data fingerprint and models it ran against. In the app, every trace carries the account's tenant ID as `user.id` and the conversation as `session.id`, so Phoenix groups a conversation's traces and shows tokens and cost per user. Each app turn runs inside one `chat.turn` span, and a thumbs up or down on the answer becomes a `user_feedback` annotation on it (label `up`, `down` or `withdrawn`; score 1 or 0; a thumbs-down comment as the explanation), sent over Phoenix's REST API and kept with the turn in Postgres, so a Phoenix outage loses nothing. Phoenix filter: `annotations['user_feedback'].label == 'down'`.
- **Evaluation harness.** Repeated-run sweeps with deterministic trajectory metrics, an LLM judge, and on/off switches for A/B testing each change (see [Evaluation](evaluation.md)).
