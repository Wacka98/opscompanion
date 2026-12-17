[← Back to the README](../README.md)

# Governance: multi-user isolation and cost control

## 👥 Multi-user and isolation

The app is built to show that several users can share it without any information passing between them. Each account has a random tenant ID, and every place that stores or shows user data is scoped by it.

<p align="center">
  <img src="05-signin.png" alt="Sign-in page" width="420"><br>
  <em>Sign-in: each account has its own memory and conversations.</em>
</p>

```mermaid
flowchart TD
    S(["Sign-in, or a restored session cookie"]) --> T["The account's tenant ID<br/>(a random GUID, never the user name)"]
    T --> CV["use_tenant: set for the request<br/>and copied into the worker thread"]
    CV --> M["Memory: Qdrant filter on tenant_id<br/>on every read and write"]
    CV --> C["Conversations: owner check<br/>on every thread operation"]
    CV --> B["Usage budgets:<br/>Redis counters per tenant"]
    CV --> TR["Traces: user.id = tenant ID,<br/>session.id = conversation"]
    CV -.-> X{"No tenant set?"}
    X -->|"memory or conversations"| R["TenantRequired is raised:<br/>never a fallback to all users"]
```

| What | Where | How it's kept apart | Tested in |
|---|---|---|---|
| Accounts | Postgres (`app_users`) | Argon2id password hashes and a random tenant ID per account. Five failed sign-ins lock a user ID for five minutes, counted the same way for IDs that don't exist, and an unknown ID is checked against a dummy hash, so neither the reply nor its timing shows which accounts exist | `test_accounts.py` |
| Long-term memory | Qdrant, one collection | Every point carries `tenant_id`, and every read and write filters on it (a tenant payload index). Without a tenant the store raises instead of searching everyone's memory | `test_tenant_isolation.py`, down to a full agent run in which neither user's memories reach the other's model input |
| Conversations | Postgres: LangGraph checkpointer and `app_threads` | One LangGraph thread per conversation, owned by one tenant. Every operation checks the owner, and "not found" and "not yours" give the same error | `test_threads.py` |
| Usage budgets | Redis | Counters keyed by tenant | `test_limits.py` |
| Staying signed in | Browser cookie, Redis allowlist | A token is restored only to its own tenant, only while it is on the allowlist, and only if the account is still enabled | `test_sessions.py` |
| Traces | Phoenix | `user.id` is the tenant ID (not the user name) and `session.id` the conversation. Phone numbers, emails and CPF are masked in every span before it leaves the app (`observability.MaskingSpanExporter`, `PII_MASK`), so Phoenix, an admin view of every tenant, never receives them; names are not masked | `test_threads.py`, `test_trace_masking.py` |
| User feedback | Postgres (`app_threads.turns`), Phoenix | A vote is stored with its turn under the conversation's owner check, and sent as an annotation on that turn's own span. The optional comment is free text, up to 500 characters, with phone numbers, emails and CPF masked | `test_feedback.py`, `test_threads.py` |
| Personal data vault | Postgres (`app_pii_vault`) | A user's own phone numbers and emails are replaced by tokens numbered per tenant (`[phone:1]`) before the conversation, memory, traces or the model see them; the values are kept encrypted (`PII_VAULT_KEY`) under the tenant, found again by a keyed hash, and turned back only on the owner's own screen. Another tenant's tokens resolve to nothing. CPF is never kept (`[id]`). Without a key, or with Postgres down, they are masked instead. Erasing: deleting a conversation erases the values no other conversation or memory of the tenant uses; "Erase my personal data" (sidebar) erases all of them. The value and its hash are wiped, the number is never reused, and other processes stop showing it within 60 s | `test_pii_vault.py`, down to the app's own `start_job` and the erase button; `test_threads.py` for deletion |
| Tool-result cache | Redis | Holds only data-tool results over the shared, read-only Olist database, which don't depend on who asked; memory tools are never cached | `test_tool_cache.py` |

<p align="center">
  <img src="06-isolation.png" alt="carol asks for the main category; her memory search finds nothing" width="700"><br>
  <em>Signed in as carol, who has saved nothing: her memory search finds nothing ([M1]), so the answer comes from the sales data. Facts other accounts saved are never searched.</em>
</p>

<p align="center">
  <img src="09-phoenix-app-trace.png" alt="Phoenix traces with the user column and guardrail spans"><br>
  <em>App traces in Phoenix: every span carries the account's tenant ID as the user, and the guardrails are spans of their own (validate_tool_input before each tool, verify_response after each answer).</em>
</p>

**Conversations.** Each conversation is one LangGraph thread in the Postgres checkpointer, so the full tool history (calls and results) carries over between turns, as in the eval. A turn runs from the conversation's last recorded checkpoint and is recorded only when it finishes, so a stopped or failed turn never becomes part of the conversation, and editing an earlier question forks from the turn before it. When the user switches conversation or signs out, the part not yet summarised is summarised in the background into that user's long-term memory. Closing the tab runs no code, so at the next sign-in (or session restore) the conversations that still have an unsummarised part and have been idle for 30 minutes are summarised the same way, oldest first, at most 3 at a time; each part is still summarised only once (`summarized_upto`).

**Staying signed in.** After sign-in the browser gets an HttpOnly cookie (`SameSite=Lax`, and `Secure` behind https) holding a signed token (JWT, HS256) with the tenant, the user ID, a random token ID and an 8-hour expiry (`SESSION_HOURS`). JavaScript on the page can't read it, and it never appears in a URL: the page swaps a single-use code, valid for 30 seconds, for the cookie. Redis keeps only the allowlist of token IDs and their tenants, so signing out deletes the entry and the old cookie stops working even if replayed. A reload restores the session only if the signature, expiry, allowlist entry and account all check out; if Redis is down, no session is restored and users sign in again. The secret (`SESSION_SECRET`) lives only in `.env`, and Postgres holds nothing about sessions.

**Eval check.** With memory requiring a tenant, the ten memory questions (q09, q10, q21, q24, q31, q36, q38, q41, q42, q43) were rerun twice per mode (`EVAL_LABEL=tenant`): 20/20 with thinking off and 20/20 with it on, the same as `fit`'s first two runs. The eval uses its own fixed tenant ID and its own collection.

**Not isolated:** Phoenix is an admin view (sign-in required) and shows every user's traces, and the command-line chat (`agent.py`) is a single local user with its own fixed tenant ID. The MCP server (`python -m opscompanion.mcp_server`) is outside the tenant scheme on purpose: it serves only the five read-only data tools over the shared Olist data, never memory, conversations or any account's data, so it needs no account. It makes no model calls, so it spends nothing from any budget, and its calls are not traced; over HTTP it listens on 127.0.0.1 only and needs `MCP_API_KEY`.


## 💰 Cost control

All accounts share one Groq organization, and Groq's limits apply per organization: on the free tier, `gpt-oss-20b` allows 30 requests and 8,000 tokens per minute, and 1,000 requests and 200,000 tokens per day (Groq's rate-limit page, 9 December 2026). Without limits per account, one user or one script could spend the day's budget for everyone. Redis does four jobs here, and for each one the behaviour when Redis is down was chosen deliberately:

| Job | Default | If Redis is down |
|---|---|---|
| Usage limits per account | 1 question per minute and 15 per day; 4,000 model tokens per minute and 30,000 per day | **Fail closed:** new questions are paused, so no model spend goes uncounted |
| Sign-in rate limits | 10 failures per user ID per 60 minutes and 20 per client IP per 15 minutes, on top of the Postgres lockout | **Fail open:** sign-in still works, and the Postgres lockout still applies |
| Staying signed in | 8-hour sessions, allowlisted in Redis | **Fail closed:** users sign in again |
| Tool-result cache | off (`TOOL_CACHE`) | **Fail open:** tools run as usual |

**A hung Redis doesn't slow every request.** A stopped Redis refuses connections, and every call fails in milliseconds. A hung one (paused, out of memory, network trouble) accepts connections but never answers, so each call would wait its full 2-second timeout: about 6 seconds for a sign-in. A circuit breaker in front of Redis (`limits.py`, the same breaker as the [model fallback](../README.md#-model-fallback-circuit-breaker)) therefore skips Redis for 30 seconds after a timeout or connection error (`REDIS_BREAKER_COOLDOWN`; 0 turns it off). During that time each call fails at once and gets the outcome in the table above. After the cooldown, a `PING` with a 0.5-second limit decides whether Redis is back. State changes are logged as `[breaker] redis: …`.

**How the usage limits work.** A question is admitted only if every counter for that account still has room. Admitting it counts it; a refused question isn't counted. Tokens are counted after each model call, from the usage the call reports, so one long question can take a token counter past its limit; the next question then waits. The background summaries (leaving a conversation, or at sign-in for one left by closing the tab) count toward the day's budget but not the minute's, so a summary nobody waits for can't make the next question wait. Windows are fixed: each calendar minute, and each day until 00:00 UTC. The defaults are deliberately tight for a demo: six accounts using their full 30,000 tokens a day fit inside the organization's 200,000, and two at the per-minute limit fill its 8,000. In one browser tab the chat input is disabled while an answer runs, so the per-minute question limit mainly guards against several tabs or scripts; the daily and token limits are the main cost control. All four are `.env` settings (`USAGE_QUESTIONS_PER_MINUTE`, `USAGE_QUESTIONS_PER_DAY`, `USAGE_TOKENS_PER_MINUTE`, `USAGE_TOKENS_PER_DAY`; 0 means no limit); restart the app after changing them.

<p align="center">
  <img src="07-limit.png" alt="A question refused by the per-minute token budget" width="800"><br>
  <em>A per-account token budget at work: after a large reorder answer, the next question waits until this minute's 4,000 tokens free up.</em>
</p>

```bash
docker compose exec redis redis-cli --scan --pattern 'oc:usage:*'                                   # current counters
docker compose exec redis sh -c "redis-cli --scan --pattern 'oc:usage:*' | xargs -r redis-cli del"  # reset them
```

**The cache saves time, not tokens.** With `TOOL_CACHE=1`, results of the five data tools are kept for an hour (`TOOL_CACHE_TTL_SECONDS`), keyed by the tool, its arguments and the database file's size and modification time, so a rebuilt database starts afresh. Only the default Olist database is cached, and errors never are. The model sees exactly the same result either way, so a hit saves the SQL query's time, not model tokens. Each hit appears in Phoenix as its own tool span (`cache.hit`, `cache.saved_ms`), and `uv run python -m opscompanion.tool_cache` prints hits, misses, hit rate and seconds saved. It is off by default until its hit rate in real use is known.

**The Ollama fallback spends the shared Groq budget.** When Ollama fails and the app falls back to Groq (`MODEL_FALLBACK`, see [How a question is answered](architecture.md#how-a-question-is-answered)), those calls count against the organization's Groq limits like any other Groq call. Each account's usage limits still apply, since tokens are counted after every model call whichever backend answers. A long Ollama outage during busy use can therefore spend a good part of the day's Groq tokens; set `MODEL_FALLBACK=0` to have questions fail instead.

**Cost per user and per conversation.** Phoenix prices each model call from its token counts with its built-in pricing table (`gpt-oss-20b` at $0.07 per million input tokens and $0.30 per million output; Groq lists $0.075 and $0.30). Since app traces carry `user.id` and `session.id`, the cost of each account and each conversation can be read in Phoenix. The free tier bills nothing, so the figure is what the same use would cost on Groq's paid tier; calls to Ollama have no price.

<p align="center">
  <img src="08-phoenix-sessions.png" alt="Phoenix Sessions view with user, tokens and cost per conversation"><br>
  <em>Phoenix Sessions: one row per conversation, with the account's tenant ID as the user, and tokens and cost per conversation.</em>
</p>
