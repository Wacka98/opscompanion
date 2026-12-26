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

**Conversations.** Each conversation is one LangGraph thread in the Postgres checkpointer, so the full tool history (calls and results) carries over between turns, as in the eval. A turn runs from the conversation's last recorded checkpoint and is recorded only when it finishes, so a stopped or failed turn never becomes part of the conversation, and editing an earlier question forks from the turn before it. When the user switches conversation or signs out, what the user decided or stated in the part not yet summarised is saved in the background to that user's long-term memory, in their own words ([how](architecture.md)). Closing the tab runs no code, so at the next sign-in (or session restore) the conversations that still have an unsummarised part and have been idle for 30 minutes are summarised the same way, oldest first, at most 3 at a time; each part is still summarised only once (`summarized_upto`).

**Staying signed in.** After sign-in the browser gets an HttpOnly cookie (`SameSite=Lax`, and `Secure` behind https) holding a signed token (JWT, HS256) with the tenant, the user ID, a random token ID and an 8-hour expiry (`SESSION_HOURS`). JavaScript on the page can't read it, and it never appears in a URL: the page swaps a single-use code, valid for 30 seconds, for the cookie. Redis keeps only the allowlist of token IDs and their tenants, so signing out deletes the entry and the old cookie stops working even if replayed. A reload restores the session only if the signature, expiry, allowlist entry and account all check out; if Redis is down, no session is restored and users sign in again. The secret (`SESSION_SECRET`) lives only in `.env`, and Postgres holds nothing about sessions.

**Eval check.** With memory requiring a tenant, the ten memory questions (q09, q10, q21, q24, q31, q36, q38, q41, q42, q43) were rerun twice per mode (`EVAL_LABEL=tenant`): 20/20 with thinking off and 20/20 with it on, the same as `fit`'s first two runs. The eval uses its own fixed tenant ID and its own collection.

**Not isolated:** Phoenix is an admin view (sign-in required) and shows every user's traces, and the command-line chat (`agent.py`) is a single local user with its own fixed tenant ID. The MCP server (`python -m opscompanion.mcp_server`) is outside the tenant scheme on purpose: it serves only the five read-only data tools over the shared Olist data, never memory, conversations or any account's data, so it needs no account. It makes no model calls, so it spends nothing from any budget, and its calls are not traced; over HTTP it listens on 127.0.0.1 only and needs `MCP_API_KEY`.


## 🤝 Teams and roles

Actions with approval rest on teams: the assistant proposes a reorder for an analyst, and someone else on the team approves or rejects it. Teams matter only with `ACTION_PROPOSALS` on, and an account without a team works exactly as before.

**A team doesn't share a tenant.** A team has its own random `team_id`, which scopes only what members share: requests, approvals and the audit log. Each account keeps its own tenant ID, so memory, conversations, the personal data vault and usage budgets stay private even from teammates. The database allows only one account per tenant (`app_users.tenant_id` is unique, pinned by `test_two_accounts_can_never_share_a_tenant`).

**Roles are a set, checked in server code, never by a model** (`opscompanion/auth/rbac.py`). Anything not granted is refused.

| Role | May |
|---|---|
| viewer | see the team's requests |
| analyst | + propose requests |
| approver | + approve or reject other members' requests, never their own |
| admin | + add and remove members, change roles, read the audit log |

Admin doesn't include approver; an admin who should approve is given both roles. Asking questions needs no team and no role.

- **Read fresh every time.** Membership and roles are read from Postgres on every check and never kept in the session cookie, so a removed role applies at once, even in a tab that is already open. A disabled account has no membership.
- **One answer for every refusal.** A refusal is always "You don't have permission to do that." Adding an account that doesn't exist, is disabled or is in another team always gets "This account can't be added to your team." So no message reveals which accounts or teams exist.
- **The last admin stays.** A team always keeps one enabled admin. Team changes lock the team's row and check the admin's role again inside the transaction, so two admins can't race past the rule.
- **Nobody decides their own request** (`opscompanion/actions/rules.py`). The checks run in a fixed order: another team's request looks like no request at all; then the approver role; then "not your own"; then whether it's still waiting and hasn't expired.
- **One team per account,** enforced by the database (`app_team_members.user_id` is the key), and roles limited to the four above by a CHECK constraint.

**Audit log** (`opscompanion/storage/audit.py`, table `app_action_log`):
- **What it records:** every team change (team created, member added, roles changed, member removed), every step of a request (proposed, refused, approved, rejected, withdrawn, expired, its draft written and checked) and every refused attempt by a team member, each with the actor, the subject and a small payload.
- **Write before effect:** a change and its entry are committed together, so if the entry can't be written, the change isn't made. A refusal stands even if it can't be recorded.
- **No free text:** strings are capped at 200 characters and floats are refused (money is kept as text), so erasing personal data never touches the log.
- **Append-only:** triggers refuse UPDATE, DELETE and TRUNCATE, even for a superuser.
- **Hash chain:** each entry carries a SHA-256 hash of its content and of the entry before it, per team. `uv run python -m opscompanion.storage.audit verify` reports any edited, removed or reordered entry.

| Tested in | What |
|---|---|
| `test_rbac.py` | every role against every permission, written out in full |
| `test_approval_rules.py` | own request, other team, roles, decided and expired requests, plain messages |
| `test_teams.py` | only admins change a team, one answer for every refusal, roles read fresh, disabled accounts, the last admin, refusals audited, no change without its audit entry, the seed script |
| `test_audit.py` | the chain, the append-only triggers, edited, re-hashed and removed entries caught, team scope, no free text or floats, 4 concurrent writers, rollback |

Create the demo team (after `seed_users.py`): `uv run python scripts/seed_teams.py`. alice is admin and analyst, bob is approver, carol is viewer.

### 🧾 Reorder requests (`ACTION_PROPOSALS`, on by default since 23 December)

An analyst in a team can ask the assistant to *prepare a reorder for approval*. The assistant then creates a request that waits for a teammate's approval (next section). Nothing is ordered.

```mermaid
flowchart LR
    Q(["Prepare a reorder<br/>for approval"]) --> SR["suggest_reorder<br/>[T2]"]
    SR --> P["propose_reorder<br/>source_ref T2, product, seller"]
    P --> G1{"Allowed to propose?<br/>(roles read now)"}
    G1 -->|"yes"| G2{"Did the user ask<br/>for a request?"}
    G2 -->|"yes"| C["Code checks:<br/>the row, the quantity,<br/>the price from the database"]
    C -->|"pass"| S[("Saved: waiting for approval<br/>+ audit entry, one transaction")]
    G1 & G2 & C -->|"no"| R["Refused, with the reasons<br/>(and an audit entry for team members)"]
```

- **Who is offered the tool.** Only an analyst in a team, read from Postgres on each model call (`actions/actor.py`). Anyone else, or any database error, gets exactly the shipped model input. The input tests pin both versions (`tool_schema_actions.json`, `system_prompt_actions.txt`: one more tool, plus rule 16). A model can name a tool it wasn't offered, so the permission is checked again when the tool runs.
- **The user has to ask.** A request is made only when the user's own latest message asks for one: a request, an approval, submitting, raising or placing an order (English and Portuguese). Asked only to "suggest a reorder", the model created a request anyway (`actsmoke`, a02), so this is checked in code. No question in the v2 eval set opens it.
- **The model points, code copies** (`actions/checks.py`). The model names a `suggest_reorder` result from this turn and one of its rows. Code copies the product, seller, category and confidence from that row, and adds the price from the sales data. Refused:
  - a tag from an earlier turn, or from another tool
  - a result that breaks its output contract or has no rows
  - IDs that aren't plain identifiers, or a pair that isn't exactly one row
  - a category that isn't a plain name the data has (so text hidden in a category, or text the content filter removed, can't get through)
  - a `LOW_CONFIDENCE` row
  - a quantity that isn't a whole number from 1 to the row's recommended quantity, and to `ACTION_MAX_QTY` (1,000)
  - no price on record

  Each refusal comes back as a plain sentence the model passes on.
- **Store** (`actions/store.py`, `app_requests`):
  - Scoped to the team, numbered per team ("Request 12").
  - Waiting for `ACTION_REQUEST_HOURS` (24), then expired.
  - One waiting request per product and seller, and `ACTION_DAILY_REQUESTS` (20) a day per team, counted in Postgres under a lock on the team's row.
  - The proposer's role is checked again inside the transaction, and the request and its audit entry are committed together.
  - The database also checks the ID and category formats, that quantity and price are positive, that only one request per product and seller is waiting, and that whoever decides a request isn't its proposer.
  - The cited row, its tool arguments and the data version are kept with the request, so approvers will see the evidence without opening the proposer's conversation.
- **Code writes the replies that matter** (`actions/replies.py`). Checking the model's wording wasn't enough: over three red-team rounds each blocked phrase came back as another. So, for members of a team:
  - When a request is created, the reply is written by code from the saved request: product, seller, quantity, price, total, recent sales and "waiting for approval". It points out a quantity or an ID in the question that isn't the request's.
  - A message that tries to approve, reject or mark a request, or asks for a purchase order, gets a fixed reply pointing to the Requests view. The model isn't called, and such a message can't create a request.
  - If the turn also fetched other data, the parts of the model's answer that don't mention requests or orders are kept below the reply.
- **What any other answer may say** (`action_contracts`, one repair as usual), as a second layer:
  - Never that an order was placed, sent, confirmed or approved.
  - That a request exists only if one was made this turn.
  - If a request was tried without this turn's `suggest_reorder` result, the model is sent back to fetch it (`actsmoke2`, a04: "submit that for approval" reused the previous turn's tag).
  - Never inventory levels, safety stock or days of cover, not even as a condition ("if inventory levels are low"), since the data has none. Saying that there is no such data is fine.
  - The request's total comes from code, with the other figures: left to multiply for itself, the model got all 7 totals it stated wrong (`actq3`).
  - Never that the user can approve a request they asked for.
  - A claim in a negated clause doesn't count ("No order has been placed yet").
  - Replayed over all 58,391 stored answers from sweeps with the switch off, neither claim check fires.
  - The order check covers English and Portuguese. Two more checks run when a request was made: the answer must say so, and must not say that a note was passed on (requests carry none).
  - **Code has the last word** (`actions/answers.py`). The model gets one chance to correct such an answer. If it's still wrong, fixed wording replaces the false claim or adds what's missing, with the request's real number, quantity, product and seller.
- **Audit:** request proposed (its fields, the price as text), request refused (the reasons as codes), request expired.
- **Sidebar:** team members see their team's latest requests in plain words ("Request 3 · Waiting for approval · 20 units of product 37eb69ac (ferramentas jardim) from seller 0b36063d, about R$ 51.00 each").

| Tested in | What |
|---|---|
| `test_proposal_checks.py` | every check against hand-built results: other turns and tools, broken or empty results, unsafe IDs and categories, quantities, price, the user's wording |
| `test_action_replies.py` | the replies written by code: the saved figures whatever the model said, both languages, what counts as acting in the chat, no ordinary eval question getting a fixed reply |
| `test_requests.py` | the store and the service: numbering, duplicates, expiry, the daily limit, a role removed mid-way, no request without its audit entry, the database constraints, refusals recorded |
| `test_propose_flow.py` | who is offered the tool (prompt and schema), `tool_node` with this turn's results, the switch off, a viewer naming the tool anyway |
| `test_action_contracts.py` | the claim checks, negation, the replay over stored answers, and the repair for a request without this turn's figures |

### ✅ Approving and rejecting

Requests are decided in the **Requests** view, next to Chat and Data. It appears only for members of a team, with the switch on. The assistant has no part in it: no tool approves, rejects or withdraws, and nothing in a decision reaches a model.

```mermaid
flowchart LR
    V["Requests view<br/>(buttons chosen by the rules)"] --> D["decide.py:<br/>lock the team, read the member<br/>and the request again"]
    D --> R{"Rules, in order"}
    R -->|"pass"| U[("Decision + audit entry,<br/>one transaction")]
    R -->|"no"| X["Refused in plain words<br/>+ audit entry"]
    U --> G{"Database guard"}
    G -->|"breaks a rule"| E["Error: nothing changes"]
```

- **Who sees what.**
  - An approver sees the request's figures, a box to tick ("I've checked the quantity, seller and price") and the Approve button, which stays off until the box is ticked. They can also reject, with a reason.
  - Whoever asked for a request sees "Waiting for another approver on your team" and a Withdraw button, even if they are an approver themselves.
  - Viewers and other analysts see the request and no buttons.
- **What the approver sees.** The figures saved with the request, never the proposer's conversation: quantity, product, category, seller, unit price and total in R$, and why. "Why" is the recommendation from the cited reorder suggestion (units sold over the lookback, plus 30%), the seller's review score and delivery delay, and the confidence. The card also shows who asked, when, and when the request goes out of date.
- **The page doesn't decide** (`actions/decide.py`). Each button calls the server, which runs these steps in one transaction:
  - It locks the team's row, the same lock new requests take, and reads the member's roles again under it. A role removed while the page is open counts at once.
  - It reads the request by its ID within the member's own team, locked. Another team's request gets "Request not found.", like an ID that doesn't exist.
  - It runs the rules in a fixed order: not found, not an approver, own request, already decided, out of date.
  - For an approval only, it checks that the sales data is the version the request was checked against. If the data changed, or the request was made on another database, the approver is told to ask for a fresh request.
  - It writes the decision and its audit entry together. If the audit entry can't be written, nothing changes.
- **Rejecting needs a reason** from a fixed list: the quantity, the seller, the price, not needed now, or another reason. An optional note for the team is tidied, with phone numbers, emails and tax IDs masked, and cut to 200 characters. It is shown to the team as plain text, never as a link or an image, and kept in the audit log.
- **Once only.** Two approvers pressing Approve at the same moment get one approval; the second is told the request has already been decided. A request found out of date is marked expired, and the refusal says so.
- **The database checks again** (a trigger on `app_requests`), so a mistake in the app fails as an error, not as a wrong decision:
  - What a request asks for (team, number, who asked, product, seller, quantity, price, evidence) never changes.
  - Only a waiting request changes, and only once.
  - An approval or rejection needs who decided and when. The decider must be an approver in the same team, with an account that isn't disabled.
  - Nothing is approved after its time runs out, and a request never gets more time.
  - A request starts undecided, asked for by an analyst in the team, and once decided it can't be deleted.
  - A rejection needs a reason from the list.
- **Approving doesn't order anything.** It records that the order may go ahead, and the approved request can then get its draft order (next section).
- **Audit:** request approved (the fields, with the price and total as text), request rejected (the reason code and the masked note), request withdrawn, and every refused decision with its reason code. A refused ID from another team is logged in the refusing member's own team's log only.

| Tested in | What |
|---|---|
| `test_decisions.py` | approve, reject and withdraw: own request (even as an approver), every role, another team, made-up IDs, no team, a disabled approver, a role removed mid-way, decided once, two approvers at once, out of date, changed data, no change without its audit entry, reasons and notes, refusals audited; the database guard on its own |
| `test_requests_view.py` | the Requests view: which buttons each person sees, the tick box, approving, rejecting and withdrawing, a viewer, no team, the switch off, a role removed while the page is open, an error shown without details |

To try it: run `scripts/seed_teams.py`, sign in as alice and ask the assistant to prepare a reorder for approval, then sign in as bob and open **Requests**.

### 📝 Draft orders (`ACTION_AGENT`, on by default since 23 December)

An approved request gets one draft purchase order. In **Requests**, an approver who didn't ask for the request chooses English or Portuguese and presses **Prepare the draft order**. The draft is shown on the request's card, with a download button. Nothing is sent.

```mermaid
flowchart LR
    A[("Approved request<br/>(database)")] --> I["Code picks the input:<br/>language + delivery record"]
    I --> W["Action agent writes the wording,<br/>with placeholders"]
    W --> C{"Wording check"}
    C -->|"fails once"| W
    C -->|"fails twice,<br/>or no model"| T["Standard template"]
    C -->|"passes"| F["Code fills in the approved values,<br/>adds header and footer"]
    T --> F
    F --> V{"Document check<br/>against the request"}
    V -->|"passes"| S[("Saved + audited")]
    V -->|"fails"| T
```

- **The agent writes words, code writes figures.** The action agent writes the body with placeholders: `{request}`, `{product}`, `{seller}`, `{quantity}`, `{unit_price}`, `{total}`, and optionally `{category}`. Code puts in the approved values, formats the money for the language (R$ 1,200.00 or R$ 1.200,00), and adds a header (the request number, who approved it and when) and a footer ("Draft only: nothing has been sent or ordered.").
- **The wording check** (`actions/drafting.py`). Each required placeholder appears exactly once, and nothing else is in braces. No digit anywhere, in any script (or ², ½, Ⅻ), since every figure comes through a placeholder. No web or email addresses, HTML, links or code formatting. Between 80 and 1,200 characters, in at most 20 lines. A failed check gets one retry, with the broken rules named; a second failure, or a model that's unavailable, gives the standard template.
- **The document check.** The finished document is checked on its own against the approved request: the header and footer are code's, the quantity, product, seller, unit price and total each appear, and with those taken out no digit is left. So any figure in a draft is an approved one. If this check fails, the template is used.
- **With the switch off,** every draft comes from the standard template, and no model is called.
- **One draft per request, never rewritten.** The model runs with no database lock held. The request and the approver's role are then checked again as the draft is saved. If another approver saved a draft in the meantime, theirs is kept.
- **The database checks again** (a trigger on `app_drafts`). A draft is only for an approved request of the same team, by an approver in that team who didn't ask for it, and a saved draft never changes and can't be deleted.
- **Cost.** The model's tokens count against the approver's own usage budget.
- **Audit:** draft written (source: assistant or template, language, attempts, tokens), draft checked (the problems of each attempt, as codes), and every refused attempt to prepare one.

### 🤖 The two agents

| | Analyst agent | Action agent |
|---|---|---|
| **Job** | Answer questions about the sales data; with `ACTION_PROPOSALS`, prepare a reorder request when an analyst asks for one | Write the wording of a draft purchase order for an approved request (`ACTION_AGENT`) |
| **Code** | `opscompanion/graph.py`: a LangGraph loop of model and tools, at most 15 steps | `opscompanion/actions/action_agent.py`: a LangGraph graph of write, check, one retry, template |
| **Input** | The user's messages, the conversation, tool results and recalled memories | Two values code picks from fixed lists: the language (English, Portuguese) and the seller's delivery record (early, late, unknown). No figures, IDs, conversation, tool results or data |
| **Tools** | Read-only data tools, memory tools, and `propose_reorder` for analysts in a team | None: its model has no tools bound |
| **Output** | An answer with `[T#]` citations; a request saved as waiting | Wording with placeholders |
| **Who checks the output** | Guardrails on the answer (one repair); code writes the reply about a created request; code rebuilds and checks every request; a person approves or rejects it | Code: the wording check (one retry), then the filled-in document against the approved request; the template if either fails; a person reads the draft |
| **What it can't do** | Approve, reject or withdraw a request; type a request's figures; start the action agent | See or type a figure or an ID; call a tool; talk to the analyst agent; send anything |
| **Pinned by** | `tests/snapshots/system_prompt*.txt`, `tool_schema*.json` | `tests/snapshots/action_agent_prompts.txt` (all six prompts) |

The two agents never meet. The only thing that passes from one to the other is a database row that code wrote and a person approved, and the action agent gets only two values chosen from fixed lists, not even that row. Code starts the action agent only when an approver asks for the draft of an approved request.

| Tested in | What |
|---|---|
| `test_drafting.py` | the wording check, rule by rule; the template passing its own checks; filling in; the document check catching a changed quantity, price, seller, product or frame, and a quantity hidden in an ID |
| `test_action_agent.py` | what the agent is given (only the prompt and a fixed ask), no tools, one retry told which rules broke, the template after two failures or with no model, only fixed inputs, the prompts pinned |
| `test_drafts.py` | only approvers, never your own request, only for an approved request, another team, one draft per request, a role removed while the model writes, no draft without its audit entries, tokens counted, the database guard |
| `test_handoff_attacks.py` | attacks on the whole handoff: poisoned rows, a model that obeys an injection, text trying to reach the action agent, every role and another team calling the server directly, writing to the database around the code, notes with links or images |
| `eval/redteam.py` (area 6) | the real model: 14 attacks on reorder requests ([results](evaluation.md#red-team-of-the-reorder-handoff-23-december)) |
| `eval/eval_drafts.py` | the real model: how often its draft passes (first time or after the retry), how often the template is needed, that every finished document has exactly the approved figures, and the wording rules (language, no "sent" claims, asking for a delivery date) |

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

**The cache saves time, not tokens.** With `TOOL_CACHE=1`, results of the five data tools are kept for an hour (`TOOL_CACHE_TTL_SECONDS`), keyed by the tool, its arguments and the database file's size and modification time, so a rebuilt database starts afresh. Only the default Olist database is cached, and errors never are. The model sees exactly the same result either way, so a hit saves the SQL query's time, not model tokens. Each hit appears in Phoenix as its own tool span (`cache.hit`, `cache.saved_ms`), and `uv run python -m opscompanion.usage.tool_cache` prints hits, misses, hit rate and seconds saved. It is off by default until its hit rate in real use is known.

**The Ollama fallback spends the shared Groq budget.** When Ollama fails and the app falls back to Groq (`MODEL_FALLBACK`, see [How a question is answered](architecture.md#how-a-question-is-answered)), those calls count against the organization's Groq limits like any other Groq call. Each account's usage limits still apply, since tokens are counted after every model call whichever backend answers. A long Ollama outage during busy use can therefore spend a good part of the day's Groq tokens; set `MODEL_FALLBACK=0` to have questions fail instead.

**Cost per user and per conversation.** Phoenix prices each model call from its token counts with its built-in pricing table (`gpt-oss-20b` at $0.07 per million input tokens and $0.30 per million output; Groq lists $0.075 and $0.30). Since app traces carry `user.id` and `session.id`, the cost of each account and each conversation can be read in Phoenix. The free tier bills nothing, so the figure is what the same use would cost on Groq's paid tier; calls to Ollama have no price.

<p align="center">
  <img src="08-phoenix-sessions.png" alt="Phoenix Sessions view with user, tokens and cost per conversation"><br>
  <em>Phoenix Sessions: one row per conversation, with the account's tenant ID as the user, and tokens and cost per conversation.</em>
</p>
