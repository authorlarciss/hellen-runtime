# hellen-runtime

Продуктовый sidecar Hellen: один локальный процесс, который поднимает
harness, archive и UI на loopback-портах и отдаёт shell-приложению один URL.

Это **не ядро** и не плагин. Ядро — `hellen-harness`, `hellen-agora`,
`hellen-ui` и их зависимости; runtime только собирает их.

## Dev

```bash
uv venv .venv
uv sync --extra dev
uv run python -m hellen_runtime
```

В stdout — одна JSON-строка:

```json
{"url": "http://127.0.0.1:...", "token": "..."}
```

Данные по умолчанию: `$XDG_DATA_HOME/hellen` или
`~/.local/share/hellen`. Для теста:

```bash
uv run python -m hellen_runtime --data-dir /tmp/hellen-dev
```

## Границы

- только loopback;
- токен генерируется на процесс и передаётся только UI-прокси;
- shell убивает процесс при выходе;
- порты выбирает ОС (`port=0`);
- данные пользователя не лежат в репозитории.

## Импорт DSH-сессии

Первый импорт диалогов из DSH v4 в Hellen archive storage:

```bash
uv run python -m hellen_runtime import-dsh \
  ~/.dsh/sessions/<project>/<session-id>/session.v4.jsonl.zstd \
  --data-dir ~/.local/share/hellen \
  --role role-assistant \
  --cwd /path/to/project \
  --project my-project \
  --with-reasoning   # optional: сохранить reasoning отдельными step
```

- входной `.zstd`/`.jsonl` читается только на чтение, DSH-логи не меняются;
- `--role`, `--cwd`, `--project` опциональны; по умолчанию cwd берётся из
  заголовка DSH-сессии, role — `role-assistant`;
- user/assistant текст сохраняется в `Turn`, tool calls/results — в
  `ToolStep` с `model_text` из `description` (или fallback);
- reasoning блоки по умолчанию пропускаются; с `--with-reasoning` сохраняются
  отдельными `ToolStep` с именем `reasoning`; injected user messages
  (`runtime-context`, `skill-catalog`, ...) не импортируются;
- импорт виден в history/line/UI через обычные runtime endpoints;
- повторный импорт того же DSH session id идемпотентен: используется
  детерминированный mapping `dsh-<source-session-id>`; существующая сессия
  не дублируется;
- incremental/resume: повторный импорт после продолжения DSH-лога добавляет
  только новые turn/steps; identity — source turn/step/callId;
- partial recovery: если session уже существует, импортер добирает
  отсутствующие turn'ы и шаги, не пропуская всю сессию.

## Durable inbox and safe-point delivery (ADR-0011)

Session inbox items are persisted atomically in `<data_dir>/inbox.json`
(owner-scoped, statuses `queued|pending|delivered|cancelled`, message_id/inbox_id,
text/input/attachments, actor `user`, timestamps; durable reopen).

API:

```text
POST   /api/v1/sessions/{id}/inbox              queue item
POST   /api/v1/sessions/{id}/messages/inbox     alias
POST   /api/v1/sessions/{id}/messages/queue     alias
GET    /api/v1/sessions/{id}/inbox[?status=...] list items
GET    /api/v1/sessions/{id}/inbox/{message_id} get item
DELETE /api/v1/sessions/{id}/inbox/{message_id} cancel
DELETE /api/v1/sessions/{id}/inbox              cancel via body/query message_id
POST   /api/v1/sessions/{id}/inbox/{message_id}/cancel
```

Delivery behavior:

- optional `participant_id` / `target_participant_id` target an active agent
  participant (`kind=agent`, `status=active`; missing 404, non-agent 400,
  disabled 403); payloads include `owner=shared`, `participant_id`,
  `target_participant_id` and `target`; targeted items are delivered only to
  a matching active participant run (never to another agent); legacy
  untargeted user inbox keeps its original active-run semantics;
- only untargeted items queued **while a run is active** (or retryable crash
  recovery) are eligible for legacy safe-point injection; active ToolLoop
  runs receive them through `input_source` at safe points (between model
  calls / after a whole tool batch), never splitting a tool batch or
  streaming response;
- delivery is pending/ack based: safe-point claim moves the item to `pending`,
  the harness persists `UserInputStep` in the active agent Turn, and only after
  the archived step is observed does the inbox mark it `delivered`; a crash
  before archive releases it to `queued` (retryable), a crash after archive is
  reconciled to `delivered` without duplication;
- `cancelled` and duplicate `message_id`/`inbox_id` items are never delivered;
- if a run completes before a safe point, the item stays `queued` and is **not**
  silently injected into the next agent Turn; it remains available for an
  explicit next top-level user Turn / new Exchange (ADR-0011);
- inbox JSON mutations use thread lock + POSIX `flock` (`inbox.json.lock`);
  attachments are validated against blob storage;
- SSE: chat stream emits `message.user_input` with target/owner fields;
  `/api/v1/events` emits `session.user_input.queued`,
  `session.user_input.delivered` and `session.user_input.cancelled` with
  the durable item participant/target/owner fields.

## Participant-selected agent runs (ADR-0011)

`POST /messages` and `/messages/stream` accept optional `participant_id`
(or alias `target_participant_id`) selecting an active agent participant:

- participant must exist, be `kind=agent` and `status=active`; missing → 404,
  non-agent → 400 `participant_not_agent`, disabled → 403
  `participant_disabled` (stream emits `message.error` with that code);
- user turn is shared with `sender_participant_id=user`,
  `target_participant_id=<selected>`, and an exchange id; agent turn is
  shared with `sender_participant_id=<selected>`,
  `target_participant_id=user`, same `exchange_id`;
- context history/prompt is owner-scoped: shared turns plus the selected
  participant's private turns; other participants' private turns are
  excluded;
- participant `role_id` selects the role (and its profile); `profile_key`
  resolves a role profile when it names a role entity, otherwise falls back
  to session/role profile;
- optional `exchange_id` may be supplied with a selected participant;
- no participant selection preserves the legacy default session role path
  and default user/agent turn fields (regression-tested for send, stream and
  regenerate);
- `POST /api/v1/sessions/{id}/turns/{turn_id}/regenerate` accepts the same
  optional `participant_id`/`target_participant_id`/`exchange_id` selection
  and uses the public harness regenerate API;
- harness `ParticipantNotFoundError` / `ParticipantDisabledError` /
  `ParticipantNotAgentError` map to existing HTTP/SSE codes
  `participant_not_found` (404), `participant_disabled` (403),
  `participant_not_agent` (400).

## Turn participant fields and owner context (ADR-0011)

Every serialized Turn in `/messages`, `/history`, `/line`, `/read`, SSE
(`message.start`/`message.done`) and ChatResult includes:

```text
kind                    user_message | agent_run
owner                   shared | participant:<id>
sender_participant_id   default user for user turns, agent for agent turns
target_participant_id   optional addressed recipient
exchange_id             optional exchange identifier
status                  complete | partial | interrupted | failed
finish_reason           stop | max_output | interrupted | error | budget_exhausted | null
error_code              optional safe error code or null
```

Legacy turns default to `kind` from author, `owner=shared`,
`sender_participant_id=user|agent`, `null` target/exchange, and lifecycle
defaults `status=complete`, `finish_reason=null`, `error_code=null`.
`GET /history` and `/line` accept optional `participant_id=<id>` (validated
against session participants) or `owner=shared|participant:<id>` context
filtering: shared turns plus the selected participant's private turns (or
shared only for `owner=shared`). Participant responses/session payloads also
include `participants_by_id`/`by_id` maps.

## Compaction checkpoints

Runtime exposes public harness compaction checkpoints:

```text
POST /api/v1/sessions/{id}/compactions
GET  /api/v1/sessions/{id}/compactions[?owner=shared|participant:<id>]
GET  /api/v1/sessions/{id}/compactions/{checkpoint_id}[?owner=...]
```

- POST accepts `text`, optional `prefix` (owner-visible turn-id prefix list
  or positive turn count; omitted = full owner-visible line), `owner`,
  `status` (`active|sealed|superseded|stale|unknown`), `supersedes`,
  `sealed` (bool, default true); alias `turn_ids` for prefix list;
- validation: unknown fields/text/status/owner format/prefix/sealed/
  supersedes/empty line/non-prefix range → 400; unknown session → 404
  `session_not_found`; write owner `participant:<id>` must be existing
  active agent (unknown 404; user 400 `participant_not_agent`; disabled 400
  `participant_disabled`), shared always allowed; read list/get owner
  filters remain existence-only; unknown/wrong-owner checkpoint on GET → 404
  `compaction_not_found`; `supersedes` must exist and belong to same owner;
- response includes `snapshot` (`line_hash`, `tip`, `context_mode`,
  `frame_id`), `turn_ids`, `source_hash`, `status`, `sealed`, `owner`,
  `supersedes`, `created_at` (plus top-level/`checkpoint`/`compaction`
  aliases); list returns `compactions`/`checkpoints`/`items`;
- capabilities include `sessions.compactions`; checkpoints persist in archive
  across reopen and are consumed by harness context (non-sealed/non-active/
  stale checkpoints fall back to raw history);
- successful POST publishes runtime event `session.compaction.created` via
  existing event bus with safe payload `session_id`, `id`, `owner`, `status`,
  `sealed`, `turn_ids`, `tip`, `source_hash` (no compaction text); SSE clients
  receive it on `/api/v1/events`; failed POST emits no event.

## Client token archive allowlist

Client tokens can optionally restrict archive access:

```python
ClientToken(
    "client-id",
    "user:alice",
    frozenset({SCOPE_ARCHIVE_READ}),
    archive_ids=frozenset({"arc-a"}),  # None = all archives
)
```

- `archive_ids=None` (default) keeps old unrestricted behavior; master token is
  always unrestricted; `archive_ids=frozenset()` allows no archives;
- ids are validated through Agora `ArchiveId` (invalid config raises
  `ValueError`); config parser/`ClientToken.from_mapping`/`from_dict` accepts
  `archive_ids` or `archives` alias (lists allowed), and `Runtime(client_tokens=...)`
  coerces mapping configs; `capabilities` exposes `archive_ids` (`null` = all);
- `ClientToken.allows_archive(archive_id)` validates archive id; restricted
  tokens always deny reserved `hellen.catalog` even if listed; unrestricted
  tokens pass allowlist so existing reserved endpoints keep 404;
- enforced across archive catalog endpoints:
  - `GET /api/v1/archives` filters cards/`total`/`count` to allowed archives;
  - `POST /api/v1/archives` create archive id, all `GET/PATCH/DELETE/restore/
    stats/stats refresh/export/entities/similar/entity restore/delete` paths
    under `/archives/{archive_id}` require allowed archive;
  - `POST /api/v1/archives/import` requires allowed target archive id
    (body wrapper/query variants);
  - forbidden archive → `403 forbidden` (with `archive_id`/`principal` on
    path endpoints; reserved catalog denied for restricted tokens);
  - sessions routes (including workspace list/file GET/PUT/DELETE/move) and
    read-only `/api/v1/entities` enforce configured session archive allowlist
    (`runtime.archive_id`); token with configured session archive allowed works,
    token excluding it (or allowlisting only reserved/unknown archive) gets
    403 `forbidden` before filesystem access; workspace.read/workspace.write
    scope checks still apply separately; tokens without allowlist retain old
    behavior; master remains unrestricted.

## Session lease lanes API

Session lease endpoints accept optional `participant_id` lanes:

```text
POST   /api/v1/sessions/{id}/lease
GET    /api/v1/sessions/{id}/lease[?participant_id=<id>]
POST   /api/v1/sessions/{id}/lease/heartbeat
DELETE /api/v1/sessions/{id}/lease?lease_id=<id>[&participant_id=<id>]
```

- body/query `participant_id` (acquire/heartbeat body or query; status/release
  query); whitespace/empty/wrong-type/conflicting body vs query → 400;
- `participant_id` omitted/`null` → default session-level lane (old behavior:
  conflicts with any active lease; same default lane busy); explicit
  participant id → independent lane; different lanes coexist, same lane busy;
  default conflicts with participant lanes;
- heartbeat/release accept optional `participant_id` and enforce lane
  isolation (`lease_lost` on mismatch/missing lease);
- responses include `participant_id` at top level and inside `lease` payload;
  status returns `participant_id`/`lease` (null when lane absent);
- scopes unchanged (`sessions.read` for status, `sessions.write` for
  acquire/heartbeat/release) and configured session archive allowlist
  preserved; `Runtime.acquire_session_lease` /
  `heartbeat_session_lease` / `release_session_lease` / `session_lease`
  accept optional `participant_id` keyword with default behavior unchanged;
- direct HTTP tests cover parallel lanes, default conflict, same-lane busy,
  heartbeat/release isolation, status default vs participant, invalid values,
  allowlist/scope, and direct Runtime lane methods.

## Editor workspace API

Session-scoped read/write filesystem endpoints for Editor mode:

```text
GET /api/v1/sessions/{session_id}/workspace[?path=subdir]
GET /api/v1/sessions/{session_id}/workspace/file?path=relative/file.txt
PUT /api/v1/sessions/{session_id}/workspace/file?path=relative/file.txt
DELETE /api/v1/sessions/{session_id}/workspace/file?path=relative/file.txt
POST /api/v1/sessions/{session_id}/workspace/move
```

- scopes: dedicated `workspace.read` (`SCOPE_WORKSPACE_READ`) for GET and
  `workspace.write` (`SCOPE_WORKSPACE_WRITE`) for PUT, both in `ALL_SCOPES`;
  sessions scopes do not grant access → 403; capabilities include `workspace`,
  `workspace.read`, `workspace.write`; master token has all scopes;
- workspace root = session `cwd`; root must be an existing absolute directory
  (`400 workspace_root_invalid` otherwise); endpoints are GET-only (other
  methods 405);
- list response: `session_id`, `root`, relative `path` (`.` for root),
  `entries` (`name`, `type`: `file|dir|symlink|other`, `size` bytes or null,
  `readable`), `count`; entries sorted by name; filesystem contents are never
  included in listing;
- file GET response: `session_id`, `root`, relative `path`, `size`, `sha256`,
  `encoding` (`utf-8`), `content`/`text`; safe payload without env secrets;
- file PUT body: `{"content": "<UTF-8 text>", "expected_sha256": "<optional 64-hex>"}`;
  response `session_id/root/path/size/sha256/encoding/created` (no content
  echo); create and update allowed, limit 1 MiB (`413 file_too_large`), NUL/
  invalid UTF-8 text denied (`415 binary_file`), optional sha256 CAS mismatch →
  `409 sha256_conflict`, invalid payload → 400;
- DELETE file (scope `workspace.write`): file only, target and parent
  symlinks are rejected fail-closed (`400 invalid_path`), missing →
  `404 path_not_found`, directories/non-regular → `400 not_a_file`, readonly
  parent → `403 permission_denied`; success `200` returns safe
  `session_id/path/deleted=true` (+ `root`); no partial deletes;
- POST `/workspace/move` (scope `workspace.write`, body
  `{"source_path": "...", "destination_path": "..."}`): supports regular files
  and directories via atomic `os.replace`; source/destination path safety and
  symlink escape denial, source symlink rejected, destination must not exist
  (`409 destination_exists`, including broken symlinks), destination parent
  must exist inside root (`404 path_not_found`/`400 not_a_directory`),
  directory move into itself rejected, readonly parents → `403
  permission_denied`; success returns safe `source/destination` plus
  `source_path`/`destination_path` aliases and `root`; failures leave source
  and destination unchanged;
- PUT uses atomic temp file in resolved parent + `os.replace`, preserves
  existing file mode, creates with default umask mode, parent must exist and
  resolve inside root (`404 path_not_found` missing parent, `400
  not_a_directory` non-dir parent), existing target symlinks are rejected
  fail-closed (no write-through, `400 invalid_path`), directories/non-regular
  targets → `400 not_a_file`, permission failures → `403 permission_denied`;
  failed writes leave original file and directory free of temp artifacts;
- security: lexical traversal (`..`), absolute paths, backslashes, control
  chars, missing paths (404 `path_not_found`), symlink escape outside root
  (`400 invalid_path`), directories/non-regular files (`400 not_a_file`),
  binary/non-UTF-8/NUL files (`415 binary_file`), files above 1 MiB
  (`413 file_too_large`), unreadable files (`403 permission_denied`);
  symlinks resolving inside root remain readable; read-only (no writes);
- missing session -> 404 `session_not_found`; filesystem state is read from
  disk so changes are visible after reopen.

## Private memory notes

Runtime exposes harness private memory notes over HTTP:

```text
GET   /api/v1/sessions/{id}/notes?owner=&active_only=
POST  /api/v1/sessions/{id}/notes
GET   /api/v1/notes/{note_id}?owner=
PATCH /api/v1/notes/{note_id}
POST  /api/v1/notes/{note_id}/revise
```

- `POST /sessions/{id}/notes` accepts `text` (required), optional `author`
  (`user` default / `agent`), `owner` (`shared` default or
  `participant:<id>`), `supersedes`, and optional `id`/`note_id`; returns
  201 with safe note payload (`id`/`note_id`/`session_id`/`text`/`author`/
  `owner`/`participant_id`/`visibility`/`supersedes`/`created_at`/
  `updated_at`) plus top-level/`note`/`item` aliases;
- `GET /sessions/{id}/notes` defaults `active_only=true` (superseded notes
  hidden; `active_only=false|0` returns full history) and supports owner
  visibility:
  - no `owner` (legacy): shared notes only;
  - `owner=shared`: shared notes;
  - `owner=participant:<id>`: must reference an existing active agent
    participant (unknown 404 `participant_not_found`, non-agent 400
    `participant_not_agent`, disabled 400 `participant_disabled`), returns
    shared + that participant's private notes;
  - foreign private notes are hidden; direct `GET /notes/{id}` for a foreign
    or invisible note returns 404 `note_not_found`;
  - the same active-agent owner validation applies to create/revise/update
    owner bodies and query parameters; `owner=shared` and omitted/legacy owner
    stay unchanged;
- `PATCH /notes/{id}` updates `text` in place (owner-scoped, same id/owner);
  `POST /notes/{id}/revise` appends a superseding note (`supersedes=<old id>`,
  optional `new_id`/`id`/`note_id`, `author`, `owner`); foreign/invisible
  notes are hidden as 404, cross-owner visibility conflicts return 409
  `note_conflict`, duplicate note ids 409 `note_exists`, invalid payloads 400;
- successful writes publish runtime events `session.note.created`,
  `session.note.updated`, `session.note.revised` with the safe note payload;
- capabilities include `sessions.notes`/`notes`; notes persist in archive and
  survive reopen with owner isolation, legacy notes (missing owner/author
  axes) read as `shared`/`user` defaults.

## Archive catalog (`/api/v1/archives`)

Runtime bootstraps Agora `ArchiveCatalog` over the runtime archive storage
(same ledger storage) with the reserved catalog archive `hellen.catalog`
(`hellen.archive.archive_card` kind; non-recursive).

```text
GET    /api/v1/archives?owner=&status=&favorite=&type=&title=&sort_by=&order=&limit=&offset=&include_deleted=
POST   /api/v1/archives
GET    /api/v1/archives/{archive_id}
PATCH  /api/v1/archives/{archive_id}          (CAS expected_rev required)
PUT    /api/v1/archives/{archive_id}          (PATCH alias)
DELETE /api/v1/archives/{archive_id}          (status=deleted)
POST   /api/v1/archives/{archive_id}/restore
PATCH  /api/v1/archives/{archive_id}/stats    (object_count/storage_bytes)
PUT    /api/v1/archives/{archive_id}/stats
```

- scopes: `archive.read` for GET, `archive.write` for POST/PATCH/PUT/DELETE;
  sessions scopes are rejected (`403 forbidden`);
- list filters `owner`, `status` (`active|archived|deleted`, repeated/comma
  list allowed), `favorite`, `type`/`type_id`/`primary_type_id`, `title`
  (case-insensitive substring), sort aliases `sort_by`/`sort` + `order=asc|desc`
  (also `descending`), pagination `limit`/`offset`; deleted cards are excluded
  by default, `status=deleted` or `include_deleted=true` includes them;
  response has `archives`/`items`/`cards`, `count`, `total`, `limit`, `offset`;
- create accepts ArchiveCard fields (`archive_id`/`id`, `title`,
  `primary_type_id`/`type_id`/`type`, description/tags/favorite/owner/status/
  icon/color/timestamps/stats); returns 201 with safe card payload plus `rev`
  and `card`/`archive` aliases; duplicate id -> 409 `archive_exists`;
  reserved `hellen.catalog` id -> 409 `archive_conflict`;
- GET returns card + `rev`; PATCH requires non-negative `expected_rev` (body or
  `?expected_rev=`) and updates mutable fields only; stale rev -> 409
  `archive_conflict`; stats updates via `/stats` or stats-only PATCH card;
  DELETE returns card with `status=deleted`; restore returns `status=active`;
- missing cards -> 404 `archive_not_found`; invalid payload/filters/CAS types
  -> 400 `bad_request`; reserved catalog mutations -> 409;
- cross-archive query (first slice):
  `POST /api/v1/query` (alias `POST /api/v1/archives/query`; scope
  `archive.read`; non-POST 405) body `{"archives": ["arc-a", "arc-b"],
  "kind": "session", "q": "needle", "include_deleted": false,
  "limit": 50, "offset": 0}`; `archives` required non-empty validated list
  (deduped preserving order); token allowlist: any requested not allowed →
  403 `forbidden` before reading; reserved `hellen.catalog` → fixed 404
  `archive_not_found`; missing archive → fixed 404 `archive_not_found`
  (fail-closed, no partial result); empty existing archive card → 200 empty;
  queries each archive via scoped `ArchiveEngine`/storage, filters
  kind (local or canonical)/q substring/include_deleted, merges and sorts
  deterministically by `(archive_id, id)`, paginates with default limit 50 and
  cap `MAX_QUERY_LIMIT=200`, offset; response `archives/items/entities/count/
  total/limit/offset/include_deleted/kind/q`; item payloads are existing safe
  entity payloads (`archive_id/id/kind/rev/deleted/updated_at/facets/object_ref/
  ref`, no internal fields); cross-archive same raw id produces distinct
  canonical refs;
- entity graph read endpoint:
  `GET /api/v1/archives/{archive_id}/entities/{entity_id}/parents` (alias
  `/graph`; scope `archive.read`; target archive allowlist enforced; non-GET
  405); returns source safe entity payload plus `parents` (from `core.parent`
  `ReferenceValue.archive_id`, `None`=current scope; parent entity fetched in
  its archive and represented as validated canonical ObjectRef entry with
  `id/kind/archive_id/object_ref/ref`) and `children` (via raw
  `storage.references_to(entity_id, axes=["core.parent"], archive_id=target)`;
  source fetched in its own archive and returned as safe entity payload —
  cross-archive children included with their archive_id/canonical URI),
  `parent_count`/`children_count`/`counts`; token allowlist: cross-archive
  parent/child from an archive not allowed for the token is omitted without
  error/leak (same for reserved archive cross-refs); missing or deleted
  parent/child entries are skipped (no `hellen.unknown` placeholders);
  missing/deleted target entity -> 404 `entity_not_found`, missing archive/
  reserved target -> 404 `archive_not_found`, invalid ids -> 400; multiple
  roots and cross-archive same raw ids supported, cycles are not traversed
  (direct parents/children only), no internal fields;
- canonical object refs: every safe archive entity payload (`/archives/{id}/
  entities`, restore response, delete response, including nested `entity`
  alias) also carries `object_ref` and `ref` canonical URIs
  (`hellen://archive/<archive_id>/<kind>/<object_id>`) built via Agora
  `ObjectRef(archive_id, kind, object_id).to_uri()`; `archive_id`/`kind`/`id`
  are validated through ObjectRef (invalid → 400), percent-encoded path
  components round-trip via `ObjectRef.from_uri`, cross-archive same raw ids
  produce distinct URIs, existing fields (`id/kind/archive_id/rev/deleted/
  updated_at/facets`) are preserved and no internal fields (provenance/
  owners/derived_by/artifacts/origin) are exposed; read-only `/api/v1/entities`
  list/detail also include `object_ref`/`ref` while preserving existing card
  fields;
- read-only archive-scoped entities endpoint:
  `GET /api/v1/archives/{archive_id}/entities?kind=&include_deleted=&limit=&offset=&q=&sort_by=&order=`
  (scope `archive.read`); it builds a scoped `ArchiveEngine` over the shared
  catalog storage/registry for the requested archive id (not `session_engine`),
  returns compact safe payload `id/kind/archive_id/rev/deleted/updated_at/
  facets` plus `entities/items/ids/count/total/limit/offset`; supports
  canonical or local `kind` filter, `include_deleted`, case-insensitive `q`,
  `sort_by=id|kind|updated_at|rev` and `order=asc|desc` (default id/asc;
  sorting applied before pagination, response echoes `sort_by`/`order`,
  `updated_at` compares numeric facet timestamp/provenance timestamp),
  and stable pagination (default limit 50, non-negative offset); same raw entity id in different
  archives is distinguished by `archive_id`; missing/empty archive -> 404
  `archive_not_found`; reserved `hellen.catalog` is explicitly rejected with
  404 `archive_not_found` (cards remain only via `/api/v1/archives`, no card
  leak); capability `archives.entities`;
- entity tombstone purge (hard GC):
  `DELETE /api/v1/archives/{archive_id}/entities/{entity_id}/purge`
  (fixed method choice; scope `archive.write`; optional body/query
  `expected_rev` CAS); uses scoped `ArchiveEngine.purge(...,
  context=ArchiveScope.DELETE)`; only tombstones can be purged: missing entity
  → 404 `entity_not_found`, visible entity / stale expected_rev / other
  conflicts → 409 `entity_conflict`, invalid archive/entity id/expected_rev/
  payload → 400, reserved `hellen.catalog` → 404 `archive_not_found`;
  any incoming reference (same-archive, cross-archive, or deleted-source)
  blocks purge → 409 `reference_in_use`; outgoing references do not block;
  non-DELETE methods → 405; success returns exact safe
  `{archive_id, entity_id, purged: true}`; archived allowlist enforced;
- entity tombstone deletion:
  `DELETE /api/v1/archives/{archive_id}/entities/{entity_id}`
  (scope `archive.write`; optional body/query `expected_rev` CAS); uses scoped
  `ArchiveEngine.delete(..., context=ArchiveScope.DELETE)` over shared catalog
  storage/registry; enforces incoming-reference `on_delete` policies via the
  engine (`restrict`/reference_in_use -> 409 `reference_in_use`,
  `retain`/`set_null`/`cascade` and cross-archive fail-safe policies work as
  implemented by Agora; forbid kind delete -> 409 `entity_conflict`);
  reserved `hellen.catalog` and missing archive -> 404 `archive_not_found`,
  missing entity -> 404 `entity_not_found`, stale CAS -> 409
  `entity_conflict`, invalid archive/entity id/expected_rev/payload -> 400;
  response compact safe deleted entity (`id/kind/archive_id/rev/deleted/facets/
  updated_at` + `entity` alias + `status="deleted"`, no provenance); tombstone
  hidden from default entities list, visible with `include_deleted=true`,
  isolated per archive and persists across reopen;
- HTTP embedding provider config:
  optional HTTP provider registered alongside default hash provider
  (`hellen.hash@1` remains registered/default) via Runtime args
  `embedding_url`, `embedding_model`, `embedding_model_key`,
  `embedding_provider_id` (default `http`), `embedding_api_key` (secret),
  `embedding_dimension` (default 64), `embedding_timeout`,
  `embedding_normalized` (default true), `embedding_batch`, and env
  `HELLEN_EMBEDDING_URL`, `HELLEN_EMBEDDING_MODEL`,
  `HELLEN_EMBEDDING_MODEL_KEY`, `HELLEN_EMBEDDING_PROVIDER_ID`,
  `HELLEN_EMBEDDING_API_KEY`, `HELLEN_EMBEDDING_DIMENSION`,
  `HELLEN_EMBEDDING_TIMEOUT`, `HELLEN_EMBEDDING_NORMALIZED`,
  `HELLEN_EMBEDDING_BATCH`; explicit Runtime args override env, explicit
  `embedding_url=None` disables env URL; when URL set constructs
  `HttpEmbeddingConfig`/`HttpEmbeddingProvider` (URL/model validation,
  positive finite timeout, positive int dimension/batch, bool normalized,
  non-empty api_key) and registers it in runtime `embedding_registry`
  (`Runtime.embedding_registry`) so `/entities/{id}/embed` works with
  `model_key`; invalid configs fail fast `ValueError`; metadata `embedding`
  (`enabled/url/model/model_key/provider_id/dimension/dtype/normalized/
  timeout/batch/api_key_set/model_keys`, no api_key/secret; headers not
  configured) exposed in RuntimeInfo/ready payload/capabilities+config;
  capabilities `embedding`/`embedding.http` added when HTTP provider
  configured; API key is redacted from repr/metadata/responses; HTTP failures
  map to safe embedding errors; hash default/provider remain available;
- local embedding provider config:
  optional lazy `sentence_transformers` provider registered alongside hash
  (and optional HTTP provider) via Runtime args `embedding_local_model`,
  `embedding_local_model_key`, `embedding_local_dimension`,
  `embedding_local_normalized`, `embedding_local_device`,
  `embedding_local_batch`, injectable `embedding_local_loader` (tests/custom
  loaders), and env `HELLEN_EMBEDDING_LOCAL_MODEL` plus
  `HELLEN_EMBEDDING_LOCAL_MODEL_KEY`, `HELLEN_EMBEDDING_LOCAL_DIMENSION`,
  `HELLEN_EMBEDDING_LOCAL_NORMALIZED`, `HELLEN_EMBEDDING_LOCAL_DEVICE`,
  `HELLEN_EMBEDDING_LOCAL_BATCH`; explicit args override env, explicit
  `embedding_local_model=None` disables env model; constructs
  `LocalEmbeddingConfig`/`LocalSentenceTransformerProvider` (model_name,
  model_id defaults model_name, model_key defaults `local@<model_id>`,
  provider_id `local`, optional dimension, normalized true, device cpu/None,
  batch, dtype float32); dependency/model load stays lazy (with or without
  explicit dimension; placeholder spec used only for registry key and cleared
  before first use) and injectable loader is not called at startup; invalid
  local configs fail fast `ValueError`; local and HTTP providers are
  independent and both can be registered together with hash default;
  metadata `embedding` extended safely with `providers` (sorted provider ids),
  `provider_details`, nested `http`/`local` details, flattened
  `local_model/local_model_key/local_dimension/local_normalized/
  local_device/local_batch`, model_keys, no secrets; capabilities add
  `embedding` and `embedding.local` when local configured (plus
  `embedding.http` independently); `/entities/{id}/embed` works with local
  `model_key`, updates vector index live, persists/reopens;
- ONNX embedding provider config:
  optional lazy local ONNX Runtime provider via Runtime args
  `embedding_onnx_model_path`, optional `embedding_onnx_model_id`,
  `embedding_onnx_model_key`, `embedding_onnx_dimension`,
  `embedding_onnx_normalized`, `embedding_onnx_max_tokens`,
  `embedding_onnx_batch`, `embedding_onnx_input_names` (mapping/sequence,
  simple JSON object/array or comma/whitespace-separated graph names),
  `embedding_onnx_output_name` (default `last_hidden_state`),
  `embedding_onnx_pooling` (`mean`|`cls`, default `mean`),
  `embedding_onnx_tokenizer_path`, injectable
  `embedding_onnx_session_loader`/`embedding_onnx_tokenizer_loader` and env
  `HELLEN_EMBEDDING_ONNX_MODEL_PATH` plus
  `_MODEL_ID/_MODEL_KEY/_DIMENSION/_NORMALIZED/_MAX_TOKENS/_BATCH/
  _INPUT_NAMES/_OUTPUT_NAME/_POOLING/_TOKENIZER_PATH`; explicit args override
  env, explicit `embedding_onnx_model_path=None` disables env; constructs
  `OnnxEmbeddingConfig`/`OnnxEmbeddingProvider` lazily (session/tokenizer
  loaders not called at startup; dimension omitted registered via placeholder
  spec cleared before first use; invalid config fail-fast `ValueError`; no
  onnxruntime/tokenizers import until first embed); model_id defaults
  model_path, model_key defaults `onnx@<model_id>`, provider_id `onnx`,
  dtype float32; metadata `embedding` extended with safe nested `onnx`
  details (`model_path/model_id/model_key/provider_id/dimension/dtype/
  normalized/max_tokens/batch/input_names/output_name/pooling/
  tokenizer_path`) and flattened `onnx_*` aliases, `providers` sorted ids,
  `provider_details` kind onnx, model_keys; capabilities add `embedding` and
  `embedding.onnx` (independently with HTTP/local/hash); `/embed` works with
  fake/real ONNX loaders and live vector index, persists/reopens; no secrets
  or loader reprs exposed;
- entity embedding generation:
  `POST /api/v1/archives/{archive_id}/entities/{entity_id}/embed` (scope
  `archive.write`; non-POST 405; allowlist preserved; reserved/missing
  archive → 404 `archive_not_found`, missing entity → 404 `entity_not_found`,
  tombstone → 409 `entity_conflict`); body optional `model_key` (default
  `hellen.hash@1`), `axes` (optional searchable text axes subset), `text`
  (optional explicit text; if omitted/`null`, gathers non-empty string values
  from entity facets of searchable axes in current storage schema, joined
  deterministically, empty → 409 `text_missing`), optional body/query
  `expected_rev` CAS (stale → 409 `entity_conflict`); resolves embedding
  provider via `EmbeddingProviderRegistry` (HashEmbeddingProvider default,
  optional Runtime `embedding_registry` / writable property; unknown model or
  provider/result model mismatch → 409 `model_mismatch`);
  `Derivation(plugin=provider_id, version=<model_key suffix>, at=now)` so
  `model_key(derived_by)` equals requested model key; stores artifact via raw
  runtime `storage.put_artifact` with media_type
  `application/vnd.hellen.axis.embedding+float32`; updates entity artifact
  role `embedding` via scoped `ArchiveEngine.put(..., ArchiveScope.WRITE,
  expected_rev=current/expected)`; response safe entity payload + `ref`/
  `embedding`/top-level `content_hash/media_type/size/provider_id/model_id/
  model_key/dimension/role/rev`, plus `indexed` bool and `warning`
  (`null` on success; `"vector_index_disabled"` when no vector index is
  configured; `"vector_index_update_failed: <ErrorType>"` on index error —
  embedding/entity/artifact remain committed and successful) (no
  bytes/vector/provenance); after entity update, configured runtime
  `vector_index` is upserted immediately with `EmbeddingRef.from_artifact(...)`
  metadata + archive/object/provider binding and the vector (no rebuild
  needed for new embedding; shared `vector_index` metadata entries updated),
  so `/similar` works immediately; generated embeddings persist and are
  indexed on reopen; tombstoned entities are filtered from similarity;
- entity tombstone restore:
  `POST /api/v1/archives/{archive_id}/entities/{entity_id}/restore`
  (scope `archive.write`; optional body/query `expected_rev` CAS); uses a
  scoped `ArchiveEngine.restore(..., context=ArchiveScope.WRITE)` over shared
  catalog storage/registry for the requested archive; reserved
  `hellen.catalog` and missing archive -> 404, missing entity -> 404
  `entity_not_found`, active entity/stale rev/policy/foreign conflict -> 409
  `entity_conflict`, invalid archive/entity id/expected_rev/payload -> 400;
  response compact safe payload `id/kind/archive_id/rev/deleted/facets/
  updated_at` plus `entity` alias (no provenance); restore rev bumps,
  tombstone remains isolated per archive and persists across reopen;
- batch tombstone GC:
  `POST /api/v1/archive/gc` (path outside `/archives/{id}`; scope
  `settings.write`; non-POST 405); optional body `archives` list[str]
  (omitted => all active catalog cards allowed to token; provided must be
  non-empty validated list; dedup) and `dry_run` default `true` (body/query,
  explicit false for purge); validation upfront: invalid ids → 400, reserved
  `hellen.catalog` → 404, archive not allowed by token allowlist → 403,
  missing archive → 404 (`no partial purge`); per archive scoped engine lists
  `include_deleted=True`, processes only tombstones: dry-run evaluates
  incoming refs (`reference_in_use` skipped, eligible reported as
  `would_purge*`/`would_purge_ids`); explicit false calls
  `ArchiveEngine.purge(..., ArchiveScope.DELETE)`, incoming refs (including
  deleted/cross-archive sources) skip as `reference_in_use`, other failures
  skip as `failed`; safe response:
  `dry_run`, per-archive entries in `archives`/`results` with
  `archive_id/scanned/tombstones/purged/skipped/failed/would_purge/
  purged_ids/would_purge_ids/skipped_items/failed_items`, plus totals
  `purged/skipped/failed/would_purge` and `total_*`/`totals`; no internal
  fields or error details;
- artifact GC:
  `POST /api/v1/artifacts/gc` (alias `/api/v1/archive/artifacts/gc`; scope
  `settings.write`; non-POST 405); body/query `dry_run` default `true` (explicit
  `false` required for deletion), optional `min_age` seconds (non-negative
  finite; conservative — `age_unavailable=true`, no deletion); uses
  `ArtifactGarbageCollector` over raw runtime storage across all archives
  including tombstones (only unreferenced artifacts deleted); response safe
  report counts `dry_run/scanned/referenced/unreferenced/deleted/kept/failed/
  entities_scanned/missing/missing_references/age_unavailable` + `deleted_hashes/
  kept_hashes` (no artifact bytes, no failed error internals); invalid
  payload/query/min_age 400; storage unavailable 503 `archives_unavailable`;
  reopen works on persisted storage;
- vector index lifecycle sync (best-effort, no entity rollback):
  when vector index enabled (`vector_index_path` or `hnsw_index_path`
  backend), successful `delete_entity` / `restore_entity` / `purge_entity` /
  `import_archive` rebuild the index from storage via
  `ArtifactVectorIndexBuilder(storage, on_error="skip").build_into(index,
  archive_id=None)` so tombstoned/purged embeddings disappear and
  restored/imported embeddings appear, preserving global archive scope;
  operation responses include only when enabled safe
  `vector_index: {enabled, synced, warning, entries, models, model_keys,
  archives}` plus top-level `warning` (null on success; combined with
  text_index warning when both enabled); shared `vector_index` metadata
  entries/models/model_keys/archives refreshed while preserving backend/path/
  HNSW tuning; failure is fail-safe: entity/archive operation stays committed
  (no rollback), `synced=false`,
  `warning="vector_index_sync_failed: <ErrorType>"` (safe type only, no error
  internals), shared metadata gets safe warning; disabled vector index is
  exact no-op with unchanged responses; existing vector rebuild/search tests
  and HNSW backend preserved;
- archive text search + optional persistent FTS index:
  `text_index_path` Runtime arg / env `HELLEN_TEXT_INDEX_PATH` / CLI
  `--text-index PATH|none` (default none = disabled, no fallback); when
  configured Runtime opens `SqliteFtsIndex` and rebuilds at bootstrap via
  `TextSearchIndexBuilder.build_into(index, archive_id=None)` from storage
  searchable axes (workspace storage schema), persists in SQLite across
  reopen, closes on stop, and fails fast with `ValueError` for invalid paths;
  metadata `text_index` (`enabled/path/entries/entities/archives/axes/
  backend`) exposed in RuntimeInfo/ready payload/capabilities + config;
  capabilities `text_index`/`archives.text_index` only when enabled;
  `POST /api/v1/archives/{archive_id}/search/text` (alias `/query/text`;
  scope `archive.read` even though POST; allowlist/reserved/missing archive
  validation preserved); body `query` (required non-empty string), optional
  `mode=unicode|trigram` (default unicode), `axes` list of axis names,
  `limit` positive int capped at 100, `snippet` bool; disabled index → 409
  `text_index_disabled`; response `archive_id/query/mode/axes/limit/snippet/
  hits/count`, hit fields only `id/archive_id/axis/text/score/snippet` (no
  internal fields); supports BM25 ranking, Cyrillic/unicode, trigram substring
  search, archive scope, axes filter, snippet; before returning, hits are
  filtered against visible (non-tombstone, existing) entities via scoped
  `ArchiveEngine` visible list and against the searchable-axes schema snapshot
  (stale FTS rows for tombstones/missing/non-searchable axes are skipped),
  deduped per entity (best score, deterministic tie) and only then capped by
  `limit` (candidate expansion up to `MAX_TEXT_SEARCH_CANDIDATES`); bootstrap
  and rebuild pass explicit searchable-axes snapshot to
  `TextSearchIndexBuilder`, and rebuild excludes tombstones/missing; optional
  `POST /api/v1/text-index/rebuild` (scope `settings.write`; non-POST 405;
  disabled 409; rebuild failure 503 `text_index_unavailable`) rebuilds index
  live from storage and updates shared `text_index` metadata;
- runtime text-index storage decorator:
  Runtime wraps its session/archive `IStorageEngine` backend in
  `TextIndexSyncStorage` before `StorageAdapter`/`ArchiveEngine`/catalog/
  session store/`AgentStore` construction, so all storage writes (including
  internal session/participant/archive writes and direct
  `runtime.archive_storage` mutations) synchronize the text index live:
  successful `upsert`/`bulk_upsert` live entity → `upsert(entity,
  axes=current searchable axes)`; tombstone (`deleted_at` set) or successful
  `delete` → `delete(entity_id, archive_id)`; archive scope preserved and
  updates replace rows (idempotent, no duplicates); failed storage writes
  (`errors`/`False`) do not sync; disabled index is exact no-op with no schema
  reads; bootstrap/rebuild builders only read through the proxy (no
  recursion); index sync is best-effort: storage op remains committed,
  sync failures set safe shared metadata `warning="text_index_sync_failed:
  <ErrorType>"` (no error internals/secrets), and successful direct sync
  refreshes shared `entries/entities/archives/axes` metadata and clears
  warning; proxy preserves `IReferenceIndex`/`ISimilarityIndex` delegation
  (`references_to`/`similar_to`) used by similarity fallbacks; lifecycle
  sync remains idempotent alongside decorator sync;
- runtime vector-index storage decorator sync:
  the same wrapper also synchronizes the active vector index (SQLite or
  HNSW) after successful `upsert`/`bulk_upsert`/`delete`: removes old refs
  matching `(archive_id, object_id)` via scoped `list_refs` + `delete(ref)`;
  for live entities extracts artifact roles `embedding`/`embedding:*`
  (supported float32 media type), reads artifact bytes via the underlying
  backend (`get_artifact`, no recursion), decodes vector, and rebuilds
  `EmbeddingRef` with builder-compatible binding (`provider_id=derivation.
  plugin`, derivation model key, `source_hash` fallback, archive/object
  binding, float32) then `upsert`; tombstones and raw deletes remove object
  refs only; archive/provider isolation preserved; disabled vector index is
  exact no-op; sync runs on runtime worker loop best-effort, refreshes shared
  safe `vector_index` metadata (`entries/models/model_keys/archives`, keeps
  backend/path/HNSW tuning), failures set safe
  `warning="vector_index_sync_failed: <ErrorType>"` without failing the
  storage write or leaking error internals; successful sync clears warning;
  lifecycle vector sync remains idempotent alongside decorator sync;
- text index lifecycle sync (best-effort, no entity rollback):
  when text index enabled, successful entity lifecycle operations stay live:
  `delete_entity` → `future_index.delete(entity_id, archive_id)`;
  `restore_entity` → fetch live restored entity and `upsert` with current
  searchable-axes snapshot (replaces stale rows); `purge_entity` → `delete`;
  `import_archive` → syncs imported entities per target archive (live upsert
  with searchable axes, tombstones delete) after card creation/event; safe
  shared `text_index` metadata refreshed (`entries/entities/archives/axes`,
  path/backend preserved) and surfaced in `/api/v1/capabilities`/config;
  operation responses include only when text index enabled safe
  `text_index: {enabled, synced, warning, entries, entities}` + top-level
  `warning` (null on success); index sync failure is fail-safe: entity/archive
  operation remains committed (no rollback), `synced=false`,
  `warning="text_index_sync_failed: <ErrorType>"` (no error internals),
  shared metadata gets safe warning; stale/tombstone search filtering remains
  in place; disabled text index is exact no-op with unchanged responses;
- hybrid FTS+vector search:
  `POST /api/v1/archives/{archive_id}/search/hybrid` (alias `/query/hybrid`;
  scope `archive.read` even though POST; allowlist/reserved/missing archive
  validation preserved; non-POST 405); body required non-empty `query`
  (FTS text), optional `text_mode=unicode|trigram` (`mode` alias), `axes`,
  `limit`/`k` positive int aliases (default 10, conflict 400, capped at 100),
  `snippet` bool; optional vector side either `vector` + `model` or
  `entity_id` (entity-bound embedding, optional `model` match,
  `exclude_source` default true), optional `min_score`; `rrf_k` non-negative
  int (default 60) and `weight` (scalar global multiplier or
  `{"text": n, "vector": n}` mapping, plus `text_weight`/`vector_weight`) —
  fixed semantics documented in payload echoes; explicit 409 when text or
  vector index is disabled (`text_index_disabled` checked before
  `vector_index_disabled`), no text-only fallback for missing index; invalid
  payload 400; reuses visible/tombstone-filtered text search and visible
  vector similarity for the same archive, filters final hits against visible
  entities, combines by `(archive_id, entity_id)` with weighted RRF
  `1/(rrf_k + rank)`, 1-based source ranks, best contribution per source,
  deterministic sort `(-score, archive_id, id)` and limit after fusion;
  response `archive_id/query/mode/axes/limit/k/snippet/rrf_k/text_weight/
  vector_weight/weights/hits/count`, hit fields only
  `id/archive_id/score/text_score/vector_score/sources/snippet` where
  `text_score`/`vector_score` are weighted RRF contributions (`0.0` if source
  absent), `score = text_score + vector_score`, `sources` ordered
  `["text","vector"]` subset, snippet from text hit or null; text-only hybrid
  allowed when both indexes are enabled;
- optional HNSW vector index backend:
  `hnsw_index_path` Runtime arg / env `HELLEN_HNSW_INDEX_PATH` / CLI
  `--hnsw-index PATH|none` (directory path) selects `HnswVectorIndex` instead
  of `SqliteVectorIndex`; `vector_index_path` and `hnsw_index_path` are
  strictly mutually exclusive (both explicit/env configured → fail-fast
  `ValueError` in Runtime constructor; explicit `None` disables its env side);
  path must be a directory or absent with directory parent (file/parent-file/
  empty → fail-fast `ValueError`); `HnswVectorIndex` is instantiated at
  startup, so missing optional `hnswlib` fails fast with clear `ValueError`
  mentioning `hnswlib` (no silent fallback); bootstrap and
  `/vector-index/rebuild` use `ArtifactVectorIndexBuilder.build_into(...,
  archive_id=None)` as with SQLite; metadata `vector_index.backend` is
  `hnsw` (SQLite remains `sqlite`, disabled default metadata unchanged),
  `Runtime.vector_index_backend`/`hnsw_index_path` exposed, capabilities
  `vector_index`/`archives.vector_index` follow active backend, rebuild keeps
  `backend`/directory `path`; HNSW persists in directory and reopens; HNSW
  tuning args/env `hnsw_m`/`HELLEN_HNSW_M` (default 16, min 2),
  `hnsw_ef_construction`/`HELLEN_HNSW_EF_CONSTRUCTION` (default 200, min 1),
  `hnsw_ef_search`/`HELLEN_HNSW_EF_SEARCH` (default 50, min 1),
  `hnsw_exact_scan_threshold`/`HELLEN_HNSW_EXACT_SCAN_THRESHOLD` (default
  256, min 0) validated at Runtime init (explicit args require int, env
  strings parsed) and passed to `HnswVectorIndex(...)`; tuning without
  `hnsw_index_path` fails fast `ValueError` (explicit `None` clears env
  setting); metadata `vector_index` for HNSW includes flattened
  `hnsw_m/hnsw_ef_construction/hnsw_ef_search/hnsw_exact_scan_threshold` and
  nested `hnsw` defaults/effective values, preserved across rebuild/live
  updates; capability `vector_index.hnsw` when active; default SQLite/disabled
  metadata unchanged;
- live vector index rebuild:
  `POST /api/v1/vector-index/rebuild` (scope `settings.write` — fixed choice;
  archive.write/read/sessions → 403; non-POST 405); rebuilds the configured
  `SqliteVectorIndex` in place from current storage artifacts via
  `ArtifactVectorIndexBuilder.build_into(index, archive_id=None,
  on_error='skip')` so newly added embeddings become visible in
  `/archives/{id}/similar` without restart; disabled vector index → 409
  `vector_index_disabled`; rebuild failure/unavailable index → 503
  `vector_index_unavailable`; invalid configured paths still fail fast at
  startup with `ValueError`; safe response includes
  `enabled/path/entries/models/model_keys/archives/backend` plus rebuild
  counters `rebuilt/scanned/indexed/skipped/skipped_count/warnings/
  warnings_count` and nested `rebuild`; updates shared
  `vector_index` metadata in `/capabilities`, `RuntimeInfo`, and runtime
  properties;
- optional persistent vector index (`vector_index_path` Runtime arg, env
  `HELLEN_VECTOR_INDEX_PATH`, CLI `--vector-index PATH|none`; default `None` =
  legacy storage-only similarity): when configured, Runtime opens
  `SqliteVectorIndex` via `StorageResolver.make_sqlite_vector_index`, fills it
  at bootstrap via `ArtifactVectorIndexBuilder.build_into(index,
  archive_id=None)` from storage embedding artifacts (bad/orphan artifacts
  skipped), and uses it in `POST /archives/{id}/similar`: index search scoped
  by archive/model/k/min_score; hits resolve `object_id`/`object_kind` binding
  against visible entities in the requested archive (missing/foreign/deleted/
  kind-mismatched bindings skipped; all-invalid results or unavailable/closed
  index fall back to `storage.similar_to`); entity-bound mode/exclude_source
  work identically; index is closed on `Runtime.stop`; metadata/capabilities
  expose `vector_index` `{enabled, path, entries, models, model_keys,
  archives, backend}` (also in `/api/v1/capabilities`, config and ready JSON;
  capabilities include `vector_index`/`archives.vector_index` when enabled);
  invalid configured paths fail fast with `ValueError`; index rebuilds from
  storage on every start and persists in SQLite across reopen;
- entity-bound similarity:
  `POST /api/v1/archives/{archive_id}/similar` (and `/similarity`) accepts
  either `{"vector": [...], "model": "provider@version"}` or
  `{"entity_id": "..."}`; entity mode looks up a visible entity in the
  requested archive, selects its embedding artifact role `embedding` (preferred)
  or `embedding:*`, reads artifact bytes via storage, derives model key from
  `DerivedBy` (`plugin@version`), decodes float32 and calls the same
  `similar_to`; optional `model` must match derived key (`409 model_mismatch`),
  `exclude_source` defaults to `true` for entity mode (pass `false` for exact
  parity with vector queries); missing/foreign/deleted entity → 404
  `entity_not_found`, missing embedding bytes/role → 409 `embedding_missing`,
  missing derivation → 409 `embedding_model_missing`, binary/nonfinite/zero →
  400 `invalid_embedding`, dimension mismatch → 400; k/min_score and response
  hits shape are unchanged;
- similarity search:
  `POST /api/v1/archives/{archive_id}/similar` (alias `/similarity`; scope
  `archive.read` even though POST); body `vector` (non-empty finite list,
  non-zero), `model` (`validate_model_key`, e.g. `clip@1`), optional `k`
  (default 10, effective capped at 100), optional `min_score` (finite
  [-1, 1]); uses raw runtime `storage.similar_to(...)` exact search scoped to
  requested archive id (not session_engine); reserved `hellen.catalog` and
  missing archives -> 404; invalid payload -> 400; response:
  `archive_id/hits/items/count/model/k`, hit fields only
  `id/archive_id/score` (no vector/artifacts/derivation); model and archive
  scopes isolate hits, same raw id across archives stays unambiguous; capability
  `archives.similarity`;
- archive bundle export/import:
  `GET /api/v1/archives/{archive_id}/export` (scope `archive.read`;
  `ArchiveBundle.export` JSON containing format/version/source archive_id/
  schema/all entities incl. tombstones/artifact bytes base64; reserved
  `hellen.catalog`, missing archive, invalid id → 404/400);
  `POST /api/v1/archives/import` (scope `archive.write`; body is either a
  direct bundle or wrapper `{"bundle": <bundle>, "target_archive_id": "..."}`
  / `archive_id`/`target`; target may also be query `?target_archive_id=`/
  `?archive_id=`/`?target=`; conflicting/missing target → 400); imports via
  `ArchiveBundle.import_bundle(bundle, target)` so same-archive refs remap to
  target, external refs stay preserved, timestamps/tombstones/artifacts/
  schema are carried; target must be empty (409 `archive_not_empty`), invalid
  bundle/collision → 400/409, reserved target → 404 `archive_not_found`, no
  partial writes (bundle preflight/rollback); success 201 returns summary
  `archive_id`/`target_archive_id`/`source_archive_id`/entity_count/
  tombstone_count/artifact_count/remapped_reference_count/
  preserved_external_reference_count + `card` safe payload; on success import
  creates a catalog card for target (emits `archive.card.created`):
  metadata copied from source card when present (title/description/
  primary_type_id/type_version/owner/tags/favorite/icon/color), otherwise
  fallback title=target id, primary_type_id=`hellen.session`, owner=principal,
  status=active, created_at/updated_at=now; card derived stats are computed
  from imported target entities using refresh semantics (object_count = active
  imported entities; storage_bytes = sum of unique artifact ref sizes of those
  active entities via storage.get_artifact, missing artifacts skipped) instead
  of hardcoded 0/0; if import fails no card
  remains; card-create conflict (e.g. target card already exists or duplicate
  empty import) rolls back imported target entities/new artifacts/schema and
  returns 409 `archive_conflict`; target reserved/missing archive rules
  unchanged;
- derived stats refresh:
  `POST /api/v1/archives/{archive_id}/stats/refresh` (scope `archive.write`;
  optional body/query `expected_rev` CAS); uses scoped `ArchiveEngine` over
  shared catalog storage/registry to count non-deleted entities and sum sizes
  of unique artifact refs via runtime `storage.get_artifact` (dedup by
  content_hash, missing artifacts skipped), then `ArchiveCatalog.update_stats`
  CAS and returns safe card payload (`card`/`archive` aliases + `rev`) and
  emits `archive.card.stats_updated`; reserved `hellen.catalog`/missing
  archive/card -> 404, empty archive with card -> 409 `archive_empty`, stale
  CAS -> 409 `archive_conflict`, invalid payload -> 400;
- safe metadata `archives`/`archive_catalog` (enabled, catalog id, card kind,
  scopes, filters/sort fields/operations; no card data/secrets) is exposed in
  `RuntimeInfo`, ready JSON, `/api/v1/capabilities` and `config`; capability
  `archives.catalog`;
- archive scopes are isolated on one shared storage/registry: `session_engine`
  uses configured session archive (`archive_id`, default `legacy`) for
  AgentRuntime/AgentStore/sessions and `/api/v1/entities` (`ArchiveApi`), while
  `catalog_engine` always uses reserved `hellen.catalog` for
  `/api/v1/archives`/cards; legacy sessions remain visible by default, new
  sessions land in configured session archive, catalog cards never appear in
  `/api/v1/entities`; both engines share the same manifests/schema (session
  and catalog axes coexist);
- session archive configuration: `HELLEN_ARCHIVE_ID` / `--archive-id` /
  `Runtime(archive_id=...)` (default `legacy`; explicit Runtime/CLI arg > env >
  default); ids validated through Agora `ArchiveId`, reserved `hellen.catalog`
  rejected (`ArchiveValidationError`); `archives.session_archive_id` in safe
  metadata/ready/capabilities/config reflects the effective configured id;
  existing scope data is isolated per id (legacy default remains backward
  compatible), cards stay in `hellen.catalog`;
- safe idempotent one-time migration on bootstrap moves non-`archive_card`
  entities found in `hellen.catalog` (bug-era regression data) to `legacy` in
  one atomic `bulk_upsert` batch before deleting the source copies; existing
  legacy entities are never overwritten (content conflict keeps legacy and
  leaves the catalog copy untouched for manual inspection), cards stay in
  `hellen.catalog`; migration is a no-op after successful move;
- cards persist in runtime archive storage across Runtime reopen;
- successful mutations publish events through the existing runtime event bus:
  `archive.card.created`, `archive.card.updated`, `archive.card.deleted`,
  `archive.card.restored`, `archive.card.stats_updated`; safe payload contains
  only `archive_id/title/type_id/status/owner/favorite/rev/object_count/
  storage_bytes` (no description/tags/icon/facets/secrets); failed 4xx
  operations publish no event, and reopen does not replay old events.

## Range/owner dynamic summaries

Runtime exposes public harness `write_summary` / `summaries` (dyn archive) as:

```text
POST /api/v1/sessions/{id}/summaries/range
GET  /api/v1/sessions/{id}/summaries?owner=shared|participant:<id>
```

- range write accepts `start_turn_id`, `end_turn_id`, `text`, optional
  `owner`, `status`, `supersedes`; invalid fields/status/range/overlap/
  supersedes/static session → 400; unknown session → 404; unknown owner
  participant → 404 `participant_not_found`;
- owner defaults to `shared`; for writes `participant:<id>` must be an
  existing active agent (unknown → 404 `participant_not_found`; user →
  400 `participant_not_agent`; disabled → 400 `participant_disabled`);
  read list/get filters remain existence-only and allow disabled/user
  owners; `supersedes` must exist and belong to the same owner;
- `GET /summaries` returns all dyn summaries; `?owner=shared` or
  `?owner=participant:<id>` filters via harness `list_dyn` exact-owner
  semantics; payload includes owner, range/coverage, status, supersedes,
  turn ids and created_at;
- summaries are archive-persisted and survive Runtime reopen;
- `POST /turns/{turn_id}/regenerate` now runs through harness ToolLoop when
  configured (persisted tool steps, usage and tool loop metadata in
  ChatResult/response) and keeps the legacy responder path when no tool loop
  is present.

## LSP server (opt-in)

Runtime supports one explicit stdio language server via:

- `Runtime(lsp_server=...)` or `Runtime(lsp_config=...)` (mapping,
  `LspServerConfig`, `LspQueryTool`, JSON string or file path);
- env `HELLEN_LSP_CONFIG` (JSON string or file path);
- CLI `--lsp-config JSON|PATH` (alias `--lsp-server`).

Config fields: `command` (required; string or argv list), `args`, `env`, `cwd`,
`root`, `timeout`/`timeout_s`, `language_id`/`languageId` (plus optional
`server_id`/`name`/`id` default `lsp`, `initialization_options`,
`max_message_bytes`).

- validation rejects unknown fields, missing/invalid command, non-string
  args/env values, invalid timeout/language_id/paths/options and conflicting
  aliases with `LspConfigError`;
- runtime constructs `LspQueryTool` and passes it as `lsp_config`/`lsp_server`
  to `build_runtime`; tool `lsp.query` is registered (scope `lsp.read`,
  read-only);
- capability `lsp`/`lsp.query`; safe metadata (`RuntimeInfo.lsp`,
  `lsp_server`, ready JSON, `/api/v1/capabilities`) exposes only
  `server_id`, `language_id`, `timeout_s`, `root`, `cwd` and tool names —
  never `command`, `args`, `env`, options or secrets;
- LSP is strictly opt-in; unconfigured runtime has no `lsp.query` tool or
  capability; unavailable root/command fails closed as tool error
  `unavailable`, without starting a process;
- `Runtime.stop()` closes `LspQueryTool` (LSP shutdown/exit and process
  cleanup); reopening starts a fresh server process.

## Agent invocation (`agent.invoke`)

Runtime wires the harness `agent.invoke` tool to a durable invocation queue and
parallel participant-lane scheduler (`ParticipantInvocationService`):

- invoker validates target participant is an active agent, optional from
  participant is active agent in the same session, and session exists;
  disabled/unknown/loop/max-hops rejections return `ok=false` with
  `error_code` (`participant_disabled`, `participant_not_found`,
  `invocation_loop`, `invocation_max_hops`, ...);
- accepted invocation is persisted atomically in
  `<data_dir>/participant_invocations.json` and returns immediately with
  `invocation_id`, `status=queued`, `from_participant_id`,
  `target_participant_id`, `hop`, `chain`, `parent_invocation_id`;
  invoker never calls `send` inside the active run lease;
- metadata is safely stored with sensitive keys
  (`secret`/`token`/`password`/`api_key`/...) replaced by `<redacted>` and
  non-JSON values/over-deep values neutralized;
- scheduler uses `exchange_id = invocation_id` as deterministic idempotency
  key; `exchange_id` is persisted before target `send`, and before sending it
  checks archive history for existing exchange turns. A crash after send but
  before `mark_completed` recovers as completed from existing user/agent
  turns without duplicating shared timeline; a partial exchange (user turn
  only) fails as `invocation_partial_exchange` instead of duplicating;
- task-scoped current run context (`current_run_context.bind/reset/get`,
  `bind_current_run_context`/`reset_current_run_context`/
  `get_current_run_context`) carries `InboxRunContext` with
  `session_id/participant_id/run_id/invocation_id/hop/chain/parent/root`;
  invocation tasks bind their marked invocation context around
  `agent.send` and reset in `finally`; nested `invoke()` derives
  `from_id/chain/hop/parent/root` from the current task context (not
  no-arg active lane selection); `InboxInputSource.pending_inputs` prefers
  matching-session current context and otherwise falls back to
  `active(session_id)`; session send/regenerate bind their tracker context,
  and `SessionServiceApi.stream` binds the tracker context per async-generator
  iteration (reset before each yield/finally, safe for early close/cancel),
  so nested `agent.invoke` and targeted inbox in stream participant lanes see
  the right context while default/legacy stream behavior is unchanged;
- scheduler tracks active invocation tasks per session/participant lane via
  `InboxRunTracker`: each queued invocation attempts
  `try_begin(session_id, target_participant_id)`; different participant lanes
  run concurrently in separate tasks, the same participant lane is
  sequential, and default session-level lane (`participant_id=None`) conflicts
  with any participant lane until released; tasks are not awaited inside the
  scheduler loop (invocation runs via public harness `AgentRuntime.send`,
  preserving shared timeline response and storing invocation/from/target/hop
  metadata + turn/exchange ids); active tasks are tracked and `stop()`
  cancels/awaits them, marks running invocations failed with
  `invocation_cancelled`, and always ends the lane run_id in `finally`;
- `running` items are requeued on Runtime reopen (crash recovery); max hops
  uses separate `Runtime(max_invocation_hops=...)` setting, falling back to
  `max_agent_depth` (default cap 4);
- API:
  - `GET /api/v1/sessions/{id}/invocations[?status=...]`
  - `GET /api/v1/sessions/{id}/participants/invocations`
  - `GET /api/v1/sessions/{id}/invocations/{invocation_id}`
  - `GET /api/v1/invocations[?session_id=...&status=...]`
- SSE events:
  - `session.participant.invocation.queued`
  - `session.participant.invocation.started`
  - `session.participant.invocation.completed`
  - `session.participant.invocation.failed`.

## No-workspace sessions (`cwd=null`)

`POST /api/v1/sessions` accepts optional/`null` `cwd` (omitted or JSON null)
and passes `cwd=None` to harness `SessionService.create_session`; non-string,
empty, or whitespace-only `cwd` is rejected with 400 `bad_request`. Session
payload/detail/list return `"cwd": null`; message send, history/line/read,
regenerate, topics/topic move/pin, and reopen all work for no-workspace
sessions (harness handles rootless prompt/tool contexts). Role/tool approvals
for `cwd=None` are exposed through `/api/v1/approvals` with `"cwd": null` and
matching approval flows work.

Fail-closed behavior when a session has no cwd:

- workspace endpoints (`GET workspace`, `GET/PUT/DELETE workspace/file`,
  `POST workspace/move`) return safe 400 `workspace_root_invalid` without
  touching the filesystem;
- session-scoped shell job endpoints (list/get/output/kill/input/resize/
  termios, including PTY control) return 409
  `session_workspace_unavailable` (`shell jobs require a session workspace
  cwd`); rootless shell/workspace tools remain fail-closed in harness tool
  contexts;
- agent scope validation rejects explicit cwd for a no-workspace parent
  session (`policy_denied` 403) while no-cwd child requests preserve
  `cwd=null`.

## Role archive access policy

Role APIs expose harness `ArchiveAccessPolicy` on role payloads:

```text
POST /api/v1/roles
GET  /api/v1/roles
GET  /api/v1/roles/{id}
PUT  /api/v1/roles/{id}
```

- `archive_policy` accepts a JSON object (or `null`) with strict harness DTO
  validation of fields:
  `character_id`, `character_ref`, `allowed_archive_ids`, `allowed_kinds`,
  `read_mode`, `write_mode`;
- modes: `read_mode=all|shared_related|kind_filter`,
  `write_mode=all|edit_own|append_clarification|approval_only`;
- validation is strict (400 `bad_request`): unknown fields, non-object policy,
  wrong types, upper-case/whitespace values, wildcards (`*`/`?`), duplicate
  tokens/lists, invalid modes; legacy roles without policy return
  `"archive_policy": null`;
- role payloads include safe canonical policy dict
  (`character_id/character_ref/allowed_archive_ids/allowed_kinds/read_mode/
  write_mode`) or `null`;
- update without `archive_policy` preserves the existing policy; explicit
  `"archive_policy": null` clears it; policy persists through reopen via
  Agora role facets and is used by harness `profile_from_entity` for
  sessions;
- session payloads expose effective `archive_policy` at top-level and include
  it in `profile.archive_policy` when present; explicit session profile
  `archive_policy` is supported with the same strict validation; sessions
  with a character role work with `cwd=null` (no-workspace), and profile
  policy survives reopen;
- role detail GET returns 404 `role_not_found`; list/detail require
  `roles.read` or `sessions.read`, create/update require `roles.write`.

## Session topics and pinning

Runtime exposes harness `ArchiveSessionStore` topic/pinning methods over the
session archive (scope `sessions.read` for GET, `sessions.write` for
mutations; session archive allowlist enforced consistently; unsupported
methods 405; validation 400; missing topic/session 404; duplicate topic 409):

```text
GET    /api/v1/session-topics
POST   /api/v1/session-topics
GET    /api/v1/session-topics/{id}
PATCH  /api/v1/session-topics/{id}
DELETE /api/v1/session-topics/{id}
POST   /api/v1/session-topics/{id}/pin      {pin_order?: int|null}
POST   /api/v1/session-topics/{id}/unpin
POST   /api/v1/sessions/{id}/topic          {topic_id: <id>|null|"unsorted"}
POST   /api/v1/sessions/{id}/pin            {pin_order?: int|null}
POST   /api/v1/sessions/{id}/unpin
GET    /api/v1/sessions?topic=<id|unsorted>&pinned=true|false
```

- topic create accepts optional `topic_id`/`id`, `title` (required),
  `description`, `icon`, `color`, `pinned`, `pin_order`, `order`; PATCH updates
  any subset; topic payloads expose safe `id/topic_id/title/description/icon/
  color/pinned/pin_order/order/created_at/updated_at`;
- `pin` assigns explicit `pin_order` or auto max peer order + 1; `unpin`
  clears pinned/pin_order; PATCH `pinned`/`pin_order` supported too;
- delete tombstones the topic and moves its sessions to Unsorted
  (`topic_id=null`) while preserving session pinned/pin_order; deleted topic
  is no longer gettable/listable;
- session create accepts optional `topic_id` (missing topic → 404 before
  session creation; `null`/`"unsorted"` stays unsorted); session payloads
  include `topic_id`, `pinned`, `pin_order`;
- session list filters `topic=<id|unsorted>` and `pinned=true|false`
  (combined with `project`/`role`); conflicting/invalid query values →
  400; unknown topic filter → empty list;
- topic/session pin operations persist through reopen; archive allowlist and
  master/restricted token checks match existing session API.

## Session participants (ADR-0011)

Runtime exposes archive-backed participant management (capability
`sessions.participants`):

```text
GET    /api/v1/sessions/{id}/participants[?include_implicit=false]
POST   /api/v1/sessions/{id}/participants
GET    /api/v1/sessions/{id}/participants/{participant_id}
PATCH  /api/v1/sessions/{id}/participants/{participant_id}
PUT    /api/v1/sessions/{id}/participants/{participant_id}
```

- legacy session without explicit participants returns implicit active
  `user` participant; once explicit participants exist, explicit list wins;
- participant fields: `participant_id`, `kind=user|agent`, `display_name`,
  optional `role_id`, `profile_key`, `metadata`, `status=active|disabled`;
- PATCH/PUT update status and/or metadata through the public harness
  `AgentRuntime.update_participant(status=..., metadata=...)` API; duplicate
  participant ids in a session return 409 `participant_exists`;
  missing/cross-session participants return 404; validation errors 400;
- `POST /api/v1/sessions` accepts optional `participants` list passthrough;
- metadata redaction is owned by harness (`append_participant` /
  `update_participant`): secret/token/password/api_key-like keys are replaced
  with `<redacted>` before storage and returned sanitized;
- participant records persist in archive and survive Runtime restart.

## Tool plugin archive-type gating (runtime diagnostics)

Runtime builds `available_archive_types` (`canonical_type -> version`) from
Agora `ArchiveTypeRegistry.available` (only registered/enabled manifests,
e.g. `{"hellen.session": "1"}`) and passes it to
`build_runtime(..., available_archive_types=...)` whenever plugin mode is
active (default discovery or configured plugin/tool components), so harness
`ToolRegistry` enforces `ToolManifest.requires_archive_types`:

- tool plugins whose required archive type is available and version-compatible
  register normally; plugins without requirements work independently;
- missing archive type, version mismatch, or disabled archive type reject only
  the affected tool plugin — runtime starts normally and other tools work;
- safe diagnostics `tool_plugins` exposed in `RuntimeInfo`, ready JSON,
  `/api/v1/capabilities` top-level/config, and `Runtime.tool_plugins_metadata`:
  `available` (`{name, tools}`), `rejected` (`{name, reason}`),
  `available_names`, `rejected_names`, `available_archive_types`, `counts`;
  reasons are sanitized/truncated (import/factory/invalid-manifest details
  reduced to safe categories, no secrets/error payloads);
- `available_archive_types` also exposed on `RuntimeInfo`/ready/capabilities
  and `Runtime.available_archive_types`;
- capability `tool_plugins` advertised; legacy responder-only runtime without
  plugin components keeps `tool_loop=None` (archive-type map is not passed to
  avoid switching legacy path into plugin mode);

## First-party hellen-notes / hellen-media plugins (archive types + tools)

`hellen-notes` (`hellen-notes==0.1.0`, editable `../hellen-notes`) and
`hellen-media` (`hellen-media==0.1.0`, editable `../hellen-media`) are wired
as runtime dependencies, so a normal `uv sync` installs their
`hellen.archive.type` / `hellen.tool` entry points:

- `hellen-notes`: archive type `hellen.notes` (`hellen_notes:manifest`, v1),
  tool plugin `hellen.notes.tools` (`hellen_notes.tools:PLUGIN`);
- `hellen-media`: archive type `hellen.media` (`hellen_media:manifest`, v1),
  tool plugin `hellen.media.tools` (`hellen_media.tools:PLUGIN`), registering
  `media.find`, `media.read`, `media.import` (gated by
  `hellen.media>=1,<2`);
- `available_archive_types` from `ArchiveTypeRegistry` contains
  `hellen.session: "1"`, `hellen.notes: "1"`, `hellen.media: "1"` when
  installed; runtime `tools`, ready payload, `/api/v1/capabilities` and
  `tool_plugins.available` reflect notes/media tool plugins and their tools
  (no rejected diagnostics for them);
- `hellen-notes` specifics:

- Agora `ArchiveTypeRegistry` discovers `hellen.notes` manifest (version `1`)
  and registers its `hellen.notes.template/note/link` kinds/axes in the
  runtime archive engine; `available_archive_types` includes
  `hellen.notes: "1"` alongside `hellen.session: "1"`;
- harness `ToolRegistry` discovers `hellen.notes.tools`; archive-type gating
  passes (`hellen.notes>=1,<2`) and registers `notes.find`, `notes.read`,
  `notes.list_templates`, `notes.create`, `notes.update` in runtime
  `tools`, `tool_plugins.available` (`{name: "hellen.notes.tools", tools:
  [...]}`), ready payload and `/api/v1/capabilities`;
- notes tools are callable through runtime registry handlers when provided
  `archive_engine`/`archive_storage` in `ToolContext.metadata` (or a bound
  `NotesTools` engine); notes entities live in the session archive;
- media tools (`media.find`, `media.read`, `media.import`) are callable
  through runtime registry handlers with the same `archive_engine`/
  `archive_storage` context metadata; `media.import` supports dry-run and
  apply (copy/reference/deduplicate) workspace-contained media directories,
  `media.find`/`media.read` expose safe media facets/artifact metadata and
  entities use `hellen.media.photo`/`hellen.media.video` kinds;
- if a plugin package is not installed (optional test environments), its tests
  skip; runtime itself still starts with builtin archive type/tools;
- packaged onefile sidecar: `hellen-runtime.spec` and
  `scripts/build-sidecar.sh` include both `hellen_notes` and `hellen_media`
  (`collect_all`/`--paths`) plus PyInstaller metadata
  (`copy_metadata('hellen-notes')`, `copy_metadata('hellen-media')` /
  `--copy-metadata ...`), so frozen runtime discovers all entry points;
  packaged smoke test asserts `available_archive_types` has `hellen.session`,
  `hellen.notes`, `hellen.media`, `notes.*`/`media.*` tools are listed, and
  `tool_plugins` shows both plugins as available (skips when
  `dist/hellen-runtime` has not been built);
- fresh `uv sync` does not install optional harness/tool packages
  (`hnswlib`, `numpy`, `h2`, `hpack`, `hyperframe`); dev environments that
  need real HNSW/HTTP2 tests or spec `collect_all` must install them
  separately (after `uv sync --extra dev --extra build`, reinstall optional
  packages if needed); packaged `scripts/build-sidecar.sh` does not collect
  those optional packages.

## Mixed tool and user-input steps

Runtime API serializes archive steps polymorphically:

- tool steps carry `kind: "tool_call"` (or `tool_result`) plus
  tool call/result/status/error fields;
- immutable user-input steps carry `kind: "user_input"`, `message_id`,
  `inbox_id`, `actor`, `text`, `input`, `attachments`, `status` and optional
  owner/exchange ids.

`/steps`, `/history`, `/line`, ChatResult (`agent_turn.steps` / `steps`) and
stream tool events preserve mixed ordering. Append a user-input step:

```bash
curl -X POST "$API/api/v1/sessions/$SESSION/turns/$TURN/user-input" \
  -H "Authorization: Bearer $TOKEN" -H "X-Hellen-Api: 1" \
  -H "Content-Type: application/json" \
  -d '{"message_id":"m1","text":"injected","inbox_id":"inbox-1"}'
```

Aliases: `POST /api/v1/sessions/{id}/user-input` with `turn_id` in body,
`POST /api/v1/sessions/{id}/user-inputs`, `GET .../user-inputs?turn_id=...`;
Runtime also exposes `append_user_input()` / `user_inputs()` passthroughs.

## Durable tool audit log (opt-in)

Tool audit events can be persisted as append-only JSONL:

```bash
HELLEN_TOOL_AUDIT_LOG=~/.local/share/hellen/tool_audit.jsonl \
HELLEN_TOOL_AUDIT_MAX_BYTES=10485760 \
HELLEN_TOOL_AUDIT_MAX_FILES=5 \
uv run python -m hellen_runtime
```

or via Runtime/CLI:

```python
Runtime(
    data_dir,
    tool_audit_log=data_dir / "tool_audit.jsonl",
    tool_audit_max_bytes=10 * 1024 * 1024,
    tool_audit_max_files=5,
)
```

```bash
uv run python -m hellen_runtime --tool-audit-log /path/tool_audit.jsonl
```

- events include call/tool/actor/decision/reason/input_hash/input_redacted,
  status/error_code, `at`/`recorded_at` timestamps;
- append writes are locked, single-line and fsynced; rotation keeps bounded
  `max_files` backups (`<name>.1`, ...);
- raw tool arguments/output/error are not logged; `input_redacted` comes from
  harness redaction; secrets are not exposed in metadata/capabilities;
- `Runtime.stop()` does not need explicit sink close (writes are durable per
  event); sink supports sync call, `await sink.record(event)` and
  `await sink.arecord(event)`;
- runtime metadata `tool_audit`/`audit`, path and capability `tool.audit` are
  exposed in RuntimeInfo/ready JSON/`/api/v1/capabilities` and `config`.

## Browser and MCP (opt-in)

Browser tools are disabled by default. Enable them with an allowlist:

```python
Runtime(
    data_dir,
    browser_allowed_domains="example.com,*.example.org",
    browser_allow_private=False,  # test-only opt-in
)
```

or env:

```bash
HELLEN_BROWSER_ALLOWED_DOMAINS="example.com,*.example.org" \
HELLEN_BROWSER_ALLOW_PRIVATE=0 \
uv run python -m hellen_runtime
```

- `allowed_domains` is a comma-list; default deny-all when browser is enabled
  with an empty allowlist;
- `HELLEN_BROWSER_ALLOW_PRIVATE` / `browser_allow_private` is a test-only
  opt-in and does not bypass the domain allowlist;
- `browser.*` tools register when browser is enabled; availability is checked
  lazily at call time and unavailable browser fails closed as
  `browser_unavailable`.

MCP servers are also opt-in and configured through Runtime arg or env
(`HELLEN_MCP_SERVERS`, JSON string or path to JSON file):

```json
[
  {
    "server_id": "demo",
    "command": ["python", "server.py"],
    "args": [],
    "env": {"TOKEN": "..."},
    "cwd": "/path",
    "allowed": true,
    "timeout": 5
  }
]
```

- `Runtime(..., mcp_servers=[...] or "/path/to/mcp.json")` accepts mappings,
  config files/env JSON and `McpServerConfig` objects;
- transport `stdio|http|https` (aliases `type`/`streamable-http`/...),
  `url` or `endpoint` (required for HTTP), `headers`, `bearer_token`
  (aliases `bearer`/`auth_token`/`token`) and `max_redirects` (0..20) are
  supported; HTTP URLs must be absolute http(s), headers/values/tokens are
  validated against control chars, and stdio rejects HTTP-only fields;
- `allowed` is fail-closed: omitted/false servers are denied before process
  spawn / HTTP connect (`McpServerNotAllowedError`);
- config/env values are never exposed in metadata; safe server metadata
  (`server_id`, `allowed`, `timeout_s`) is published for stdio, and HTTP adds
  `transport`, sanitized `url` (query/userinfo redacted) and `max_redirects`;
  headers/bearer tokens/env/query secrets are never published;
- mixed stdio+HTTP configs discover and call tools; `Runtime.stop()` closes
  MCP adapters/browser tools via registry cleanup (HTTP DELETE session, stdio
  process termination).

## Blob inventory and GC

Blob store exposes safe inventory and garbage collection endpoints:

- `GET /api/v1/blobs/stats` requires `blobs.read` and returns
  `{"count": N, "total_bytes": N, "limits": {"max_blob_size", "max_total_size", "max_blobs"}}`;
- `POST /api/v1/blobs/gc` requires `blobs.write` (or `blobs.admin`/`admin`)
  and accepts optional `protected_hashes` (list of canonical lowercase sha256)
  and `dry_run` (bool, **default true**);
- dry-run returns candidate counts without deleting; real deletion only happens
  with explicit `"dry_run": false`; protected hashes are always skipped;
- invalid body/hash/dry_run and unknown fields return 400 `bad_request`;
  dry_run non-bool is rejected;
- capabilities include `blobs.stats`/`blobs.gc`; safe metadata `blobs`
  (`enabled`, `max_blob_bytes`, `gc_default_dry_run`, `gc_requires_scope`,
  `gc_admin_scope`) is exposed in `RuntimeInfo`, ready JSON and
  `/api/v1/capabilities`/`config`;
- FileBlobStore stats/GC persist across reopen; MemoryBlobStore works over the
  same API surface.

## Tool result spill artifacts

Runtime wires a private blob-backed spill sink for truncated tool results:

- full `ToolResult` JSON (`call_id`, `name`, `ok`, `output`, `error`,
  `status`, `error_code`) is stored as `application/json` in the runtime
  `blob_store` and the model copy receives `spill_ref` / `spill` = BlobRef dict
  `{sha256, media_type, size}`;
- the full ToolResult/step stays unchanged in archive/history/API; only the
  model-facing truncated copy contains preview + `spill_ref`;
- `spill_sink` is passed to `build_runtime` only when runtime blob storage is
  available and `max_result_tokens` is not `None`/off; with `None`/off or
  without runtime blob store no spill sink is installed;
- spill failure (quota/put error) is best-effort: model copy gets
  `spill_failed`/`spill_error`, full archive step remains and the tool call
  still completes;
- capabilities include `spill` / `tool.spill` / `tool_result.spill`; safe
  metadata `spill` (`enabled`, `storage`, `private`, `media_type`,
  `max_result_tokens`, `error_fallback`, `content_addressed`) is exposed in
  `RuntimeInfo`, ready JSON and `/api/v1/capabilities`/`config`; no secrets;
- spill blob persists across reopen; full archive step and BlobStore ref stay
  readable.

## Desktop runtime backend (opt-in)

`Runtime(..., desktop_backend=backend)` accepts an optional
`DesktopBackend` protocol object (harness `hellen_harness.psi.contracts.beta`).
It is passed to `build_runtime(desktop_backend=...)`, switching plugin mode on
and registering the `desktop.*` tool family:

```text
desktop.list_windows   (desktop.read)
desktop.screenshot    (desktop.read, requires_approval)
desktop.click/type/key (desktop.input, requires_approval)
```

- default is **off**: no backend is created, `UnavailableDesktopBackend` is
  **not** instantiated/registered, no `desktop.*` tools exist, and metadata is
  `{"enabled": false, "backend": null, "tools": []}`; capabilities omit
  `desktop`;
- when configured: capabilities include `desktop`; metadata
  `info.desktop`/`ready["desktop"]` has `enabled`, safe backend class name
  (`backend`) and `tools` names; `info.desktop_enabled` /
  `desktop_backend` mirror it; no backend repr/attributes/secrets are exposed;
- screenshot returns a PNG `BlobRef` via runtime private blob store; owner is
  scoped by `desktop_owner`/`owner` metadata or `actor:session`; approval is
  enforced by the runtime tool dispatcher (`desktop.screenshot` and input tools
  require approval);
- passing `UnavailableDesktopBackend()` explicitly registers desktop tools
  that fail closed with `desktop_unavailable`;
- `Runtime.stop()` closes the tool registry/DesktopTool and calls backend
  cleanup (`backend.close()`); reopen without a backend stays default off.

## MCP OAuth runtime config

`mcp_servers` supports `oauth` / `oauth_config` for HTTP(S) servers (mutually
exclusive with `bearer_token` and forbidden on stdio):

```json
{
  "server_id": "remote",
  "transport": "http",
  "url": "https://mcp.example/mcp",
  "allowed": true,
  "oauth": {
    "client_id": "...",
    "client_secret": "...",
    "token_url": "https://auth.example/token",
    "scopes": ["read"],
    "refresh_token": "...",
    "access_token": "...",
    "expiry": "2030-01-01T00:00:00Z",
    "leeway": 30,
    "token_headers": {"X-Token-Header": "..."},
    "grant_type": "client_credentials"
  }
}
```

Aliases supported: `clientId`, `clientSecret`, `tokenUrl`, `token_endpoint`,
`tokenEndpoint`, `scope`, `refreshToken`, `accessToken`, `expires_at`,
`expiresAt`, `tokenHeaders`, `grantType`. Config validates URLs, secrets,
headers, scopes, leeway, expiry and grant type; alias conflicts, unknown OAuth
fields, bearer+OAuth and stdio+OAuth are rejected (`McpConfigError`).

- Runtime creates `McpOAuthConfig`/`McpServerConfig`; harness `OAuthTokenProvider`
  fetches/refreshes tokens, retries once on MCP 401, honors expiry/leeway and
  fails closed on token errors without retry loops;
- secrets (`client_secret`, refresh/access tokens, token header values, token
  URL query) never appear in safe metadata, `info.mcp`, ready/capabilities or
  config repr; metadata exposes only safe flags (`client_auth`, `refreshable`,
  `cached_access`, `custom_headers`), scopes, grant type and sanitized URL;
- capabilities include `mcp.oauth` when an OAuth server is configured;
- `Runtime.stop()` closes OAuth MCP clients/sessions (HTTP DELETE).

## MCP TLS runtime config

Runtime `mcp_servers` supports HTTP(S) TLS fields:

```json
{
  "server_id": "remote",
  "transport": "https",
  "url": "https://mcp.example/mcp",
  "allowed": true,
  "ca_bundle": "/path/to/ca.pem",
  "tls_verify": true
}
```

Aliases: `caBundle`, `ca_file`, `cafile`; `tlsVerify`, `verify_tls`,
`verifyTls`. Validation rejects invalid types/paths/control characters, alias
conflicts, and TLS fields on stdio (`McpConfigError`). `McpServerConfig` is
created with `ca_bundle`/`tls_verify`; harness applies TLS to both MCP HTTP
client and OAuth token endpoint. `tls_verify=false` is an explicit insecure
opt-in and emits a `RuntimeWarning` (metadata `tls_insecure=true`).

Safe HTTP server metadata includes `ca_bundle` (path or null), `tls_verify`,
`tls_insecure`; capabilities include `mcp.tls` for HTTP MCP servers. Secrets
are not exposed. Invalid/missing CA bundle fails closed at TLS context creation
during MCP/OAuth discovery; a local custom CA + HTTPS OAuth MCP server works
with `ca_bundle`.

## MCP proxy runtime config

Runtime `mcp_servers` supports HTTP(S) proxy fields (aliases):

```json
{
  "server_id": "remote",
  "transport": "https",
  "url": "https://mcp.example/mcp",
  "allowed": true,
  "proxy_url": "http://user:pass@proxy.example:8080/proxy?token=..."
}
```

Aliases `proxy`, `http_proxy`, `https_proxy` are accepted; only one proxy field
may be set (multiple aliases, even equal, are rejected). Proxy URL must be an
absolute `http(s)` URL without whitespace/control chars, valid port 1..65535;
stdio + proxy is rejected (`McpConfigError`). Runtime creates `McpServerConfig`
with `proxy_url`; harness uses absolute-form HTTP requests through the proxy
and HTTP CONNECT tunnels for HTTPS targets (including OAuth-authenticated MCP
servers); proxy auth is sent only as `Proxy-Authorization`.

Safe HTTP server metadata includes sanitized `proxy_url` (userinfo/query
redacted); capabilities include `mcp.proxy`. Proxy credentials/query secrets
never appear in metadata/ready/capabilities/config repr or validation error
messages. `Runtime.stop()` closes MCP sessions through the proxy (HTTP DELETE
/ tunneled DELETE).

## Web fetch (opt-in)

`web.fetch` is disabled by default and wired to harness `WebFetchTool` +
allowlist-first `WebFetchPolicy`:

```bash
HELLEN_WEB_ALLOWED_HOSTS="example.com,sub.example.org" \
HELLEN_WEB_BLOCKED_HOSTS="blocked.example.com" \
HELLEN_WEB_MAX_BYTES=200000 \
HELLEN_WEB_TIMEOUT=30.0 \
uv run python -m hellen_runtime
```

Runtime args: `web_allowed_hosts` / `web_fetch_allowed_hosts` (comma-list or
string list; `None` disables even env; empty string/list enables with empty
allowlist), `web_blocked_hosts` / `web_fetch_blocked_hosts`,
`web_max_bytes` / `web_fetch_max_bytes`, `web_timeout` / `web_fetch_timeout`;
CLI flags `--web-allowed-hosts`, `--web-blocked-hosts`, `--web-max-bytes`,
`--web-timeout` (plus `--web-fetch-*` aliases).

- allowlisted host -> allowed without approval;
- host outside allowlist (or no/empty allowlist) -> allowed but requires
  approval (allowlist-first, not deny);
- blocked host / invalid scheme / credentials / malformed URL -> denied;
- SSRF checks, redirect validation, content-type allowlist and limits remain in
  `WebFetchTool`; tool scope is `web.read` and metadata contains no secrets;
- capabilities include `web.fetch` when enabled; safe metadata `web_fetch`
  (`enabled`, allowed/blocked hosts, max_bytes, timeout, approval_policy,
  ssrf_protection) is exposed in `RuntimeInfo`, ready JSON and
  `/api/v1/capabilities`/`config`; hosts/env config never include secrets;
- Runtime passes `web_fetch_tool`, `web_fetch_allowed_hosts` and
  `web_fetch_blocked_hosts` into `build_runtime`.

## Shell jobs HTTP API

When `shell_sandbox` is enabled, runtime exposes harness `JobManager` over
session-scoped endpoints:

- `GET /api/v1/sessions/{id}/shell-jobs?status=&owner=&participant_id=`;
- `GET /api/v1/sessions/{id}/shell-jobs/{job_id}`;
- `GET /api/v1/sessions/{id}/shell-jobs/{job_id}/output?offset=&limit=`;
- `POST /api/v1/sessions/{id}/shell-jobs/{job_id}/kill`;
- `POST /api/v1/sessions/{id}/shell-jobs/{job_id}/input` (global alias
  `POST /api/v1/shell/jobs/{job_id}/input`): body `{data?: str, eof?: bool}`
  (at least one of `data`/`eof`; unknown fields 400; `data` valid UTF-8 and
  <=1 MiB decoded bytes (`MAX_SHELL_JOB_INPUT_BYTES`, request body limit
  extended for JSON escaping); `eof` strict bool); forwards to
  `JobManager.input(session_id, owner, job_id, data, eof=...)` with
  session/owner/participant context from HTTP path/query; requires
  `sessions.write` scope like kill (readers/blobs -> 403; session archive
  allowlist preserved on both path variants); owner/session isolation via
  `owner`/`participant_id` query (foreign/wrong owner/job/session -> 404
  `not_found`); non-running job -> 409 `shell_job_not_running`;
  non-interactive/closed stdin -> 409 `shell_job_stdin_closed`; wrong method
  -> 405; response is safe job payload (`has_stdin/stdin_open/pty/status/...`,
  no stdin/stdout/stderr/input data);
- `POST /api/v1/sessions/{id}/shell-jobs/{job_id}/resize` (global alias
  `POST /api/v1/shell/jobs/{job_id}/resize`) with body `{rows, cols}` (both
  required strict ints 1..1000);
- `POST /api/v1/sessions/{id}/shell-jobs/{job_id}/termios` (global alias
  `POST /api/v1/shell/jobs/{job_id}/termios`) with body
  `{raw?, echo?, canonical?}` (bool/null, at least one non-null flag,
  unknown fields 400);
- PTY control endpoints require `sessions.write` like kill/input, preserve
  owner/participant/session/archive-allowlist isolation, forward to
  `JobManager.resize(...)` / `JobManager.termios(...)`, return safe job
  payload with PTY ack metadata (`pty`, `pty_rows`, `pty_cols`, `pty_raw`,
  `pty_backend`, no stdin/stdout/stderr/data);
- PTY control errors: 400 invalid payload/bounds/flags, 404 unknown/foreign
  job, 409 `shell_job_not_running` / `shell_job_not_pty` /
  `shell_job_pty_control_unavailable` (including script/none backend and
  closed/failed control peer), 405 non-POST; metadata `shell_jobs_api`
  lists resize/termios endpoints and scopes.

Isolation and auth:

- session path is validated; unknown session → 404 `session_not_found`;
- jobs are isolated by session **and** owner; default owner is `shared`, use
  `?owner=participant:<id>` or `?participant_id=<id>`; mismatched session/owner
  returns 404 (no existence leak);
- scopes are conservative: GET endpoints require `sessions.read`, kill requires
  `sessions.write` (master/admin token works for both);
- invalid status/owner/job_id/offset/limit → 400 `bad_request`; unknown job →
  404 `not_found`; killing non-running job → 409 `shell_job_not_running`;
  wrong method → 405; shell sandbox off → 503 `shell_jobs_unavailable`;
  input metadata endpoint/scopes included in `shell_jobs_api`.

Safe payload:

- list/get/kill expose `id/job_id/session_id/owner/status/command/cwd/exit_code/
  timed_out/truncated/error/error_code/timeout_s/max_output_bytes/timestamps`,
  never env/root or raw output;
- output endpoint returns bounded `stdout`/`stderr` with `offset`, `limit` and
  `truncated` (offset/limit slice both streams; truncation is set when output
  extends past `offset+limit`);
- capabilities include `shell.jobs.http`/`shell.jobs.api`; safe metadata
  `shell_jobs_api` (endpoints/scopes/owner/payload fields) is exposed in
  `RuntimeInfo`, ready JSON and `/api/v1/capabilities`/`config`;
- jobs are in-memory: reopen creates a fresh JobManager (old job ids → 404) and
  stop cleans up running jobs.

## Agents wait (interruptible)

`POST /api/v1/agents/{id}/wait` supports optional flags:

```json
{
  "timeout_ms": 5000,
  "interruptible": true,
  "wake_on_input": true
}
```

- without `interruptible`/`wake_on_input` legacy behavior is preserved
  (old response shape, harness `wait_agent` returns `AgentResult | None`);
- with either flag the wait returns `outcome` = `completed|timeout|interrupted`
  plus `status`, `pending`, `result`; completed returns HTTP 200, timeout and
  interrupted return HTTP 202;
- `wake_on_input` watches the parent session inbox/event
  (`session.user_input.queued`) and interrupts only the wait when a new queued
  user input appears; the subagent keeps running and repeated waits still
  receive its eventual result; per-agent seen input ids prevent the same queued
  input from interrupting repeated waits;
- `timeout_ms` / `timeout_sec` / `timeout_s` / `timeout` are validated (positive,
  capped at 60s); invalid flags/timeouts return HTTP 400 `bad_request`;
- capabilities include `agents.wait` / `agents.wait_interruptible`; safe
  metadata `agents_wait` and `agents.wait` appears in `RuntimeInfo`, ready JSON,
  `/api/v1/capabilities` and agent payloads without secrets;
- SSE publishes `agent.wait` with outcome/status/result metadata; stop resolves
  an active interruptible wait as `completed` with `stopped` status/result;
- completed results persist in AgentStore and reopen returns the persisted
  result for both interruptible and legacy waits.

## Shell sandbox (opt-in)

When `shell_sandbox` is enabled, `build_runtime` registers both `shell.exec`
and the background job tools `shell.job_start`, `shell.job_status`,
`shell.job_output`, `shell.job_kill`, `shell.job_list` (manifest
`shell.jobs`). Runtime owns a `JobManager` bound to the shared sandbox:

- capabilities include `shell.jobs` plus every `shell.job_*` tool and
  `shell.exec`; `RuntimeInfo.tools` exposes the tool specs;
- safe metadata `info.shell_jobs` (`enabled`, `manifest`, `tools`,
  `cleanup_on_stop`) and `info.shell_tools` (all shell tool names) is mirrored
  in `ready_payload`/`/api/v1/capabilities`; no command/env/secrets;
- `Runtime.stop()` closes the job manager (cancelling running jobs and
  clearing in-memory jobs) but never closes the shared sandbox backend;
- jobs are runtime-local/in-memory; reopening creates a fresh job manager
  while shell tools remain registered.

### Shell sandbox details

`shell.exec` по умолчанию не регистрируется. Включение через bubblewrap:

```bash
HELLEN_SHELL_SANDBOX=bwrap \
HELLEN_SHELL_ROOT=/path/to/workspace \
uv run python -m hellen_runtime
```

или CLI:

```bash
uv run python -m hellen_runtime \
  --shell-sandbox bwrap \
  --shell-root /path/to/workspace
```

- `HELLEN_SHELL_SANDBOX` / `--shell-sandbox`: `off` (default) или `bwrap`;
- `HELLEN_SHELL_ROOT` / `--shell-root`: optional workspace root;
- `off`/`none`/`false`/`0` отключает sandbox;
- shell controls:
  - `HELLEN_SHELL_MODE` / `--shell-mode` / `Runtime(shell_sandbox_mode=...)`:
    `read-only|workspace-write|danger-full-access`, default `workspace-write`;
  - `HELLEN_SHELL_ALLOW_DANGER_FULL_ACCESS` /
    `--shell-allow-danger-full-access` (есть
    `--no-shell-allow-danger-full-access`) /
    `Runtime(shell_allow_danger_full_access=...)`: explicit bool, default
    `false`; `danger-full-access` без явного opt-in fail-closed
    (`danger_full_access_denied` / `SandboxDangerFullAccessError`);
  - `HELLEN_SHELL_RLIMITS` JSON-объект (`cpu`/`as`/`as_mb`/`nproc`/`nofile`)
    или separate env `HELLEN_SHELL_RLIMIT_CPU/AS/NPROC/NOFILE` (также
    `HELLEN_SHELL_RLIMITS_*` / `HELLEN_SHELL_CPU/AS/NPROC/NOFILE`) /
    `--shell-rlimits JSON` / `Runtime(shell_rlimits=...)`; default
    `SandboxRlimits` (cpu=30s, as=1GiB, nproc=256, nofile=256); invalid
    JSON/types/values → `ShellConfigError`;
  - precedence: explicit Runtime/CLI args > env > defaults; controls
    передаются в `build_runtime(shell_sandbox_mode=...,
    shell_allow_danger_full_access=..., shell_rlimits=...)` (ShellExecTool /
    ShellJobsTool) и `JobManager`/`BwrapSandbox` только при включённом shell
    sandbox;
- `BwrapSandbox` получает mode/allow/rlimits и проверяет readiness probe при
  `start()`; недоступный/непрошедший probe sandbox завершает start fail-closed
  с `ShellConfigError` (`sandbox_unavailable`);
- при успешном старте `shell.exec` появляется в `tools` и capabilities;
  safe metadata `shell` (`enabled/sandbox/root/mode/allow_danger_full_access/
  rlimits/jobs/tools`) и top-level `shell_mode/shell_sandbox_mode/
  shell_allow_danger_full_access/shell_rlimits` доступны в `RuntimeInfo`,
  ready JSON, `/api/v1/capabilities` и `config`; секреты/command/env не
  логируются.

## Tool result budget

Runtime ограничивает объём tool result, передаваемый модели (полный step в
archive сохраняется):

```bash
HELLEN_TOOL_MAX_RESULT_TOKENS=4000 uv run python -m hellen_runtime
uv run python -m hellen_runtime --max-result-tokens 4000
uv run python -m hellen_runtime --max-result-tokens off
```

- default: `4000`;
- `none` / `null` / `off` (env) или `--max-result-tokens none|off` — отключить;
- значение отражается в `RuntimeInfo`, ready JSON, `/api/v1/capabilities` и
  `config.max_result_tokens`.

## Tool description generator (opt-in)

Генерация кратких описаний tool steps отключена по умолчанию. Включается
моделью из существующего model registry/provider:

```bash
HELLEN_DESCRIPTION_MODEL=provider/model \
HELLEN_DESCRIPTION_MAX_CHARS=120 \
HELLEN_DESCRIPTION_TIMEOUT=5.0 \
uv run python -m hellen_runtime
```

или CLI-аргументами:

```bash
uv run python -m hellen_runtime \
  --description-model provider/model \
  --description-max-chars 120 \
  --description-timeout 5.0
```

- `HELLEN_DESCRIPTION_MODEL` / `--description-model` — `provider/model`,
  provider id или ключ модели из registry;
- `HELLEN_DESCRIPTION_MAX_CHARS` / `--description-max-chars` — лимит символов
  (default 120);
- `HELLEN_DESCRIPTION_TIMEOUT` / `--description-timeout` — таймаут, сек
  (default 5.0);
- если модель не найдена — явная ошибка конфигурации (`configuration error`
  в CLI / `ValueError` в `Runtime`), без тихого включения;
- `/api/v1/capabilities` и ready JSON содержат `description_generator`
  metadata (`enabled`, `model`, `max_chars`, `timeout`); секреты модели не
  логируются;
- `/steps`, `/history` и SSE `message.tool_call`/`message.tool_result`
  несут `description` и `description_source`.

Настройки description generator также сохраняются в `model.json` и доступны
через `GET/PUT /api/v1/model-settings` полями:

- `description_model` (`provider/model`; `null`/пустая строка отключает);
- `description_max_chars` (positive int, default 120);
- `description_timeout` (positive number, default 5.0).

Приоритет источников: явные аргументы Runtime/CLI → env
`HELLEN_DESCRIPTION_*` → `model.json`. PUT поддерживает partial update;
изменения применяются после restart (`restart_required`/`applied` в
безопасном ответе). Если сохранённая модель не найдена в model registry,
Runtime завершается явной ошибкой конфигурации.

## Auto DynSummary generator (opt-in)

Автоматическая генерация dynamic summary отключена по умолчанию и
включается моделью из текущего model provider/registry:

```bash
HELLEN_DYN_SUMMARY_MODEL=provider/model HELLEN_DYN_SUMMARY_MAX_CHARS=800 HELLEN_DYN_SUMMARY_TIMEOUT=30.0 uv run python -m hellen_runtime
```

или CLI-аргументами:

```bash
uv run python -m hellen_runtime   --dyn-summary-model provider/model   --dyn-summary-max-chars 800   --dyn-summary-timeout 30.0
```

- `HELLEN_DYN_SUMMARY_MODEL` / `dyn_summary_model` /
  `--dyn-summary-model`: `provider/model`, provider id, ключ модели,
  `on`/`current`/`default` (текущий provider), `off`/`none` (выкл);
- `HELLEN_DYN_SUMMARY_MAX_CHARS` / `dyn_summary_max_chars` (default 800);
- `HELLEN_DYN_SUMMARY_TIMEOUT` / `dyn_summary_timeout` /
  `dyn_generator_timeout_s` (default 30.0); можно передать custom
  `dyn_generator` callable/class;
- Runtime создаёт `ModelDynSummaryGenerator`: raw turn/Steps prompt
  (`agent.history`/`agent.steps`), вызов `IModelProvider.complete`/`respond`/
  `stream`, usage из ответа, source `"model"`;
- `dyn_generator` и `dyn_generator_timeout_s` передаются в `build_runtime`;
  ошибки/таймауты generator'а не ломают turn и дают raw fallback; static и
  interrupted/incomplete turn'ы пропускаются; partial/truncated summary не
  применяется в context;
- metadata `dyn_generator`/`dyn_summary_generator`/`dyn_summary`
  (`enabled`, `model`, `max_chars`, `timeout`) доступна в `RuntimeInfo`, ready
  JSON и `/api/v1/capabilities`; секреты модели не публикуются;
- summary/usage/source сохраняются в ledger и переживают reopen.

Настройки auto DynSummary generator также сохраняются в `model.json` и
доступны через `GET/PUT /api/v1/model-settings` полями:

- `dyn_summary_model` (`provider/model`, `on`/`current`; `null`/пустая строка —
  выкл; default disabled);
- `dyn_summary_max_chars` (positive int, default 800);
- `dyn_summary_timeout` (positive finite number, default 30.0).

Приоритет источников: явные аргументы Runtime/CLI → env
`HELLEN_DYN_SUMMARY_*` → `model.json`. PUT поддерживает partial update и
clear (`null`/`""` для модели с сохранением max/time); изменения применяются
после restart (`restart_required`/`applied` в безопасном ответе). Если
сохранённая модель не найдена в model registry, Runtime завершается явной
ошибкой конфигурации; явный валидный Runtime arg может переопределить
сохранённую модель. Секреты (`api_key`) не попадают в safe metadata/API.

Настройка `tool_max_result_tokens` также сохраняется в `model.json` и
доступна через `GET/PUT /api/v1/model-settings`:

- `tool_max_result_tokens` — nullable positive int, default `4000`;
  `null` / `""` / `"off"` / `"none"` / `"null"` отключают лимит (off);
- partial PUT сохраняет остальные поля; standalone PUT только этого поля
  разрешён;
- приоритет: явный Runtime/CLI `max_result_tokens` → env
  `HELLEN_TOOL_MAX_RESULT_TOKENS` → `model.json` → default `4000`;
- изменения применяются после restart (`restart_required`/`applied`);
  effective значение отражается в `RuntimeInfo.max_result_tokens`, ready JSON,
  `/api/v1/capabilities`/`config`, а также в `ToolLoop.max_result_tokens` и
  spill sink (off/None отключает spill);
- invalid значения (0,负数, bool, float, неизвестные строки) → 400
  `bad_request`; безопасная metadata не содержит `api_key`.

Также доступны функции `hellen_runtime.dsh_import.import_dsh`,
`import_dsh_session` (async) и `import_dsh_sync`.