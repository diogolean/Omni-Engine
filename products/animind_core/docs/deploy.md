# Deploy Animind CORE

The web app (`diogolean/animindly`) calls CORE from its server routes through
`ANIMINDLY_CORE_URL` and `ANIMINDLY_CORE_KEY`. While that URL is unset and
`ANIMINDLY_CORE_MOCK=1`, the web's `/api/health` answers `{"mode":"mock"}`.

## Choice: a Vercel container function

CORE is a second Vercel project built from this repository. `vercel.json`
points at `deploy/docker/Dockerfile.animind-core-vercel`. It scales to zero, so
it costs nothing while nobody generates, and it needs no server.

| Option | Why not |
| --- | --- |
| Vercel Python function | No system ffmpeg. ffmpeg, Rhubarb and OpenCV would have to be vendored into the bundle. |
| VPS, or the 16 GiB BiRefNet worker | Fixed monthly cost. The MVP does not need the local matte. |
| Cloud Run, Fly, Render | They work, but add a second provider next to the Neon and Blob the web already has. |

Container functions are a Vercel beta, available on Hobby.

The image holds Python 3.12, ffmpeg, and Rhubarb Lip Sync 1.14.0 (MIT,
downloaded at build time and checked against a pinned SHA-256). If Rhubarb is
missing or fails on a line, `render.envelope_visemes` picks one mouth per 90 ms
window from the loudness. The job says which ran in `visemeSource`
(`rhubarb` or `envelope`), and `/v1/health` says which is available.

## How a job survives a serverless host

Vercel pauses an instance after its last response, and each instance has its
own disk. `ANIMIND_SERVERLESS=1` (set in the image) changes three things:

- **Jobs are Postgres rows** (`job_rows.py`). A job is claimed once, so two
  instances never render it twice.
- **Files go to Vercel Blob** (`objects.py`), and any instance restores them.
  `/v1/files/...` still checks the owner before it reads Blob.
- **The render runs in its own request.** `POST /v1/render` stores the job and
  calls `POST {CORE_PUBLIC_URL}/v1/internal/jobs/{id}/run`. That request stays
  open while it renders. `GET /v1/jobs/{id}` offers a job again if no worker
  took it, and reports `failed` when the worker ran out of time.

## Einstein and Newton are validated packs

`albert_einstein` and `isaac_newton` are approved art. A request for either
person returns that pack under its own id. It is not copied, repaired or
redrawn, and the rerig and front-redraw routes refuse it with 409. The older
plate `albert_einstein_ca8386e2` was refused: it is never a source, and an
episode that still names it gets `albert_einstein`.

CORE never draws a stand-in for Albert Einstein. Without a Gemini key and
without his pack, the request fails with 503 `einstein_plate_missing` and the
folders it searched.

The packs are private, so they are not in this repository or in the image. An
instance restores them from Blob. Upload them once, from a machine that has one
folder per id:

```bash
ANIMIND_SERVERLESS=1 BLOB_READ_WRITE_TOKEN=<core store token> \
  python -m products.animind_core.push_puppets <packs> <core url> \
  albert_einstein albert_einstein_front isaac_newton isaac_newton_front isaac_newton_profile
```

`--check` runs every check and uploads nothing. After the upload,
`GET /v1/files/assets/puppets/albert_einstein/character.json` answers 200. Files
under `assets/puppets` are readable by anyone who knows the URL.

## Setup

1. In the Vercel team, create a project from this repository. Keep the root
   directory at the repository root. `vercel.json` deploys only `main`
   automatically; deploy another branch with `vercel deploy --prod`.
2. Create a **private** Blob store, connect it to the project, and add its
   read-write token to the connection.
3. Set the variables below for Production. Variables belong to one project, so
   `GEMINI_API_KEY` on the web project is not visible here.
4. Set `CORE_PUBLIC_URL` to the production domain of this project, and deploy.
   Preview URLs sit behind Deployment Protection, so CORE cannot call itself
   there.
5. Check `GET /v1/health` (next section).
6. On the web project set `ANIMINDLY_CORE_URL`, `ANIMINDLY_CORE_KEY` and
   `ANIMINDLY_ADMIN_TOKEN`, remove `ANIMINDLY_CORE_MOCK` and
   `ANIMIND_CORE_MOCK`, and redeploy. Real generation there also needs the
   `ANIMINDLY_GENERATION`, `ANIMINDLY_SPEND_*` and `ANIMINDLY_PRICE_TABLE_JSON`
   gates of that repository.

Local check, with no account: `npx vercel dev -L` builds and serves the same
container.

### Variables (names only)

Required to serve and render:

| Name | Notes |
| --- | --- |
| `CORE_API_KEY` | Same value as the web's `ANIMINDLY_CORE_KEY`. |
| `CORE_PUBLIC_URL` | Production URL of this project, no path. |
| `ANIMIND_SPEND_DATABASE_URL` | Neon connection string: spend ledger and jobs. The web's database works; tables are prefixed `animind_core_`. |
| `ANIMIND_SPEND_SCHEMA` | Optional. Default `public`. |
| `BLOB_READ_WRITE_TOKEN` | Or `BLOB_STORE_ID` with Vercel OIDC. |
| `ANIMIND_BLOB_ACCESS` | `private` (default) or `public`. Must match the store. |

Required for real avatars, with values that fit one full character:

| Name | Suggested |
| --- | --- |
| `GEMINI_API_KEY` | secret |
| `ANIMIND_ADMIN_TOKEN` | secret, 16 characters or more |
| `ANIMIND_SUPER_ADMIN_TOKEN` | optional secret for `GET /v1/admin/spend` |
| `ANIMIND_GENERATION` | `1` |
| `ANIMIND_AVATAR_SPEND_APPROVED` | `1`, only after Diogo approves the ceiling |
| `ANIMIND_SPEND_BUDGET_CENTS` | `500` (never resets) |
| `ANIMIND_SPEND_USER_CENTS` | `210` (per user, per UTC day) |
| `ANIMIND_SPEND_REQUEST_CENTS` | `105` |
| `ANIMIND_SPEND_TIMEOUT_MS` | `60000` |
| `ANIMIND_SPEND_MAX_RETRIES` | `2` |
| `ANIMIND_SPEND_RATE_PER_MIN` | `60` |
| `ANIMIND_SPEND_CONCURRENCY` | `4` |
| `ANIMIND_SPEND_MAX_INPUT_TOKENS` | `8000` |
| `ANIMIND_SPEND_MAX_OUTPUT_TOKENS` | `4000` |
| `ANIMIND_SPEND_MAX_TOTAL_TOKENS` | `12000` |
| `ANIMIND_SPEND_MAX_IMAGES` | `18`, or `30` with a hosted matte |
| `ANIMIND_SPEND_MAX_AUDIO_SEC`, `ANIMIND_SPEND_MAX_VIDEO_SEC` | `180` |

Optional:

| Name | Effect |
| --- | --- |
| `ANIMIND_AVATAR_MAX_IMAGES` | 4 to 18. Fewer images per character. The last views to go are the right and the profile, and the character is then `review_required`. |
| `ANIMIND_AVATAR_DEADLINE_S` | Default 170 on serverless. No new image is requested after this. |
| `ANIMIND_MAX_DURATION_S` | Default 45 on serverless. Longer episodes are shortened, with a note in `warnings`. |
| `ANIMIND_MATTE_PROVIDER` | See below. Default `auto`. |
| `FAL_KEY`, `REPLICATE_API_TOKEN`, `ANIMIND_PRICE_TABLE_JSON` | Hosted matte. |
| `ANIMIND_MATTE_TIMEOUT_S` | Default 180. Use 30 on serverless. |
| `ANIMIND_CORS_ORIGINS` | Not needed while only the web server calls CORE. |
| `ANIMIND_DRY_RUN`, `ANIMIND_FORCE_MOCK` | Mock art. |

## Health

`GET /v1/health` needs no key and makes no paid or database call.

| Field | Meaning |
| --- | --- |
| `mode` | `real` when Gemini is configured and usable, else `mock`. |
| `generator` | `gemini` or `mock`. |
| `avatarsReady` | Every setting for a paid avatar is present. `POST /v1/admin/avatars/preflight` lists what is missing and tests the database. |
| `matte` | `requested`, `active`, `paid`, and the `reason` when they differ. |
| `matteProvider` | Same as `matte.active`. |
| `ledger` | `postgres`, `sqlite`, or `null`. |
| `render` | `ffmpeg`, `visemes` (`rhubarb` or `envelope`), `maxDurationS`. |
| `storage` | `blob` or `disk`. |

## Matte

| `ANIMIND_MATTE_PROVIDER` | Needs | Behavior |
| --- | --- | --- |
| `auto` (default) | nothing | fal, then Replicate, when the key **and** a published price exist. Otherwise `chroma`. A hosted call that fails or is refused by the spend guard continues with `chroma`. When a picture has no flat backdrop to key, Gemini segmentation is tried for that picture. |
| `chroma` | nothing | Free. Keys out the flat magenta every rig prompt asks for. |
| `fal` | `FAL_KEY` | `fal-ai/birefnet`. No fallback. |
| `replicate` | `REPLICATE_API_TOKEN` | `men1scus/birefnet`. No fallback. |
| `gemini` | `GEMINI_API_KEY` | Gemini segmentation for every view, at the image price. The mask is redrawn, so it is less exact than the key. |
| `local` | 16 GiB of RAM | rembg `birefnet-general`. Not installed in the Vercel image. |

The character's `matte` field says what cut it, and lists `faults` of providers
that did not answer. A view left with an uneven key adds the defect
`matte_backdrop_not_flat`.

A hosted cut is a paid call: `ANIMIND_PRICE_TABLE_JSON` needs a sourced row for
the model, and each view counts against `ANIMIND_SPEND_MAX_IMAGES`.

## Spend ledger without Postgres

`ANIMIND_SPEND_LEDGER=sqlite` keeps the ledger in
`ANIMIND_DATA_DIR/spend/ledger.sqlite3`. Budget, per-user, per-request, rate and
concurrency caps are the same, checked in one write-locked transaction, and they
survive a restart. Use it only for one process on a persistent disk. Deleting
the file resets the caps, like dropping the Postgres tables.

It is refused on Vercel, Lambda and Cloud Run. Each instance would start an
empty book there, so the caps would not hold. Without
`ANIMIND_SPEND_DATABASE_URL`, those hosts answer `503 spend:ledger`.

## Limits on Vercel Hobby

One invocation has 300 s, 1 vCPU and 2 GB. Measured with this image in a
container limited to 1 CPU and 2 GB, with mock characters:

| Work | Wall time | Peak memory |
| --- | --- | --- |
| Debate, 38 s of video | 156 s | 640 MB |
| Monologue, 33 s of video | 120 s | same container |
| Character cut, without image calls | about 5 s | |

Vercel's CPU may be slower. The 45 s default leaves a margin of almost 2x. On
Pro, raise the project's Function Max Duration (up to 800 s) and
`ANIMIND_MAX_DURATION_S` together.

- Hobby includes 4 hours of Active CPU a month, about 95 episodes like the ones
  above. Past that, Vercel pauses the project. Hobby is for non-commercial use.
- `POST /v1/avatars` answers when the character is finished, so the web route
  needs its own `maxDuration` of 300.
- A response over 4.5 MB must be streamed. CORE streams large videos and answers
  range requests in 4 MB parts.
- Blob on Hobby includes 2,000 uploads a month. A character is one, an episode
  is three.
- `POST /v1/personas/deep` builds in a background thread, which a serverless
  host freezes. Renders then use the quick index.

## Long episodes (1 to 15 minutes)

`POST /v1/episodes` makes a monologue longer than one invocation can render.
`longform.py` splits it into parts, and each part is one request to this
service, like a normal job:

1. **Plan.** One script for the whole episode, the voice, and each chapter's
   scenario and camera. The voice's real pace is measured first, so chapters
   fill 85 % of `ANIMIND_MAX_DURATION_S`, and at most 38 s.
2. **Chapters.** Up to three at a time, one per instance.
3. **Join.** `soundtrack.py` copies the video packets and masters the audio once
   for the whole episode, to -14 LUFS.

The parts are rows in `animind_core_episodes` and `animind_core_episode_parts`,
created on first use in the ledger's database. A normal host uses
`ANIMIND_DATA_DIR/episodes.sqlite3` and renders one chapter at a time.

| Route | What it does |
| --- | --- |
| `POST /v1/episodes` | Body below. The same key, `X-Animind-User`, spend checks and `Idempotency-Key` as `/v1/render`. |
| `GET /v1/episodes/{id}` | `status`, `progress` for the whole episode, `chapters[]`, `usage`, and `result.videoUrl` when done. |
| `POST /v1/episodes/{id}/cancel` | Stops the parts that are left. A running one stops within seconds. |
| `POST /v1/episodes/{id}/retry` | Tries the failed parts again. Finished chapters are kept. |
| `POST /v1/episodes/music` | The raw body is an audio file, at most 4 MB. Returns `{id}`, usable only by the same user. |

```json
{"characters": [{"id": "...", "name": "Albert Einstein"}], "topic": "Relativity",
 "language": "en-US", "duration": 900, "music": "calm"}
```

- `duration` is 60 to 900 seconds. Send `script` instead to speak your own text;
  it is split between sentences and only loses its quotation marks.
- Without `script`, a script writer must be configured and paid calls enabled.
  Otherwise the answer is `503 script_writer`. The template writer has too few
  lines for a long episode.
- `music` is `"calm"` (synthesized here, no third-party rights), an uploaded id,
  or absent for none.
- `scenario`, `format`, `style`, `tone`, `objective` and `voices` work as in
  `/v1/render`. A `scenario` applies to every chapter.

**Setting to change:** `ANIMIND_SPEND_MAX_VIDEO_SEC` applies to the whole
episode. With the suggested `180`, a longer one is refused with
`400 spend:over_cap`. Use `900` to allow fifteen minutes.

A part is tried twice on its own, then waits for `/retry`. A worker that stops
reporting for three minutes is replaced. The next part is offered when one
finishes and when a client polls, so keep polling as for a normal job.

What fifteen minutes costs on Vercel Hobby, from the numbers above and a
measured join:

| Resource | About |
| --- | --- |
| Active CPU | 1 hour of the 4 a month |
| Join, 26 chapters (15:18), 1 CPU | 90 to 98 s of the 300 s, 160 MB per process, 370 MB of disk |
| Blob uploads | 49 of the 2,000 a month: two per chapter and the episode |
| Paid script calls | 5, at most 2 cents each |

Chapter files stay in Blob after the join, because `/retry` needs them.

## Cost per character

Ten images when nothing is redrawn, about US$0.40. At most 18 images, about
US$0.72. The ledger holds 5 cents per image and 2 per detection at the token
limits above, so one request can hold up to US$1.02. An episode costs nothing
in APIs with the template writer (edge-tts is free) and at most 2 cents per
Gemini call with the script writer.

`gemini-2.5-flash-image` shuts down on 2027-03-15. Google's replacement is
`gemini-3.1-flash-lite-image` (US$0.0336 per image). `gemini-2.5-flash` already
routes to `gemini-3.5-flash-lite` at the same price. Both checked 2026-12-30 at
<https://ai.google.dev/gemini-api/docs/deprecations>.

## Auth for the web

The browser never holds admin or spend tokens.

1. Web server authenticates the logged-in account.
2. Web server calls CORE with `Authorization: Bearer $CORE_API_KEY`.
3. Web server sends `X-Animind-User` as an opaque owner id.
4. Only after the account is admin/super-admin does the web server attach
   `X-Animind-Admin` with the server-side token.
5. Generation also needs `Idempotency-Key` and `X-Request-Id`.
6. `X-Animind-Role` is ignored by CORE.

## Dry-run mode

With `ANIMIND_DRY_RUN=1`, an admin may call:

```http
POST /v1/avatars
{"name":"Ada","prompt":"...","generate":true,"dryRun":true}
```

This forces the mock provider, skips paid spend admission, persists the
`animind.puppet.v3` document, and returns the same body from
`GET /v1/avatars/{id}`. No Gemini socket is opened.

CLI equivalent:

```bash
python -m products.animind_core.dry_run --out /tmp/animind-dry-run
```

## A normal host

`deploy/docker/Dockerfile.animind-core` is the image for one long-lived host. It
includes the local BiRefNet stack and keeps jobs and files on its disk.

```bash
docker build -f deploy/docker/Dockerfile.animind-core -t animind-core .
docker run --rm -p 8787:8787 \
  -e CORE_API_KEY \
  -e ANIMIND_ADMIN_TOKEN \
  -e ANIMIND_DRY_RUN=1 \
  -v animind-data:/var/lib/animind-core \
  animind-core
```

`ANIMIND_MATTE_PROVIDER=local` needs 16 GiB of free RAM there; the other
providers do not. Measure with
`python -m products.animind_core.capacity --out /tmp/animind-capacity.json`.
