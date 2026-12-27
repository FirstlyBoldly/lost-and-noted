# Lost and Noted

**AI-assisted lost-and-found intake for hotels.** Staff photograph a checked-out room once; a
vision model reads the room number off a paper in the photo, classifies every left-behind item
against the hotel's keep policy, and the app drafts the notification email to the guest.

Built at the **[Tokyo Agent Hackathon, Oct 17 2026](https://luma.com/b2s69r8p?tk=N6eQsQ)**
by Team Ankha.

![The Tool tab — a photographed room classified into items with retention classes, policy deadlines, and a draft guest email](assets/screenshots/tool.png)

---

## Table of contents

- [Problem Statement](#problem-statement)
- [Implementation](#implementation)
- [Results](#results)
- [Limitations](#limitations)
- [License](#license)

## Problem Statement

When a guest checks out, housekeeping has to process whatever was left behind — and in Japan
this is heavily regulated. Front-desk staff must, **per item**:

1. identify what the object is,
2. sort it into the right retention category (food/cosmetics are kept 1 month, ordinary
   belongings only 2 days, valuables 1 month **and** require contacting the guest, cash has
   its own rules, flammables are batch-processed, and hotel property such as key cards must
   be returned to storage instead of logged),
3. record it in the lost-and-found ledger, including the room it came from,
4. hand valuables/cash to the police box (交番) or contact the guest within the deadline.

Doing this by hand is slow (minutes of typing per room), inconsistent between staff members,
and easy to get wrong — a missed credit card or a mis-entered room number means a guest never
gets their property back. Photographing items is easy and already standard practice; the
bottleneck is everything that happens *after* the photo.

**Lost and Noted turns that one photo into a completed ledger entry.** The only manual steps
left are confirming the result and tapping "send".

![Problem & Risks tab — the retention categories and their keep policies](assets/screenshots/problem.png)

## Implementation

### How AI was used

All inference goes through the **[ai&](https://aiand.com) platform** (OpenAI-compatible API at
`https://api.aiand.com/v1`) using **`zai-org/glm-5.3-flash`**, the cheapest vision-capable
model on ai&. One multimodal call does all the work:

```
staff camera
    │  room photos + a paper with the room number
    ▼
FastAPI  POST /api/sessions            (app.py)
    │  saves photos to data/images/
    ▼
ai& Files API (purpose="vision")       (classifier.py)
    │  uploads room photos + labeled reference images
    ▼
chat.completions.parse()               glm-5.3-flash
    │  system prompt + REFERENCE images + room photos
    │  response_format = Classification (Pydantic → JSON Schema)
    ▼
structured JSON: room_number + items[{class, type, status}]
    ▼
Pydantic validation → SessionRecord    (models.py, data/records/*.json)
    ▼
Swing-style web UI: policy deadlines, status tap-cycle,
room correction, guest lookup, draft email
```

Key AI design decisions:

- **Structured output, not free text.** The model must answer into a
  `response_format=Classification` JSON Schema generated from Pydantic models, so every item
  arrives with a valid `class` (one of 7 enums), a short `type` label, and a `status` from the
  default lifecycle. The server then re-normalizes: it owns IDs and timestamps and hard-guards
  the status enum, so model output can never corrupt the record shape.
- **Reference images as visual few-shot hints.** Labeled photos of the hotel's own property
  (`references/`, e.g. the room key card) are prepended to the prompt as `REFERENCE` parts.
  This teaches the model to recognize *this hotel's* key cards and umbrellas as
  `company_property` — items that must be pulled out of the lost-and-found flow entirely.
- **Room-number OCR from the scene itself.** Staff drop a paper with the room number into the
  photo; the model reads it and returns it as `room_number` (or `null` if genuinely
  unreadable, which the UI surfaces as an actionable banner rather than a silent wrong guess).
- **Hygiene.** Uploaded files are deleted from ai& right after inference, and per-request
  latency, token usage, and estimated cost are logged.

The 7-class taxonomy maps directly onto hotel policy, and the UI computes each item's
disposal deadline from it:

| Class | Examples | Keep policy |
|---|---|---|
| `expirable` | food, medicine, cosmetics | 30 days → dispose |
| `non_expirable` | clothes, books, chargers | 2 days → dispose |
| `flammable` | lighters, batteries, aerosols | batch process (fire hazard) |
| `company_property` | key cards, towels, robes, remotes | return to storage |
| `domestic_currency` | JPY banknotes/coins | 1 day → process |
| `foreign_currency` | non-JPY banknotes/coins | 1 day → process |
| `valuable` | watches, wallets, passports, electronics | 30 days → contact guest |

The rest of the flow is deliberately *not* AI: the guest-contact lookup is a deterministic
query against `guests.json` (a stand-in for the hotel PMS), and the notification email is a
deterministic template filled from the classification result. The model classifies; the
software acts.

### Why ai&?

The photos sent to the model are not neutral images: they can capture a guest's passport or
credit card (both land in the `valuable` class), and each is tied to a room number — and
through the guest registry, to an identifiable person. Hotels already hold guest personal
data as a matter of law (the [Inns and Hotels Act](https://mlit.go.jp/kankocho/minpaku/overview/minpaku/law2_en.html)
requires a guest register), so this app's entire data flow is personal data under Japan's
[Act on the Protection of Personal Information](https://www.ppc.go.jp/en/legal/) (APPI).

Japan has **no blanket data-localization mandate for hotel data** — but APPI draws a sharp
line between domestic and foreign processors, and that line decided the platform choice:

- **Entrusting data to a vendor inside Japan is simple.** It is a routine entrustment that
  needs no consent from the guest ([APPI Art. 27(5)(i)](https://abe-legal.jp/en/columns/appi-cross-border-transfer-overseas-parent-data-sharing)).
- **Sending the same data to a vendor outside Japan triggers [Article 28](https://abe-legal.jp/en/columns/appi-cross-border-transfer-overseas-parent-data-sharing).**
  The hotel must obtain the guest's prior consent *after disclosing the destination country,
  that country's privacy laws, and the recipient's safeguards* — unless the recipient is in
  the EU or UK (the only jurisdictions the regulator, the PPC, recognizes as equivalent) or
  operates an "equivalent-measures" system, which must then be re-verified roughly once a
  year, with provision records kept for up to three years. Breaching a PPC order over such
  transfers carries corporate fines of up to ¥100 million. A typical US-hosted vision API
  puts a hotel squarely inside this machinery — the entrustment exception does *not* apply
  to foreign recipients.

ai& runs every request on its own infrastructure in Japan and states that customer data is
"processed in Japan and … never used for training", with zero data retention on by default
([ai&](https://www.aiand.com/inference)). Keeping inference domestic leaves the AI call on
the simple side of the line: a plain domestic entrustment — no cross-border consent route,
no equivalence audits.

Two practical reasons stacked on top:

- **Latency** — ai&'s data centers sit in the same country as the hotels; measured
  inference round-trips were 3.9–4.4 s (see [Results](#runtime--cost-measured-2026-12-27-via-the-production-files-api-path-n--4-per-scene)).
- **Cost** — `glm-5.3-flash` was the cheapest vision-capable model on the platform, at
  ≈ $0.003 per room.

Sources: [APPI law texts — PPC (regulator)](https://www.ppc.go.jp/en/legal/) ·
[APPI Art. 28 cross-border mechanics (lawyer-reviewed)](https://abe-legal.jp/en/columns/appi-cross-border-transfer-overseas-parent-data-sharing) ·
[ai& inference — data residency claims](https://www.aiand.com/inference) ·
[Inns and Hotels Act (MLIT)](https://mlit.go.jp/kankocho/minpaku/overview/minpaku/law2_en.html)

### Staff flow

1. Upload one or more photos of the room (`POST /api/sessions`).
2. The model returns the room number and a fully classified item list.
3. The UI shows each item with its class, **policy deadline**, and a tap-cycled status
   (`in_storage` → `in_safe` → `to_policebox`); staff can fix a misread room number inline.
4. Banners flag company property and valuables; for valuables the guest is looked up
   automatically and a draft email appears with a one-tap send (stubbed in the demo).
5. A live server log stream (`GET /api/logs`, SSE) shows every AI call, file upload, and
   latency figure — used for the demo slide.

![Demo tab — live API log of an end-to-end classification: upload, glm-5.3-flash inference, token usage, and cost](assets/screenshots/demo-log.png)

### Tech stack

| Layer | Choice |
|---|---|
| Language | Python 3.10+ |
| AI platform | [ai&](https://aiand.com) — Files API (`purpose=vision`) + chat completions |
| Model | `zai-org/glm-5.3-flash` (vision), OpenAI SDK pointed at `api.aiand.com/v1` |
| Structured output | Pydantic v2 models → JSON Schema via `chat.completions.parse()` |
| Server | FastAPI + uvicorn, single process |
| Storage | JSON files (`data/records/`), images served as static files |
| Frontend | Single hand-written `index.html` (vanilla JS/CSS, Java Swing "Ocean" look-and-feel), SSE log stream |
| Email | template draft in JS; `send_email()` SMTP helper included, demo endpoint short-circuits |

No database, no build step, no frontend framework — `pip install -r requirements.txt` and go.

### Run

```sh
echo 'AIAND_API_KEY=sk-...' > .env
./run.sh          # creates .venv, installs deps, serves http://localhost:8000
```

Optional env: `HOTEL_SMTP_HOST`, `HOTEL_SMTP_PORT`, `HOTEL_FROM_EMAIL` for a real SMTP relay.
Test photos live in `assets/images/`; the demo guest registry is `guests.json`.

### Validation harness

```sh
.venv/bin/python validate.py expectations.json
```

`validate.py` replays stored records against golden expectations (`must_contain` /
`must_not_contain` item specs, min/max item counts, expected room number, schema sanity).
Exit code 0 = all pass. This is what produced the accuracy numbers below.

## Results

Evaluated on **two golden scenes** (room 160: notebook, pen, umbrella, drink bottle;
room 204: key card, credit card, drink bottle, folding umbrella + room-number paper).
During the hackathon the same photos were submitted **11 times** through the full
upload → inference → storage pipeline; accuracy below comes from those stored records,
while latency and cost were re-measured on 2026-12-27 with fresh runs through the exact
production path (ai& Files API uploads + structured-output completion + file cleanup).

### Accuracy (11 stored hackathon runs)

| Metric | Room 204 scene (8 runs) | Room 160 scene (3 runs) |
|---|---|---|
| Item detection recall | **29/32 (91%)** — key card 7/8, credit card 7/8, bottle 7/8, umbrella 8/8 | **12/12 (100%)** |
| Class accuracy on detected items | **28/29 (97%)** — one umbrella misfiled as `company_property` | **12/12 (100%)** |
| Room-number OCR (exact) | **8/8 (100%)** | **1/3 (33%)** — see Limitations |

- Combined room-number OCR across all 11 runs: **9/11 (82%)** exact, 1 misread, 1 correctly
  refused (returned `null` instead of guessing).
- End-to-end golden expectations (`validate.py`): **6 of the 9 matched runs pass every
  check**. The 3 failures: 2 were *label-string* mismatches (the key card was detected and
  correctly classed but typed `room card key` instead of `key card`) and 1 was a genuinely
  incomplete detection (2 of 4 items found on an unchanged photo). The other 2 room-160 runs
  never even matched their expectation — the misread (`100`) and `null` room numbers broke
  the lookup, itself a consequence of the OCR weakness below.
- 45 items emitted in total across the 11 runs; the room-number paper itself was returned as
  a spurious "paper note" item in 3 of the 8 room-204 runs.

### Runtime & cost (measured 2026-12-27 via the production files-API path, n = 4 per scene)

| Scene | End-to-end (median) | First ("cold") call | Inference only | Tokens (prompt + completion) | Est. cost |
|---|---|---|---|---|---|
| Room 160, full-res 12 MP photo (1.7 MB) | **5.7 s** | 12.6 s | 3.5 s | ~16.6k + ~0.5k | $0.0027 |
| Room 204, full-res 12 MP photo (4.4 MB) | **6.4 s** | 7.4 s | 4.4 s | ~16.6k + ~0.9k | $0.0029 |

- End-to-end covers everything `POST /api/sessions` does per submission: uploading the
  reference image and room photo to the ai& Files API, one structured-output completion, and
  post-inference file cleanup. Uploads add ~1–2 s on top of raw inference; the first request
  after startup is noticeably slower. The app's own SSE log stream surfaces these same
  figures live.
- Both scenes consume an identical ~16.6k prompt tokens (the platform normalizes image
  tokens), so cost is stable at **≈ $0.003 per room** — a third of a cent at
  `glm-5.3-flash` pricing ($0.15/M input, $0.50/M output).
- For comparison, manual ledger entry takes minutes of staff time per room.

## Limitations

- **Room-number OCR is the weakest link.** The room-160 paper's handwriting is ambiguous:
  across ten runs of the same photo (three stored hackathon runs plus seven fresh re-runs)
  it was read as `100` six times, `160` three times, and `null` once. The staff-editable
  room field is the mitigation, but guest lookup and email drafting depend on it being
  right.
- **Label drift.** The same object gets different `type` strings across runs
  (`key card` / `room card key` / `room card key (APA Hotel)`), which breaks exact and
  substring matching in the validator — and would break any downstream integration. A
  canonical vocabulary or fuzzy matching is needed.
- **Recall is not 100%.** One run of the *unchanged* room-204 photo detected only 2 of the
  4 items. There is no second-chance/retry or confidence signal to catch this.
- **False positives.** The room-number paper is occasionally classified as a lost item
  ("paper note"), and the reference-image hint over-triggered once (umbrella →
  `company_property`).
- **Tiny eval set.** Two scenes, 11 runs, one hotel. No per-item bounding boxes (the model
  lists items but cannot say *where* in the photo they are), so staff can't cross-check
  detections against the image.
- **Hackathon-grade engineering.** JSON-file storage, no auth, unbounded in-memory log buffer,
  no tests beyond the expectation harness; `guests.json` stands in for the hotel PMS and the
  email endpoint reports success without a real SMTP round-trip. Repeated submissions of the
  same room create separate records instead of merging.
- **Operational notes.** The ai& Files API must be enabled for the organization
  (`Settings → Data & privacy`), otherwise uploads fail with `403 files_off` — we hit this
  when the setting was briefly disabled mid-benchmarking. (Inlining images as base64 as a
  fallback works for smaller photos but hits a request-size limit on full-res 12 MP shots.)

## License

Released under the [Apache License 2.0](LICENSE).

```
Copyright 2026 Team Ankha — Tokyo Agent Hackathon 20261017

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0
```
