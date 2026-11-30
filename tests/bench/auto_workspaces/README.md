# Auto workspaces benchmark

The data and scoring used to judge the auto-workspaces organizer: does it link
one person's accounts across sources without merging two people, group records
into the right scopes, and spot bots, at a cost and review load people accept?
No organizer change ships without beating the rules-only baseline here.

```bash
python -m tests.bench.auto_workspaces.run                  # synthetic, dev split
python -m tests.bench.auto_workspaces.run --split heldout  # judge on held-out
python -m tests.bench.auto_workspaces.run --json           # machine-readable
python -m tests.bench.auto_workspaces.run --write DIR      # save the fixtures
python -m tests.bench.auto_workspaces.run --data DIR       # score a saved dataset
```

## Data

A dataset is what a connector would send, what it could know, and the answers:

- `records.jsonl`: ingest API records, exactly as `POST /v3/workspaces/{id}/ingest`
  takes them, each with its case, its unit and its operation (`create`, `edit`,
  `delete`).
- `profiles.jsonl`: per account, what a connector could know besides the
  records: display name, username, email, the source's bot flag.
- `truth.json`: which person each account belongs to, which groups each record
  belongs in, which accounts are bots. An organizer never reads it.

Accounts are keyed the way ingest binds people (`model.account_key`): by
`(source, source_instance, external id)`, or for a person with no id by the
container and the casefolded name, so the same name in two containers is two
accounts until someone links them.

**Synthetic fixtures** (`fixtures.py`) cover the hard cases: same-name people,
different people who share a username across platforms, one person across
Discord, Slack and GitHub (with and without a shared handle),
outside users in a shared channel, account changes, edits and deletes, explicit
and inferred peers mixed, records with no container, a channel that discusses
several customers, coding-agent turns with injected system reminders, and
flagged and unflagged bots. Every id is opaque and independent across sources,
and an organizer gets `Dataset.blind()`: no case or unit labels, no truth.

**Replayed data** (the internal Discord and activity workspaces) is exported to
the same format outside the repository, never committed: it holds internal
conversations and the team's names. `from_export.py` turns a Discord connector
export into a dataset, with who each account is from a people file kept beside
it; `--only` keeps one category or a few channels, so an early run that
derives costs cents, not dollars:

```bash
python -m tests.bench.auto_workspaces.from_export --export EXPORT_DIR \
    --people people.json --out DATASET_DIR [--only growth]
```

Discord alone has one account per person, so it tests bots, not identity:
identity needs a second source.

## Replay through ingest

`replay.py` sends a dataset through the real ingest API, oldest first in
batches of 100, with `derive: "later"`, then checks what ingest built: every
account of a stored record (authors and participants) has exactly one peer, an
explicit `peer_id` is that peer, no two accounts share one, and, since nothing
is derived yet, each edit replaces its record (`updated`) and each delete removes
it (`deleted`). Anything else fails the run.
The report gives the token count of what was deferred, to approve before
deriving.

```bash
python -m tests.bench.auto_workspaces.replay --base-url http://127.0.0.1:8000 \
    --workspace bench-1 [--data DIR] --report report.json
```

Replay creates `--workspace` as an auto workspace, so name a new workspace (or
one already auto): ingest refuses any other.

Deferring skips derivation, not embedding: with `EMBED_MESSAGES` on, ingest
embeds new messages right away. For a replay that costs nothing, run the
server with `EMBED_MESSAGES=false` or against the mock provider. Only a local
server is accepted without `--allow-remote`.

## Split

Whole units are held out, never single records: a fixture instance, or for
replayed data a person and the channels they post in. A stable hash assigns
30% of units to `heldout` (`split.py`). Build and tune on `dev`; report
`heldout`.

## Workspaces

A fixture instance is one team, so the runner organizes each as its own
workspace, blind, as a deployment would: the fixtures draw names and customers
from small pools, and teams organized together would meet strangers with the
same full name working on the same customer, which no one workspace sees.
`--one-workspace` organizes every team together. A saved dataset (`--data`) is
organized as one workspace: a replayed export is one team.

## Metrics

| Metric | How | Why |
| -- | -- | -- |
| Identity | Pairwise precision and recall over accounts; headline F0.5 | A false merge (two people as one) costs more than a false split |
| Grouping | Best-match F1 between true and predicted groups, both ways, size-weighted | Records can belong to several groups |
| Bots | Precision and recall | Bots shouldn't get memory or merge with people |
| Cost | Organizer tokens per 1M ingested tokens | Organizer calls aren't billed to customers |
| Review load | Suggestions per 1,000 records | A person reviews only the calls that matter |

Answer quality (does the dialectic answer better on the organized workspace) is
scored separately with the team side-by-side comparison harness; it needs real
model calls, so it runs only on request.

## Rules-only baseline

`baseline.py`: link accounts that share an email, a username across sources,
or an explicit `peer_id` equal to a username (case kept: peer names are
case-sensitive); trust the source's bot flag and treat the source peer of
author-less records as a bot; one group per container. It never matches
display names or reads content. A username is unique only within its platform,
so it merges two people who happen to share one (`shared_handle`): exact rules
aren't safe rules. On the synthetic data (seed 7, 30 instances per case):

| Split | Identity F0.5 | Precision | Recall | Grouping F1 | Bot recall |
| -- | -- | -- | -- | -- | -- |
| dev | 0.825 | 0.877 | 0.668 | 0.728 | 0.808 |
| held-out | 0.760 | 0.833 | 0.561 | 0.728 | 0.784 |

## Identity rules

`rules_identity.py` (`--organizer rules`) runs the identity rules the server
uses (`src/organizer/identity.py`): the same email, a first-person
self-reference naming the other source ("I'm alexdev on GitHub"), names only
the two accounts share, and linking your own work in another source. It only
suggests; the score accepts every `high` suggestion, as `honcho ingest
suggestions accept rules:high` does, and counts the `low` ones as the review
load. Groups are the baseline's, and bots too apart from the bot rules
(below). On the synthetic data (seed 7, 30
instances per case):

| Split | Identity F0.5 | Precision | Recall | False merges | Review load (per 1,000 records) |
| -- | -- | -- | -- | -- | -- |
| dev | 0.878 | 1.000 | 0.589 | 0 | 12.3 |
| held-out | 0.844 | 1.000 | 0.520 | 0 | 12.6 |

Its recall is lower than the baseline's: the baseline links any username
shared across sources, which finds more true pairs and makes every false
merge it has. What the rules leave out (a handle shared across platforms, a
name match alone) is `low`, for a person or the model stage.

## Model stage

`model_identity.py` (`--organizer model`) adds the server's model stage
(`src/organizer/judge.py`): a model judges each pair the rules leave at `low`,
reading both accounts' names and handles, how many other accounts share them,
a few of their messages and what the rules found. `same` becomes `high`,
`unsure` stays `low` and `different` is dropped; the conflict check then runs
as for the rules. It calls the model set in `ORGANIZER_MODEL_CONFIG`, so it
costs money. With Claude Haiku 5.5 on the synthetic data (seed 7, 30 instances
per case):

| Split | Identity F0.5 | Precision | Recall | False merges | Review load (per 1,000 records) |
| -- | -- | -- | -- | -- | -- |
| dev | 0.929 | 1.000 | 0.723 | 0 | 0.5 |
| held-out | 0.892 | 1.000 | 0.622 | 0 | 0.0 |

On held-out, recall reaches what the `low` pairs allow: every true pair among
them is linked. The rest of the missing recall is pairs the rules compare and
leave out (no suggestion at all), such as two accounts of one source with
nothing but a name in common, and the `same_name` case, where the model
rightly stays unsure.

On one real team's Discord server and GitHub repositories (about 7M ingested
tokens, with a hand-made list of who is who for 19 people), the stage judged 6
pairs, linked 1 more person correctly, made no wrong link and left 5 for
review, for about 2,200 model tokens per 1M ingested. It reads what the server
gives it: each account's messages with a link or a source's name, and its
latest 12 (`ORGANIZER_SAMPLE_MESSAGES`); with every message it linked 2. The
synthetic cost (about 1.8M per 1M) means little: its records are about 10
tokens each.

### A larger model, and a cascade

With Claude Sonnet 5.5 in place of Haiku (`ORGANIZER_MODEL_CONFIG__MODEL`), the
synthetic scores are the same (dev F0.5 0.929, held-out 0.892, no false merge),
but Sonnet is unsure more often: the review load is 3.6 and 3.4 per 1,000
records. `--organizer cascade` asks the configured model first and Sonnet
only about the pairs it is unsure of; run with Haiku first
(`ORGANIZER_MODEL_CONFIG__MODEL=claude-haiku-5-5`), it scores the same, with a review load of 0.0 and
1.1 (Haiku's answers vary a little from run to run).

On the real data the order changes. Of the 6 pairs judged, 4 are one person.
Haiku linked 1 of them; Sonnet, and the cascade, linked all 4, with no wrong
link and 2 pairs left for review, at about 1,700 (Sonnet) and 3,700 (cascade)
model tokens per 1M ingested. Six pairs are too few to choose on, but they
point the same way as the review loads: a stronger model settles more of the
pairs the rules can't, and the synthetic data doesn't show it. Sonnet is the
organizer's default since: at list prices it costs about 15 to 20 times what
Haiku does per pair, about 3 cents per refresh of this import.

### More sources

Adding the same team's Linear issues and Granola meeting notes (four sources,
98 true pairs among 69 labeled accounts) first showed a flaw: names were
counted by account, so one person's own Linear and Granola accounts made
their name look shared, and the rules never suggested 61 of the true pairs.
Names are now counted by person (accounts on one peer, or with one email,
count once), and a full name or handle is common only when two people hold
it in one source. The rules then link 25 true pairs and the model stage
(Sonnet) 34, with no wrong link either way and 32 pairs left for review, at
about 7,900 model tokens per 1M ingested. The synthetic scores don't change.

### What else was tried

`decisions.py` scores any judge on every pair the rules compare
(`identity.candidates()`), not just the `low` ones; on the synthetic data the
rules' candidates hold about 95% of the true pairs. Two judges didn't hold up:

- **A scorer trained on the synthetic dev split** (logistic regression over
  features of the pair) raised held-out F0.5 to about 0.91, but on the real
  data it linked many teammates who are different people: it learned that
  linking someone's work and being active at the same time means one person,
  which on a real team it doesn't. The synthetic data can catch regressions;
  it can't train a judge.
- **Kev** (open System One decision models, 0.8B and 4B, without training on
  our labels) ranked pairs no better than chance on the ones the rules don't
  settle (AUC about 0.5, whatever the question's wording). `SystemOneJudge`
  speaks the same API as Jev, for trying either once trained on real labels.

## Bot rules

`--organizer rules` and `--organizer model` also run the bot rules
(`src/organizer/bots.py`): an account its source doesn't flag is suggested as
a bot from its name, from messages that open the same way, from posting at a
fixed interval, or from being addressed without ever addressing anyone (only
with another signal). Two signals make a `high` suggestion, which the score
counts as accepted; one makes a `low` one, counted as review load. The
behavior signals need 5 or more messages.

On the synthetic data the bot scores don't move (dev precision 1.000, recall
0.808; held-out 1.000 and 0.784), and no person is flagged: the unflagged
webhook in the `bots` case posts twice, too few to show a pattern, and the
rules aren't tuned to it.

On one real team's Discord server and GitHub repositories, in an export taken
before the Discord connector flagged webhooks, the rules made 10 `high` and 12
`low` suggestions. 21 of the 22 are bots or webhooks (alerts, test reports,
news feeds, integrations); the other is a contributor's account that an
automation posts through. None is one of the 19 people in the hand-made list
of who is who. Two accounts that relay meeting-note links were missed: they
look like a person sharing links. One channel was suggested as noisy (`low`):
89% of its records come from alert bots, and the rest are people.

## Thresholds

Agreed 2026-11-12, before any organizer work. On held-out data, an organizer
must reach all of these and beat the baseline:

- Identity precision at least 0.99, and no false merge in `same_name` or `outside_users`.
- Identity recall at least 0.85.
- Grouping F1 at least 0.90.
- Bots: precision at least 0.95, recall at least 0.90.
- Cost at most 100,000 organizer tokens per 1M ingested tokens.
- Review load at most 20 suggestions per 1,000 records.
