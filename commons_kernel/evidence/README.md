# Commons Kernel — Evidence Packets

Each community question that runs through the Comparative Harness has an
**evidence packet** — a question-keyed YAML file containing items every
species in the run sees. Items are explicit about citation, source type,
date, and provenance so the deliberation material is auditable.

## File naming

`<question_id>.evidence.yaml`

The `question_id` is a stable identifier for the question, e.g.
`bayview-3rd-street-5yr`. Use lowercase, hyphens, no spaces.

## What goes IN an evidence packet

- **Public-records claims** — tenancy filings, eviction data, zoning
  records, demographic data with citation to the source agency
- **Academic findings** — peer-reviewed work relevant to the question,
  with full citation
- **News reporting** — published journalism, with source and date
- **Community context** — qualitative observations from people in the
  community, with attribution and consent
- **Operator notes** — declared assumptions, framing decisions, or
  scope clarifications from the CSOS / co-host operator

## What does NOT go in an evidence packet

- Predictions, forecasts, probability claims — the Kernel does not run
  on those (SPEC §1.1, §3.1)
- Unattributed claims — every item must have a citation, even if the
  citation is "informal conversation with X on date Y, consent given"
- Items from one species's corpus — that's the species's body of thought,
  not shared evidence
- Anything you wouldn't be willing to show the community the question is
  asked of

## Authority and curation

- v0: CSOS curates evidence packets in collaboration with the operator
- v1: curation transfers (or partial-transfers) to the co-host
  consortium and to community-network partners local to each question
- Per-question curation may transfer to a domain-local steward (e.g.,
  the Bayview packet's eventual curator-of-record is a 3rd-Street
  community partner, not CSOS)

## Schema

See `evidence.py` for the dataclasses. Required keys:

```yaml
evidence:
  question_id: <kebab-case-id>
  question_text: "<verbatim, must match the run's Question.text>"
  time_horizon: "<e.g., 5 years>"
  last_updated: "<YYYY-MM-DD>"
  curator: "<name + role>"
  items:
    - id: <unique-within-packet>
      claim: "<the fact, observation, or statistic>"
      citation: "<source URL, document name, or attribution>"
      source_type: public_record | academic | news | community | operator_note
      date: "<YYYY-MM-DD>"
      provenance_note: "<how this was gathered; who validated>"
      value: "<optional short-form or numeric>"
```

## A note on incomplete packets

It is OK to ship a packet with placeholder items pointing to evidence
that has not yet been gathered (`source_type: operator_note`,
`citation: "pending"`). The packet is the spine; populating it with real
ground-truth is fieldwork. The renderer surfaces the gathering status
in the user prompt so the LLM knows what it can and cannot rely on.
