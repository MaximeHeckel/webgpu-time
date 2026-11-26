# Initial date-parser examples

These 56 handwritten specification cases define our first version: relative dates and clock times, relative offsets, and calendar dates. They are not a sufficient training dataset or an independent test set.

## Files and format

- `examples.jsonl`: one JSON object per line, with 18 relative-date cases, 16 offsets, 18 calendar-date cases, and 4 negative/invalid cases. The original 40 records are preserved; records 041–056 expand phrasing coverage.
- `labels.json`: versioned label vocabulary. IDs are explicit and start at zero; preserve them when adding labels. Python training and browser inference must use the same mapping.

Each record contains an ID, category, original text, calendar context, parallel `tokens` and `labels` arrays, and an `expected` application result. `category` is descriptive metadata, not a model target.

The model receives numerical features derived from the text and learns one label per token. It does not receive the reference instant, timezone, or expected timestamp. JavaScript interprets the predicted roles and resolves or validates the date. `expected` is the end-to-end test target, not the token-classification target.

## Tokenization and annotation contract

Tokens preserve spelling and case. Whitespace is omitted. Words and numbers are separate; `3pm` becomes `3`, `pm`. Punctuation is its own token: `18:30` becomes `18`, `:`, `30`. Ordinals stay together (`5th`). Future code must reproduce this contract.

Multiword expressions share their semantic label: every word in `the day after tomorrow` is `RELATIVE_DAY`; both words in `from now` are `OFFSET_DIRECTION`. The interpreter must read the whole phrase rather than interpreting each word independently. This simple scheme is for one expression per input; multiple expressions and explicit span boundaries are out of scope.

| Label | Meaning |
| --- | --- |
| OTHER | Filler, punctuation, or unrecognized text |
| RELATIVE_DAY | Relative day word or phrase |
| OFFSET_DIRECTION | Offset direction word or phrase |
| QUANTITY | Amount, including `a` or `an` meaning one |
| UNIT | Minute, hour, day, or week |
| MONTH | Month name or abbreviation |
| DAY_OF_MONTH | Calendar day, including ordinal notation |
| YEAR | Calendar year |
| HOUR | Clock hour |
| MINUTE | Clock minute |
| MERIDIEM | AM or PM marker; optional |
| TIME_ALIAS | Noon or midnight |
| CONNECTOR | `at` or `on` linking date/time components |

Invalid values retain their semantic labels: `30` in February 30 is still a day, and `25` in 25:00 is still an hour. Calendar code rejects the values. The two all-OTHER cases cannot be distinguished by label IDs alone; `unsupported_expression` is a desired application diagnostic requiring a separate rule or later rejection design, not a capability established by these labels.

## Calendar policies

- All examples use the reference instant `2026-11-26T12:00:00Z` and timezone `UTC` for easy inspection. Future generated cases and tests must vary both reference date and time and cover timezone/DST behavior.
- Date-only input returns `{ "kind": "date", "value": "YYYY-MM-DD" }`, without inventing midnight.
- Timed input returns `{ "kind": "datetime", "value": "<ISO timestamp>" }`.
- Missing calendar year means the reference year, even if the date is in the past.
- Relative day phrases use the reference's local calendar date. Midnight is the start of the named day.
- Minute/hour offsets add elapsed time. Day/week offsets preserve local wall-clock time; these UTC cases do not test DST.
- AM/PM, explicit 24-hour notation, noon, and midnight are supported. A bare ambiguous hour such as `at 3` should require clarification; it is not covered by these specification cases yet.
- Rejected input returns `{ "kind": "no_result", "reason": "..." }`. Reasons in these cases are `no_date_expression`, `unsupported_expression`, `invalid_date`, and `invalid_time`.
- Ranges, recurrence, exclusions, and languages other than English are out of scope.

## Relationship to generation

These examples document the annotation contract. They are not templates automatically learned by the generator. `generator/generate.ts` renders its own templates and excludes exact specification sentences from generated splits.

Generator v2 samples both relative-date/time orders, both offset directions (`in` and `from now`), both calendar date orders, and optional year punctuation in both splits. Training and validation share phrase families but have distinct sentences. This measures performance on new combinations of familiar patterns, not unseen phrasing. A separate challenge set remains future work.

## V5 additions

The specification now contains 76 records. The original 56 lines are unchanged;
records 057–076 add weekday/week references, year-boundary examples, fractional
offsets, and multiword quantities. These additions reuse the 13 existing labels:
`next Tuesday` and `last week` label every word `RELATIVE_DAY`; `half an` and
`a quarter of an` label every word `QUANTITY` before the `UNIT` token.

Next/last weekdays are strict future/past occurrences. Next/last week means
Monday of the adjacent calendar week, and next/last weekend means the strict
next/previous Saturday. Fractions are elapsed durations. Date-only expected
values remain dates; noon is an application default rather than a model target.

The browser's newer next-occurrence/default-clock policies differ from the
original calendar policies above; original records are retained as historical
specifications. No new browser support is enabled merely by adding these records.

## V6 additions

Records 077–089 add past offsets, years/decades, year references, and leap-day
clamping examples, bringing the total to 89 without rewriting earlier records.
`ago` is OFFSET_DIRECTION, `year(s)`/`decade(s)` are UNIT, and `last/next year`
is RELATIVE_DAY. Calendar offsets preserve the date and time (clamping leap day);
year references choose January 1. See generator/README.md for v6 commands.
