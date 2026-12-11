# dyno workloads

All prompts here and in `../prompts.jsonl` were written for this project; the company and policy in the shared
system turn are made up.

Pass with `dyno run --prompts <file> --warmup-prompts <file>`. Warm-up and priming requests use the warm-up file;
measured requests never do.

- `shared_prefix.jsonl`: 20 rows, one identical system turn (a support-bot policy) plus a different user
  question each, worded to demand a long, detailed, multi-part answer so every request reaches the 128-token cap (the
  earlier short questions stopped at 11-66 tokens, so engines did unequal work; checked: 40 of 40 requests at c4 gave 128 tokens). For prefix-caching runs. System turn is 1037 tokens rendered with the Qwen/Qwen2.5-0.5B-Instruct chat template.
- `shared_prefix_warmup.jsonl`: 5 rows, same system turn, questions not in the measured set. Populates a prefix
  cache without caching any whole measured prompt.
- `standard_warmup.jsonl`: 5 short single-turn prompts, none in `../prompts.jsonl`. Warm-up for the standard workload.
