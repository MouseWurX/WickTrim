# Qwen3-0.6B-WickTrim-IQ4_XS.gguf

Made from `Qwen/Qwen3-0.6B` with [WickTrim](https://github.com/MouseWurX/WickTrim), at the size of unsloth--Qwen3-0.6B-IQ4_XS, openwalrus--Qwen3-0.6B-IQ4_XS, Jeney--Qwen3-0.6B-IQ4_XS.

**Closer to the full model than every other file it was tested against.**

- Closer to the full model than stock IQ4_XS on Wikipedia (KLD 0.0358 against 0.0883)
- Closer to the full model than stock IQ4_XS on code (KLD 0.0237 against 0.0665)
- Closer to the full model than stock IQ4_XS on medicine (KLD 0.0269 against 0.0717)
- Closer to the full model than stock IQ4_XS on science and engineering (KLD 0.0272 against 0.0740)
- Closer to the full model than stock IQ4_XS on math (KLD 0.0175 against 0.0514)
- Closer to the full model than stock IQ4_XS on tool calls (KLD 0.0082 against 0.0304)
- Closer to the full model than stock IQ4_XS on long chats (KLD 0.0196 against 0.0707)
- Against stock IQ4_XS, overall: 66.2% less drift, every text counting the same
- Closer to the full model than llama.cpp planner on Wikipedia (KLD 0.0358 against 0.0629)
- Closer to the full model than llama.cpp planner on code (KLD 0.0237 against 0.0467)
- Closer to the full model than llama.cpp planner on medicine (KLD 0.0269 against 0.0505)
- Closer to the full model than llama.cpp planner on science and engineering (KLD 0.0272 against 0.0511)
- Closer to the full model than llama.cpp planner on math (KLD 0.0175 against 0.0356)
- Closer to the full model than llama.cpp planner on tool calls (KLD 0.0082 against 0.0213)
- Closer to the full model than llama.cpp planner on long chats (KLD 0.0196 against 0.0502)
- Against llama.cpp planner, overall: 51.8% less drift, every text counting the same
- Closer to the full model than unsloth--Qwen3-0.6B-IQ4_XS on Wikipedia (KLD 0.0358 against 0.0870)
- Closer to the full model than unsloth--Qwen3-0.6B-IQ4_XS on code (KLD 0.0237 against 0.0663)
- Closer to the full model than unsloth--Qwen3-0.6B-IQ4_XS on medicine (KLD 0.0269 against 0.0716)
- Closer to the full model than unsloth--Qwen3-0.6B-IQ4_XS on science and engineering (KLD 0.0272 against 0.0737)
- Closer to the full model than unsloth--Qwen3-0.6B-IQ4_XS on math (KLD 0.0175 against 0.0533)
- Closer to the full model than unsloth--Qwen3-0.6B-IQ4_XS on tool calls (KLD 0.0082 against 0.0299)
- Closer to the full model than unsloth--Qwen3-0.6B-IQ4_XS on long chats (KLD 0.0196 against 0.0677)
- Against unsloth--Qwen3-0.6B-IQ4_XS, overall: 66.0% less drift, every text counting the same
- Closer to the full model than openwalrus--Qwen3-0.6B-IQ4_XS on Wikipedia (KLD 0.0358 against 0.0870)
- Closer to the full model than openwalrus--Qwen3-0.6B-IQ4_XS on code (KLD 0.0237 against 0.0663)
- Closer to the full model than openwalrus--Qwen3-0.6B-IQ4_XS on medicine (KLD 0.0269 against 0.0716)
- Closer to the full model than openwalrus--Qwen3-0.6B-IQ4_XS on science and engineering (KLD 0.0272 against 0.0737)
- Closer to the full model than openwalrus--Qwen3-0.6B-IQ4_XS on math (KLD 0.0175 against 0.0533)
- Closer to the full model than openwalrus--Qwen3-0.6B-IQ4_XS on tool calls (KLD 0.0082 against 0.0299)
- Closer to the full model than openwalrus--Qwen3-0.6B-IQ4_XS on long chats (KLD 0.0196 against 0.0677)
- Against openwalrus--Qwen3-0.6B-IQ4_XS, overall: 66.0% less drift, every text counting the same
- Closer to the full model than Jeney--Qwen3-0.6B-IQ4_XS on Wikipedia (KLD 0.0358 against 0.0870)
- Closer to the full model than Jeney--Qwen3-0.6B-IQ4_XS on code (KLD 0.0237 against 0.0663)
- Closer to the full model than Jeney--Qwen3-0.6B-IQ4_XS on medicine (KLD 0.0269 against 0.0716)
- Closer to the full model than Jeney--Qwen3-0.6B-IQ4_XS on science and engineering (KLD 0.0272 against 0.0737)
- Closer to the full model than Jeney--Qwen3-0.6B-IQ4_XS on math (KLD 0.0175 against 0.0533)
- Closer to the full model than Jeney--Qwen3-0.6B-IQ4_XS on tool calls (KLD 0.0082 against 0.0299)
- Closer to the full model than Jeney--Qwen3-0.6B-IQ4_XS on long chats (KLD 0.0196 against 0.0677)
- Against Jeney--Qwen3-0.6B-IQ4_XS, overall: 66.0% less drift, every text counting the same

Nothing below was read before the test: not for the importance matrix, not for the prices, not for the rounding. The check of the plan before the rounding did read it, as pass or fail.

## Test: Wikipedia (wikitext-2)

| File | Size | KLD (lower is closer) | Same next word | Writing speed |
|---|---|---|---|---|
| WickTrim | 0.37 GB | 0.0358 ± 0.0003 | 90.0% | 809.9 t/s |
| stock IQ4_XS | 0.37 GB | 0.0883 ± 0.0008 | 85.3% | 795.7 t/s |
| llama.cpp planner | 0.37 GB | 0.0629 ± 0.0006 | 87.3% | 810.0 t/s |
| unsloth--Qwen3-0.6B-IQ4_XS | 0.37 GB | 0.0870 ± 0.0008 | 85.2% | 819.2 t/s |
| openwalrus--Qwen3-0.6B-IQ4_XS | 0.37 GB | 0.0870 ± 0.0008 | 85.2% | 822.6 t/s |
| Jeney--Qwen3-0.6B-IQ4_XS | 0.37 GB | 0.0870 ± 0.0008 | 85.2% | 809.3 t/s |

## Test: code

| File | Size | KLD (lower is closer) | Same next word | Writing speed |
|---|---|---|---|---|
| WickTrim | 0.37 GB | 0.0237 ± 0.0003 | 94.2% | 809.9 t/s |
| stock IQ4_XS | 0.37 GB | 0.0665 ± 0.0009 | 90.8% | 795.7 t/s |
| llama.cpp planner | 0.37 GB | 0.0467 ± 0.0007 | 92.2% | 810.0 t/s |
| unsloth--Qwen3-0.6B-IQ4_XS | 0.37 GB | 0.0663 ± 0.0009 | 90.7% | 819.2 t/s |
| openwalrus--Qwen3-0.6B-IQ4_XS | 0.37 GB | 0.0663 ± 0.0009 | 90.7% | 822.6 t/s |
| Jeney--Qwen3-0.6B-IQ4_XS | 0.37 GB | 0.0663 ± 0.0009 | 90.7% | 809.3 t/s |

## Test: medicine

| File | Size | KLD (lower is closer) | Same next word | Writing speed |
|---|---|---|---|---|
| WickTrim | 0.37 GB | 0.0269 ± 0.0003 | 91.2% | 809.9 t/s |
| stock IQ4_XS | 0.37 GB | 0.0717 ± 0.0008 | 86.9% | 795.7 t/s |
| llama.cpp planner | 0.37 GB | 0.0505 ± 0.0005 | 88.8% | 810.0 t/s |
| unsloth--Qwen3-0.6B-IQ4_XS | 0.37 GB | 0.0716 ± 0.0008 | 87.0% | 819.2 t/s |
| openwalrus--Qwen3-0.6B-IQ4_XS | 0.37 GB | 0.0716 ± 0.0008 | 87.0% | 822.6 t/s |
| Jeney--Qwen3-0.6B-IQ4_XS | 0.37 GB | 0.0716 ± 0.0008 | 87.0% | 809.3 t/s |

## Test: science and engineering

| File | Size | KLD (lower is closer) | Same next word | Writing speed |
|---|---|---|---|---|
| WickTrim | 0.37 GB | 0.0272 ± 0.0002 | 91.7% | 809.9 t/s |
| stock IQ4_XS | 0.37 GB | 0.0740 ± 0.0007 | 87.2% | 795.7 t/s |
| llama.cpp planner | 0.37 GB | 0.0511 ± 0.0005 | 89.5% | 810.0 t/s |
| unsloth--Qwen3-0.6B-IQ4_XS | 0.37 GB | 0.0737 ± 0.0008 | 87.5% | 819.2 t/s |
| openwalrus--Qwen3-0.6B-IQ4_XS | 0.37 GB | 0.0737 ± 0.0008 | 87.5% | 822.6 t/s |
| Jeney--Qwen3-0.6B-IQ4_XS | 0.37 GB | 0.0737 ± 0.0008 | 87.5% | 809.3 t/s |

## Test: math

| File | Size | KLD (lower is closer) | Same next word | Writing speed |
|---|---|---|---|---|
| WickTrim | 0.37 GB | 0.0175 ± 0.0002 | 94.9% | 809.9 t/s |
| stock IQ4_XS | 0.37 GB | 0.0514 ± 0.0006 | 91.9% | 795.7 t/s |
| llama.cpp planner | 0.37 GB | 0.0356 ± 0.0004 | 93.1% | 810.0 t/s |
| unsloth--Qwen3-0.6B-IQ4_XS | 0.37 GB | 0.0533 ± 0.0006 | 91.7% | 819.2 t/s |
| openwalrus--Qwen3-0.6B-IQ4_XS | 0.37 GB | 0.0533 ± 0.0006 | 91.7% | 822.6 t/s |
| Jeney--Qwen3-0.6B-IQ4_XS | 0.37 GB | 0.0533 ± 0.0006 | 91.7% | 809.3 t/s |

## Test: tool calls

| File | Size | KLD (lower is closer) | Same next word | Writing speed |
|---|---|---|---|---|
| WickTrim | 0.37 GB | 0.0082 ± 0.0003 | 98.2% | 809.9 t/s |
| stock IQ4_XS | 0.37 GB | 0.0304 ± 0.0014 | 96.6% | 795.7 t/s |
| llama.cpp planner | 0.37 GB | 0.0213 ± 0.0010 | 97.0% | 810.0 t/s |
| unsloth--Qwen3-0.6B-IQ4_XS | 0.37 GB | 0.0299 ± 0.0015 | 96.6% | 819.2 t/s |
| openwalrus--Qwen3-0.6B-IQ4_XS | 0.37 GB | 0.0299 ± 0.0015 | 96.6% | 822.6 t/s |
| Jeney--Qwen3-0.6B-IQ4_XS | 0.37 GB | 0.0299 ± 0.0015 | 96.6% | 809.3 t/s |

## Test: long chats

| File | Size | KLD (lower is closer) | Same next word | Writing speed |
|---|---|---|---|---|
| WickTrim | 0.37 GB | 0.0196 ± 0.0007 | 95.2% | 809.9 t/s |
| stock IQ4_XS | 0.37 GB | 0.0707 ± 0.0025 | 91.6% | 795.7 t/s |
| llama.cpp planner | 0.37 GB | 0.0502 ± 0.0021 | 93.0% | 810.0 t/s |
| unsloth--Qwen3-0.6B-IQ4_XS | 0.37 GB | 0.0677 ± 0.0023 | 91.5% | 819.2 t/s |
| openwalrus--Qwen3-0.6B-IQ4_XS | 0.37 GB | 0.0677 ± 0.0023 | 91.5% | 822.6 t/s |
| Jeney--Qwen3-0.6B-IQ4_XS | 0.37 GB | 0.0677 ± 0.0023 | 91.5% | 809.3 t/s |

KLD is how far the file's next-word odds are from the full model's. It does not say how well the file does a job; test that on your own work.

## What was done

- Text read: text on Wikipedia, code, medicine, science and engineering, math, tool calls, long chats, inside the model's own chat turn, as is every text it was tested on.
- 310 weights were planned: 123 at Q5_K, 113 at F32, 43 at IQ4_XS, 26 at Q4_K, 4 at Q6_K, 1 at Q5_1.
- Before the plan, every part of the model was squeezed alone at every size and tested:

  - PARTS CHECK, from the files
  - In the model's own list: 310 tensors
  - Kept at full size: 113, 0.01% of the weights (one row of numbers)
  - To test: 197 parts, each alone at every size = 4,728 tests, each on code and long and math and medicine and science and tools and wiki
  - Tested at every size: 197 of 197 parts (4,728 of 4,728 tests)
  - RESULT: every part was tested alone at every size

- Before the rounding, the plan was held against these finished files on new text of every kind, and was closer: stock IQ4_XS, llama.cpp planner, unsloth--Qwen3-0.6B-IQ4_XS, openwalrus--Qwen3-0.6B-IQ4_XS, Jeney--Qwen3-0.6B-IQ4_XS.
- The plan as a whole model, against what its parts foretold: plan-1, all texts: foretold 0.03885, the whole model measures 0.03868, 1.00 times.
- The plan as a whole model, against what its parts foretold: plan-1, wiki: foretold 0.05116, the whole model measures 0.05072, 0.99 times.
- The plan as a whole model, against what its parts foretold: plan-1, code: foretold 0.05240, the whole model measures 0.05050, 0.96 times.
- The plan as a whole model, against what its parts foretold: plan-1, medicine: foretold 0.04066, the whole model measures 0.04152, 1.02 times.
- The plan as a whole model, against what its parts foretold: plan-1, science: foretold 0.03980, the whole model measures 0.04053, 1.02 times.
- The plan as a whole model, against what its parts foretold: plan-1, math: foretold 0.03575, the whole model measures 0.03553, 0.99 times.
- The plan as a whole model, against what its parts foretold: plan-1, tools: foretold 0.02187, the whole model measures 0.01999, 0.91 times.
- The plan as a whole model, against what its parts foretold: plan-1, long: foretold 0.03256, the whole model measures 0.03516, 1.08 times.
- The plan as a whole model, against what its parts foretold: plan-1 is taken.
- Planned from half of the test text, it would be 4.4% worse on the other half than a plan made for that.
- The full model's own perplexity on the texts behind the prices: wiki 24.4, code 4.5, medicine 14.8, science 12.3, math 7.3, tools 2.7, long 5.0. Over 25 means that it reads them badly, as small models do.
- Better rounding was used: KLD before and after: Wikipedia 0.0501 and 0.0366, code 0.0361 and 0.0260, medicine 0.0413 and 0.0288, science and engineering 0.0375 and 0.0265, math 0.0244 and 0.0169, tool calls 0.0133 and 0.0098, long chats 0.0277 and 0.0177.
- llama.cpp de66854b3240.
- sha256 `e0bc47f1ae48fd92480d3e107e89956349d97ce5256f128c2556b56b50158d0c`

Credits: see CREDITS.md in the WickTrim repository. The model's own licence still applies to this file.
