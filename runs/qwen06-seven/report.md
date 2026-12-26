# Qwen3-0.6B-WickTrim-IQ3_M.gguf

Made from `Qwen/Qwen3-0.6B` with [WickTrim](https://github.com/MouseWurX/WickTrim), at the size of bartowski-Qwen_Qwen3-0.6B-IQ3_XXS, bartowski-Qwen_Qwen3-0.6B-Q2_K, mradermacher-Qwen3-0.6B.Q2_K, mradermacher-Qwen3-0.6B.i1-IQ3_XXS, mradermacher-Qwen3-0.6B.i1-Q2_K, unsloth-Qwen3-0.6B-Q3_K_M.

**Closer to the full model than every other file it was tested against, but it writes at under 90% of the speed of one of them.**

- Closer to the full model than stock IQ3_M on Wikipedia (KLD 0.0519 against 0.2476)
- Closer to the full model than stock IQ3_M on code (KLD 0.0351 against 0.1744)
- Closer to the full model than stock IQ3_M on medicine (KLD 0.0396 against 0.1986)
- Closer to the full model than stock IQ3_M on science and engineering (KLD 0.0396 against 0.2003)
- Closer to the full model than stock IQ3_M on math (KLD 0.0264 against 0.1433)
- Closer to the full model than stock IQ3_M on tool calls (KLD 0.0130 against 0.0786)
- Closer to the full model than stock IQ3_M on long chats (KLD 0.0295 against 0.1783)
- Against stock IQ3_M, overall: 81.2% less drift, every text counting the same
- Closer to the full model than llama.cpp planner on Wikipedia (KLD 0.0519 against 0.0800)
- Closer to the full model than llama.cpp planner on code (KLD 0.0351 against 0.0594)
- Closer to the full model than llama.cpp planner on medicine (KLD 0.0396 against 0.0654)
- Closer to the full model than llama.cpp planner on science and engineering (KLD 0.0396 against 0.0657)
- Closer to the full model than llama.cpp planner on math (KLD 0.0264 against 0.0448)
- Closer to the full model than llama.cpp planner on tool calls (KLD 0.0130 against 0.0263)
- Closer to the full model than llama.cpp planner on long chats (KLD 0.0295 against 0.0615)
- Against llama.cpp planner, overall: 43.0% less drift, every text counting the same
- Closer to the full model than bartowski-Qwen_Qwen3-0.6B-IQ3_XXS on Wikipedia (KLD 0.0519 against 0.6941)
- Closer to the full model than bartowski-Qwen_Qwen3-0.6B-IQ3_XXS on code (KLD 0.0351 against 0.5807)
- Closer to the full model than bartowski-Qwen_Qwen3-0.6B-IQ3_XXS on medicine (KLD 0.0396 against 0.6157)
- Closer to the full model than bartowski-Qwen_Qwen3-0.6B-IQ3_XXS on science and engineering (KLD 0.0396 against 0.6414)
- Closer to the full model than bartowski-Qwen_Qwen3-0.6B-IQ3_XXS on math (KLD 0.0264 against 0.4231)
- Closer to the full model than bartowski-Qwen_Qwen3-0.6B-IQ3_XXS on tool calls (KLD 0.0130 against 0.2563)
- Closer to the full model than bartowski-Qwen_Qwen3-0.6B-IQ3_XXS on long chats (KLD 0.0295 against 0.5540)
- Against bartowski-Qwen_Qwen3-0.6B-IQ3_XXS, overall: 93.9% less drift, every text counting the same
- Closer to the full model than bartowski-Qwen_Qwen3-0.6B-Q2_K on Wikipedia (KLD 0.0519 against 0.8787)
- Closer to the full model than bartowski-Qwen_Qwen3-0.6B-Q2_K on code (KLD 0.0351 against 0.8214)
- Closer to the full model than bartowski-Qwen_Qwen3-0.6B-Q2_K on medicine (KLD 0.0396 against 0.7894)
- Closer to the full model than bartowski-Qwen_Qwen3-0.6B-Q2_K on science and engineering (KLD 0.0396 against 0.7712)
- Closer to the full model than bartowski-Qwen_Qwen3-0.6B-Q2_K on math (KLD 0.0264 against 0.6073)
- Closer to the full model than bartowski-Qwen_Qwen3-0.6B-Q2_K on tool calls (KLD 0.0130 against 0.3571)
- Closer to the full model than bartowski-Qwen_Qwen3-0.6B-Q2_K on long chats (KLD 0.0295 against 0.7176)
- Against bartowski-Qwen_Qwen3-0.6B-Q2_K, overall: 95.4% less drift, every text counting the same
- Closer to the full model than mradermacher-Qwen3-0.6B.Q2_K on Wikipedia (KLD 0.0519 against 3.1067)
- Closer to the full model than mradermacher-Qwen3-0.6B.Q2_K on code (KLD 0.0351 against 2.7815)
- Closer to the full model than mradermacher-Qwen3-0.6B.Q2_K on medicine (KLD 0.0396 against 2.7342)
- Closer to the full model than mradermacher-Qwen3-0.6B.Q2_K on science and engineering (KLD 0.0396 against 2.7133)
- Closer to the full model than mradermacher-Qwen3-0.6B.Q2_K on math (KLD 0.0264 against 2.3299)
- Closer to the full model than mradermacher-Qwen3-0.6B.Q2_K on tool calls (KLD 0.0130 against 1.4017)
- Closer to the full model than mradermacher-Qwen3-0.6B.Q2_K on long chats (KLD 0.0295 against 2.5787)
- Against mradermacher-Qwen3-0.6B.Q2_K, overall: 98.7% less drift, every text counting the same
- Closer to the full model than mradermacher-Qwen3-0.6B.i1-IQ3_XXS on Wikipedia (KLD 0.0519 against 0.6985)
- Closer to the full model than mradermacher-Qwen3-0.6B.i1-IQ3_XXS on code (KLD 0.0351 against 0.5921)
- Closer to the full model than mradermacher-Qwen3-0.6B.i1-IQ3_XXS on medicine (KLD 0.0396 against 0.6306)
- Closer to the full model than mradermacher-Qwen3-0.6B.i1-IQ3_XXS on science and engineering (KLD 0.0396 against 0.6750)
- Closer to the full model than mradermacher-Qwen3-0.6B.i1-IQ3_XXS on math (KLD 0.0264 against 0.4300)
- Closer to the full model than mradermacher-Qwen3-0.6B.i1-IQ3_XXS on tool calls (KLD 0.0130 against 0.2639)
- Closer to the full model than mradermacher-Qwen3-0.6B.i1-IQ3_XXS on long chats (KLD 0.0295 against 0.5393)
- Against mradermacher-Qwen3-0.6B.i1-IQ3_XXS, overall: 94.0% less drift, every text counting the same
- Closer to the full model than mradermacher-Qwen3-0.6B.i1-Q2_K on Wikipedia (KLD 0.0519 against 0.8852)
- Closer to the full model than mradermacher-Qwen3-0.6B.i1-Q2_K on code (KLD 0.0351 against 0.8369)
- Closer to the full model than mradermacher-Qwen3-0.6B.i1-Q2_K on medicine (KLD 0.0396 against 0.7819)
- Closer to the full model than mradermacher-Qwen3-0.6B.i1-Q2_K on science and engineering (KLD 0.0396 against 0.7631)
- Closer to the full model than mradermacher-Qwen3-0.6B.i1-Q2_K on math (KLD 0.0264 against 0.6046)
- Closer to the full model than mradermacher-Qwen3-0.6B.i1-Q2_K on tool calls (KLD 0.0130 against 0.3409)
- Closer to the full model than mradermacher-Qwen3-0.6B.i1-Q2_K on long chats (KLD 0.0295 against 0.7425)
- Against mradermacher-Qwen3-0.6B.i1-Q2_K, overall: 95.4% less drift, every text counting the same
- Closer to the full model than unsloth-Qwen3-0.6B-Q3_K_M on Wikipedia (KLD 0.0519 against 0.2283)
- Closer to the full model than unsloth-Qwen3-0.6B-Q3_K_M on code (KLD 0.0351 against 0.1775)
- Closer to the full model than unsloth-Qwen3-0.6B-Q3_K_M on medicine (KLD 0.0396 against 0.1783)
- Closer to the full model than unsloth-Qwen3-0.6B-Q3_K_M on science and engineering (KLD 0.0396 against 0.1827)
- Closer to the full model than unsloth-Qwen3-0.6B-Q3_K_M on math (KLD 0.0264 against 0.1368)
- Closer to the full model than unsloth-Qwen3-0.6B-Q3_K_M on tool calls (KLD 0.0130 against 0.0816)
- Closer to the full model than unsloth-Qwen3-0.6B-Q3_K_M on long chats (KLD 0.0295 against 0.1782)
- Against unsloth-Qwen3-0.6B-Q3_K_M, overall: 80.4% less drift, every text counting the same
- Writes at 82% of bartowski-Qwen_Qwen3-0.6B-Q2_K's speed
- Writes at 77% of mradermacher-Qwen3-0.6B.i1-Q2_K's speed
- Writes at 86% of unsloth-Qwen3-0.6B-Q3_K_M's speed

Nothing below was read before the test: not for the importance matrix, not for the prices, not for the rounding. The check of the plan before the rounding did read it, as pass or fail.

## Test: Wikipedia (wikitext-2)

| File | Size | KLD (lower is closer) | Same next word | Writing speed |
|---|---|---|---|---|
| WickTrim | 0.35 GB | 0.0519 ± 0.0005 | 88.2% | 34.9 t/s |
| stock IQ3_M | 0.34 GB | 0.2476 ± 0.0018 | 75.6% | 20.1 t/s |
| llama.cpp planner | 0.35 GB | 0.0800 ± 0.0007 | 85.9% | 33.8 t/s |
| bartowski-Qwen_Qwen3-0.6B-IQ3_XXS | 0.35 GB | 0.6941 ± 0.0045 | 63.0% | 20.5 t/s |
| bartowski-Qwen_Qwen3-0.6B-Q2_K | 0.35 GB | 0.8787 ± 0.0057 | 58.7% | 42.1 t/s |
| mradermacher-Qwen3-0.6B.Q2_K | 0.35 GB | 3.1067 ± 0.0134 | 31.5% | 38.7 t/s |
| mradermacher-Qwen3-0.6B.i1-IQ3_XXS | 0.35 GB | 0.6985 ± 0.0046 | 62.8% | 20.8 t/s |
| mradermacher-Qwen3-0.6B.i1-Q2_K | 0.35 GB | 0.8852 ± 0.0057 | 58.7% | 44.8 t/s |
| unsloth-Qwen3-0.6B-Q3_K_M | 0.35 GB | 0.2283 ± 0.0018 | 77.5% | 40.3 t/s |

## Test: code

| File | Size | KLD (lower is closer) | Same next word | Writing speed |
|---|---|---|---|---|
| WickTrim | 0.35 GB | 0.0351 ± 0.0005 | 92.8% | 34.9 t/s |
| stock IQ3_M | 0.34 GB | 0.1744 ± 0.0019 | 85.1% | 20.1 t/s |
| llama.cpp planner | 0.35 GB | 0.0594 ± 0.0008 | 91.0% | 33.8 t/s |
| bartowski-Qwen_Qwen3-0.6B-IQ3_XXS | 0.35 GB | 0.5807 ± 0.0053 | 73.6% | 20.5 t/s |
| bartowski-Qwen_Qwen3-0.6B-Q2_K | 0.35 GB | 0.8214 ± 0.0067 | 68.2% | 42.1 t/s |
| mradermacher-Qwen3-0.6B.Q2_K | 0.35 GB | 2.7815 ± 0.0158 | 42.4% | 38.7 t/s |
| mradermacher-Qwen3-0.6B.i1-IQ3_XXS | 0.35 GB | 0.5921 ± 0.0054 | 73.4% | 20.8 t/s |
| mradermacher-Qwen3-0.6B.i1-Q2_K | 0.35 GB | 0.8369 ± 0.0068 | 68.2% | 44.8 t/s |
| unsloth-Qwen3-0.6B-Q3_K_M | 0.35 GB | 0.1775 ± 0.0019 | 85.2% | 40.3 t/s |

## Test: medicine

| File | Size | KLD (lower is closer) | Same next word | Writing speed |
|---|---|---|---|---|
| WickTrim | 0.35 GB | 0.0396 ± 0.0004 | 89.7% | 34.9 t/s |
| stock IQ3_M | 0.34 GB | 0.1986 ± 0.0019 | 79.2% | 20.1 t/s |
| llama.cpp planner | 0.35 GB | 0.0654 ± 0.0007 | 86.9% | 33.8 t/s |
| bartowski-Qwen_Qwen3-0.6B-IQ3_XXS | 0.35 GB | 0.6157 ± 0.0046 | 65.7% | 20.5 t/s |
| bartowski-Qwen_Qwen3-0.6B-Q2_K | 0.35 GB | 0.7894 ± 0.0059 | 62.4% | 42.1 t/s |
| mradermacher-Qwen3-0.6B.Q2_K | 0.35 GB | 2.7342 ± 0.0130 | 33.7% | 38.7 t/s |
| mradermacher-Qwen3-0.6B.i1-IQ3_XXS | 0.35 GB | 0.6306 ± 0.0046 | 65.4% | 20.8 t/s |
| mradermacher-Qwen3-0.6B.i1-Q2_K | 0.35 GB | 0.7819 ± 0.0058 | 62.3% | 44.8 t/s |
| unsloth-Qwen3-0.6B-Q3_K_M | 0.35 GB | 0.1783 ± 0.0017 | 80.0% | 40.3 t/s |

## Test: science and engineering

| File | Size | KLD (lower is closer) | Same next word | Writing speed |
|---|---|---|---|---|
| WickTrim | 0.35 GB | 0.0396 ± 0.0004 | 90.3% | 34.9 t/s |
| stock IQ3_M | 0.34 GB | 0.2003 ± 0.0017 | 79.7% | 20.1 t/s |
| llama.cpp planner | 0.35 GB | 0.0657 ± 0.0006 | 87.6% | 33.8 t/s |
| bartowski-Qwen_Qwen3-0.6B-IQ3_XXS | 0.35 GB | 0.6414 ± 0.0047 | 66.3% | 20.5 t/s |
| bartowski-Qwen_Qwen3-0.6B-Q2_K | 0.35 GB | 0.7712 ± 0.0055 | 63.3% | 42.1 t/s |
| mradermacher-Qwen3-0.6B.Q2_K | 0.35 GB | 2.7133 ± 0.0126 | 34.5% | 38.7 t/s |
| mradermacher-Qwen3-0.6B.i1-IQ3_XXS | 0.35 GB | 0.6750 ± 0.0049 | 65.8% | 20.8 t/s |
| mradermacher-Qwen3-0.6B.i1-Q2_K | 0.35 GB | 0.7631 ± 0.0054 | 63.1% | 44.8 t/s |
| unsloth-Qwen3-0.6B-Q3_K_M | 0.35 GB | 0.1827 ± 0.0016 | 80.9% | 40.3 t/s |

## Test: math

| File | Size | KLD (lower is closer) | Same next word | Writing speed |
|---|---|---|---|---|
| WickTrim | 0.35 GB | 0.0264 ± 0.0003 | 93.9% | 34.9 t/s |
| stock IQ3_M | 0.34 GB | 0.1433 ± 0.0015 | 86.1% | 20.1 t/s |
| llama.cpp planner | 0.35 GB | 0.0448 ± 0.0005 | 92.2% | 33.8 t/s |
| bartowski-Qwen_Qwen3-0.6B-IQ3_XXS | 0.35 GB | 0.4231 ± 0.0037 | 76.6% | 20.5 t/s |
| bartowski-Qwen_Qwen3-0.6B-Q2_K | 0.35 GB | 0.6073 ± 0.0050 | 71.6% | 42.1 t/s |
| mradermacher-Qwen3-0.6B.Q2_K | 0.35 GB | 2.3299 ± 0.0121 | 41.2% | 38.7 t/s |
| mradermacher-Qwen3-0.6B.i1-IQ3_XXS | 0.35 GB | 0.4300 ± 0.0037 | 76.3% | 20.8 t/s |
| mradermacher-Qwen3-0.6B.i1-Q2_K | 0.35 GB | 0.6046 ± 0.0049 | 71.3% | 44.8 t/s |
| unsloth-Qwen3-0.6B-Q3_K_M | 0.35 GB | 0.1368 ± 0.0014 | 86.8% | 40.3 t/s |

## Test: tool calls

| File | Size | KLD (lower is closer) | Same next word | Writing speed |
|---|---|---|---|---|
| WickTrim | 0.35 GB | 0.0130 ± 0.0005 | 97.7% | 34.9 t/s |
| stock IQ3_M | 0.34 GB | 0.0786 ± 0.0033 | 94.5% | 20.1 t/s |
| llama.cpp planner | 0.35 GB | 0.0263 ± 0.0012 | 96.6% | 33.8 t/s |
| bartowski-Qwen_Qwen3-0.6B-IQ3_XXS | 0.35 GB | 0.2563 ± 0.0078 | 89.9% | 20.5 t/s |
| bartowski-Qwen_Qwen3-0.6B-Q2_K | 0.35 GB | 0.3571 ± 0.0100 | 87.3% | 42.1 t/s |
| mradermacher-Qwen3-0.6B.Q2_K | 0.35 GB | 1.4017 ± 0.0256 | 69.4% | 38.7 t/s |
| mradermacher-Qwen3-0.6B.i1-IQ3_XXS | 0.35 GB | 0.2639 ± 0.0079 | 89.9% | 20.8 t/s |
| mradermacher-Qwen3-0.6B.i1-Q2_K | 0.35 GB | 0.3409 ± 0.0091 | 87.8% | 44.8 t/s |
| unsloth-Qwen3-0.6B-Q3_K_M | 0.35 GB | 0.0816 ± 0.0031 | 94.3% | 40.3 t/s |

## Test: long chats

| File | Size | KLD (lower is closer) | Same next word | Writing speed |
|---|---|---|---|---|
| WickTrim | 0.35 GB | 0.0295 ± 0.0009 | 94.0% | 34.9 t/s |
| stock IQ3_M | 0.34 GB | 0.1783 ± 0.0056 | 87.1% | 20.1 t/s |
| llama.cpp planner | 0.35 GB | 0.0615 ± 0.0023 | 92.1% | 33.8 t/s |
| bartowski-Qwen_Qwen3-0.6B-IQ3_XXS | 0.35 GB | 0.5540 ± 0.0144 | 79.7% | 20.5 t/s |
| bartowski-Qwen_Qwen3-0.6B-Q2_K | 0.35 GB | 0.7176 ± 0.0176 | 76.6% | 42.1 t/s |
| mradermacher-Qwen3-0.6B.Q2_K | 0.35 GB | 2.5787 ± 0.0450 | 51.7% | 38.7 t/s |
| mradermacher-Qwen3-0.6B.i1-IQ3_XXS | 0.35 GB | 0.5393 ± 0.0138 | 79.6% | 20.8 t/s |
| mradermacher-Qwen3-0.6B.i1-Q2_K | 0.35 GB | 0.7425 ± 0.0181 | 76.9% | 44.8 t/s |
| unsloth-Qwen3-0.6B-Q3_K_M | 0.35 GB | 0.1782 ± 0.0060 | 87.8% | 40.3 t/s |

KLD is how far the file's next-word odds are from the full model's. It does not say how well the file does a job; test that on your own work.

## What was done

- Text read: text on Wikipedia, code, medicine, science and engineering, math, tool calls, long chats, inside the model's own chat turn, as is every text it was tested on.
- 310 weights were planned: 113 at F32, 81 at IQ4_XS, 70 at Q5_K, 40 at Q4_K, 2 at Q6_K, 2 at IQ3_S, 1 at Q5_0, 1 at Q5_1.
- Before the plan, every part of the model was squeezed alone at every size and tested:

  - PARTS CHECK, from the files
  - In the model's own list: 310 tensors
  - Kept at full size: 113, 0.01% of the weights (one row of numbers)
  - To test: 197 parts, each alone at every size = 4,728 tests, each on code and long and math and medicine and science and tools and wiki
  - Tested at every size: 197 of 197 parts (4,728 of 4,728 tests)
  - RESULT: every part was tested alone at every size

- Before the rounding, the plan was held against these finished files on new text of every kind, and was closer: llama.cpp planner, bartowski-Qwen_Qwen3-0.6B-IQ3_XXS, bartowski-Qwen_Qwen3-0.6B-Q2_K, mradermacher-Qwen3-0.6B.Q2_K, mradermacher-Qwen3-0.6B.i1-IQ3_XXS, mradermacher-Qwen3-0.6B.i1-Q2_K, unsloth-Qwen3-0.6B-Q3_K_M.
- The plan as a whole model, against what its parts foretold: plan-1, all texts: foretold 0.05965, the whole model measures 0.05340, 0.90 times.
- The plan as a whole model, against what its parts foretold: plan-1, wiki: foretold 0.07610, the whole model measures 0.07279, 0.96 times.
- The plan as a whole model, against what its parts foretold: plan-1, code: foretold 0.08167, the whole model measures 0.06592, 0.81 times.
- The plan as a whole model, against what its parts foretold: plan-1, medicine: foretold 0.06167, the whole model measures 0.05767, 0.94 times.
- The plan as a whole model, against what its parts foretold: plan-1, science: foretold 0.06091, the whole model measures 0.05896, 0.97 times.
- The plan as a whole model, against what its parts foretold: plan-1, math: foretold 0.05559, the whole model measures 0.05149, 0.93 times.
- The plan as a whole model, against what its parts foretold: plan-1, tools: foretold 0.03369, the whole model measures 0.02809, 0.83 times.
- The plan as a whole model, against what its parts foretold: plan-1, long: foretold 0.05104, the whole model measures 0.04224, 0.83 times.
- The plan as a whole model, against what its parts foretold: plan-1 is taken.
- Planned from half of the test text, it would be 2.2% worse on the other half than a plan made for that.
- The full model's own perplexity on the texts behind the prices: wiki 24.4, code 4.5, medicine 14.8, science 12.3, math 7.3, tools 2.7, long 5.0. Over 25 means that it reads them badly, as small models do.
- Better rounding was used: KLD before and after: Wikipedia 0.0724 and 0.0529, code 0.0531 and 0.0389, medicine 0.0593 and 0.0421, science and engineering 0.0532 and 0.0379, math 0.0371 and 0.0255, tool calls 0.0211 and 0.0141, long chats 0.0442 and 0.0269.
- llama.cpp unknown.
- sha256 `39b756eab0c67821a548d3c134aca81fdcce8697f2c72b656ba4f5901e66c4c5`

Credits: see CREDITS.md in the WickTrim repository. The model's own licence still applies to this file.
