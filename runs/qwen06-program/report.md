# Qwen3-0.6B-WickTrim-IQ3_M.gguf

Made from `Qwen/Qwen3-0.6B` with [WickTrim](https://github.com/MouseWurX/WickTrim), at the size of bartowski-Qwen_Qwen3-0.6B-IQ3_XXS, bartowski-Qwen_Qwen3-0.6B-Q2_K, mradermacher-Qwen3-0.6B.Q2_K, mradermacher-Qwen3-0.6B.i1-IQ3_XXS, mradermacher-Qwen3-0.6B.i1-Q2_K, unsloth-Qwen3-0.6B-Q3_K_M.

**Closer to the full model than every other file it was tested against, but it writes at under 90% of the speed of one of them.**

- Closer to the full model than stock IQ3_M on Wikipedia (KLD 0.0492 against 0.2520)
- Closer to the full model than stock IQ3_M on code (KLD 0.0339 against 0.1740)
- Closer to the full model than llama.cpp planner on Wikipedia (KLD 0.0492 against 0.0809)
- Closer to the full model than llama.cpp planner on code (KLD 0.0339 against 0.0587)
- Closer to the full model than bartowski-Qwen_Qwen3-0.6B-IQ3_XXS on Wikipedia (KLD 0.0492 against 0.6941)
- Closer to the full model than bartowski-Qwen_Qwen3-0.6B-IQ3_XXS on code (KLD 0.0339 against 0.5807)
- Closer to the full model than bartowski-Qwen_Qwen3-0.6B-Q2_K on Wikipedia (KLD 0.0492 against 0.8787)
- Closer to the full model than bartowski-Qwen_Qwen3-0.6B-Q2_K on code (KLD 0.0339 against 0.8214)
- Closer to the full model than mradermacher-Qwen3-0.6B.Q2_K on Wikipedia (KLD 0.0492 against 3.1067)
- Closer to the full model than mradermacher-Qwen3-0.6B.Q2_K on code (KLD 0.0339 against 2.7815)
- Closer to the full model than mradermacher-Qwen3-0.6B.i1-IQ3_XXS on Wikipedia (KLD 0.0492 against 0.6985)
- Closer to the full model than mradermacher-Qwen3-0.6B.i1-IQ3_XXS on code (KLD 0.0339 against 0.5921)
- Closer to the full model than mradermacher-Qwen3-0.6B.i1-Q2_K on Wikipedia (KLD 0.0492 against 0.8852)
- Closer to the full model than mradermacher-Qwen3-0.6B.i1-Q2_K on code (KLD 0.0339 against 0.8369)
- Closer to the full model than unsloth-Qwen3-0.6B-Q3_K_M on Wikipedia (KLD 0.0492 against 0.2283)
- Closer to the full model than unsloth-Qwen3-0.6B-Q3_K_M on code (KLD 0.0339 against 0.1775)
- Writes at 90% of bartowski-Qwen_Qwen3-0.6B-Q2_K's speed

## Test: wikitext-2

| File | Size | KLD (lower is closer) | Same next word | Writing speed |
|---|---|---|---|---|
| WickTrim | 0.35 GB | 0.0492 ± 0.0004 | 88.5% | 41.9 t/s |
| stock IQ3_M | 0.34 GB | 0.2520 ± 0.0018 | 75.0% | 30.6 t/s |
| llama.cpp planner | 0.35 GB | 0.0809 ± 0.0007 | 85.4% | 44.1 t/s |
| bartowski-Qwen_Qwen3-0.6B-IQ3_XXS | 0.35 GB | 0.6941 ± 0.0045 | 63.0% | 28.9 t/s |
| bartowski-Qwen_Qwen3-0.6B-Q2_K | 0.35 GB | 0.8787 ± 0.0057 | 58.7% | 46.8 t/s |
| mradermacher-Qwen3-0.6B.Q2_K | 0.35 GB | 3.1067 ± 0.0134 | 31.5% | 45.8 t/s |
| mradermacher-Qwen3-0.6B.i1-IQ3_XXS | 0.35 GB | 0.6985 ± 0.0046 | 62.8% | 28.1 t/s |
| mradermacher-Qwen3-0.6B.i1-Q2_K | 0.35 GB | 0.8852 ± 0.0057 | 58.7% | 44.6 t/s |
| unsloth-Qwen3-0.6B-Q3_K_M | 0.35 GB | 0.2283 ± 0.0018 | 77.5% | 43.5 t/s |

## Test: source code that nothing was planned on

| File | Size | KLD (lower is closer) | Same next word | Writing speed |
|---|---|---|---|---|
| WickTrim | 0.35 GB | 0.0339 ± 0.0005 | 93.1% | 41.9 t/s |
| stock IQ3_M | 0.34 GB | 0.1740 ± 0.0019 | 85.0% | 30.6 t/s |
| llama.cpp planner | 0.35 GB | 0.0587 ± 0.0008 | 91.1% | 44.1 t/s |
| bartowski-Qwen_Qwen3-0.6B-IQ3_XXS | 0.35 GB | 0.5807 ± 0.0053 | 73.6% | 28.9 t/s |
| bartowski-Qwen_Qwen3-0.6B-Q2_K | 0.35 GB | 0.8214 ± 0.0067 | 68.2% | 46.8 t/s |
| mradermacher-Qwen3-0.6B.Q2_K | 0.35 GB | 2.7815 ± 0.0158 | 42.4% | 45.8 t/s |
| mradermacher-Qwen3-0.6B.i1-IQ3_XXS | 0.35 GB | 0.5921 ± 0.0054 | 73.4% | 28.1 t/s |
| mradermacher-Qwen3-0.6B.i1-Q2_K | 0.35 GB | 0.8369 ± 0.0068 | 68.2% | 44.6 t/s |
| unsloth-Qwen3-0.6B-Q3_K_M | 0.35 GB | 0.1775 ± 0.0019 | 85.2% | 43.5 t/s |

KLD is how far the file's next-word odds are from the full model's. It does not say how well the file does a job; test that on your own work.

## What was done

- Text read: wikitext-2 and source code, inside the model's own chat turn, as is every text it was tested on.
- 310 weights were planned: 113 at F32, 83 at IQ4_XS, 68 at Q5_K, 41 at Q4_K, 2 at Q6_K, 2 at IQ3_S, 1 at Q5_1.
- Before the plan, every part of the model was squeezed alone at every size and tested:

  - PARTS CHECK, from the files
  - In the model's own list: 310 tensors
  - Kept at full size: 113, 0.01% of the weights (one row of numbers)
  - To test: 197 parts, each alone at every size = 4,728 tests, on code, wiki
  - Tested at every size: 197 of 197 parts (4,728 of 4,728 tests)
  - RESULT: every part was tested alone at every size

- Before the rounding, the plan was held against these finished files on text that nothing was planned on, code included, and was closer: llama.cpp planner, bartowski-Qwen_Qwen3-0.6B-IQ3_XXS, bartowski-Qwen_Qwen3-0.6B-Q2_K, mradermacher-Qwen3-0.6B.Q2_K, mradermacher-Qwen3-0.6B.i1-IQ3_XXS, mradermacher-Qwen3-0.6B.i1-Q2_K, unsloth-Qwen3-0.6B-Q3_K_M.
- The plan as a whole model, against what its parts foretold: plan-1, all texts: foretold 0.07418, the whole model measures 0.07349, 0.99 times.
- The plan as a whole model, against what its parts foretold: plan-1, wiki: foretold 0.07242, the whole model measures 0.06986, 0.96 times.
- The plan as a whole model, against what its parts foretold: plan-1, code: foretold 0.07528, the whole model measures 0.07626, 1.01 times.
- The plan as a whole model, against what its parts foretold: plan-1 is taken.
- Planned from half of the test text, it would be 7.3% worse on the other half than a plan made for that.
- The full model's own perplexity on the texts behind the prices: wiki 24.4, code 4.5. Over 25 means that it reads them badly, as small models do.
- Better rounding was used: KLD 0.0735 before, 0.0506 after on Wikipedia text, 0.0540 before, 0.0367 after on code.
- llama.cpp unknown.
- sha256 `581a3c0a54407cfcf61f7afe3aabf6ac0e0526f95082c1981614fe73ee8cc139`

Credits: see CREDITS.md in the WickTrim repository. The model's own licence still applies to this file.
