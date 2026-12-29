# Dory2.0 4B, 25 to 26 December 2026

What is behind [our seven Dory2.0 files](https://huggingface.co/MouseWurX/Wicked-Dory2.0-4B-GGUF). What it showed is in [study 53](../../docs/studies.md#53-dory20-every-part-tested-at-every-size).

| File | What it holds |
|---|---|
| `single-tests.tsv` | Every part squeezed alone to every type it can take, 12,632 tests: the size, the KL divergence on six kinds of text, and the noise of the test against Xylolabs' Q4_K_M type for that part. Rows without scores are parts that only fit one type |
| `xylolabs-types.tsv` | The types in Xylolabs' files of the same sizes, read from their headers. They set the byte limits at 2.4 GB and up, and the 2.7 GB plan starts from them |
| `plan.py` | Makes the seven plans from those two files and compares them with `plans/`. Python alone is enough, and it takes a second |
| `plans/` | The published type lists |
| `scores.tsv` | The finished files on new text, ours and nine other makers', with the page and commit each came from |
| `pieces.tsv` | The same scores piece by piece, for our files and Xylolabs'. The pieces of one text add up to its score |

- **Everything was read at two loops**, the number NVIDIA recommends to start with, by `part_sweep` on [Lamplight](https://github.com/MouseWurX/lamplight) `13f2fe10`, against [NVIDIA's own BF16 file](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF) at commit `a08b6fd5`.
- **Choosing between plans:** the tests gave a few candidates a size. We read those as whole models on other text, and kept the plain sum at 2.4 and 3.0 GB, and the one that starts from Xylolabs' types at 2.7 GB. At 1.5, 1.8 and 2.1 GB the best one counts Wikipedia twice, and at 1.6 GB it's the plain sum again. So the new text in `scores.tsv` picked nothing.
- **Sums were not good enough as forecasts.** On 70 whole mixes kept aside, half were foretold within 14.7% and the worst missed by 155%, far outside the limits we had set (5 and 15%). That is why the candidates were read whole before any was rounded.
- **The texts themselves are not here.** The Wikipedia, code and science pieces belong to others.
