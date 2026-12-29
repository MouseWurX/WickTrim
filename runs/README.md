# The runs that made our published files

Every WickTrim file on Hugging Face, the script that made it, and what it scored. To check us:

| To do | Run | Needs |
|---|---|---|
| List the types in a published file | `python tools/gguf_types.py FILE.gguf` | any computer, seconds |

What to expect, and what can't be repeated, is in [docs/reproduce.md](../docs/reproduce.md).

> [!IMPORTANT]
> The scripts that planned or rounded these files were removed on 24 and 25 December 2026, with those that stretched or published them, because they did so without testing every part alone at every size first. Links to them lead to
> [the repository's history](https://github.com/MouseWurX/WickTrim/tree/6044aa6caa4fff6b1f5c5a91e0bf0a3cd95b69ae/runs). The prices, type lists, measurements and scores are all still here. New files are made with
> [`src/wicktrim/scripts`](../src/wicktrim/scripts), which refuses to plan or round without those tests.

## Where the runs kept their working files

Most scripts name a work repository, `MouseWurX/<model>-WickTrim-work`, where a run saved its pieces. Those repositories are gone. Their
measurements and results are in the history of the model pages: [Qwen 4](https://huggingface.co/MouseWurX/Qwen4-35B-A3B-WickTrim-GGUF/tree/0e88fedac1fc5252b5b2957f0f652c5d42005779/work),
[Glimmer](https://huggingface.co/MouseWurX/Muse-Glimmer-1.5-30B-WickTrim-GGUF/tree/48069249dfec4dc109bdbb86d5de4dd08d576fc6/work),
[Cascade 3](https://huggingface.co/MouseWurX/Nemotron-Labs-Cascade-3-30B-A3B-WickTrim-GGUF/tree/f8d4ffcd28f2803eb8a5e29e6bb7b73aa6f6ae4d/work) and
[NemoChonk](https://huggingface.co/MouseWurX/NemoChonk-Nano-95B-A7B-Preview-WickTrim-GGUF/tree/f3e4dd2935d5389efa5ae5268f30bf187787771b/work). To run a script yourself,
set `WORK_REPO` to a repository of your own where the script takes it. Some scripts also read files an earlier run left there, such as
llama.cpp's own files, which you would have to make first. The Qwen 4 importance matrix is `regular/imatrix.dat`: rename it to `imatrix.gguf`.

## Which run made which file

The engine in every run is [Lamplight](https://github.com/MouseWurX/lamplight/tree/57d81b408243b808358ccfc7cb0db289322abdc4), our
llama.cpp, at commit `57d81b40`. "Bob" is the commit of [MouseWurX/Bob](https://github.com/MouseWurX/Bob) the run took its tools from;
those tools are now [`src/wicktrim/scripts`](../src/wicktrim/scripts).

| Model | File | Prices and plan | Written and rounded by | Bob | Scores |
|---|---|---|---|---|---|
| Qwen 4 35B-A3B | WICK-3-R IQ3_XXS, WICK-4-R IQ4_XS, WICK-4-R Q4_K_M, WICK-5-R Q5_K_M | [prices/qwen4](prices/qwen4), [qwen4/types](qwen4/types) | [qwen4](qwen4), then [qwen4-joining](qwen4-joining) | [`6597080a`](https://github.com/MouseWurX/Bob/commit/6597080a108b5def6e216f0367139060f50c2bb6), [`bbf7a837`](https://github.com/MouseWurX/Bob/commit/bbf7a83715b05fbb3c891ec24a536f6fe5a703ed) | [wiki](scores/qwen4-joining-wiki.tsv), [code](scores/qwen4-joining-code.tsv): rows NEW-3, NEW-4, NEWE-4K, NEW-5 |
| Qwen 4 35B-A3B | WICK-24GB-R IQ2_M, WICK-25GB-R Q2_K, WICK-27GB-R IQ3_S, WICK-29GB-R Q3_K_M | [prices/qwen4](prices/qwen4), planned by [plan.py](https://github.com/MouseWurX/WickTrim/blob/e70309d51f33f138155a6425d00cda031cf75d20/runs/qwen4-in-between/plan.py), type lists in [plans](qwen4-in-between/plans) | [qwen4-in-between](qwen4-in-between), part of it copied from the 3- and 4-bit files | [`ec64894b`](https://github.com/MouseWurX/Bob/commit/ec64894ba6223351f53a36bc6bd41a1127ce882e) | [wiki](scores/qwen4-in-between-wiki.tsv), [code](scores/qwen4-in-between-code.tsv): OURS-24 to OURS-29 |
| Qwen 4 Uncensored | WICK-3 IQ3_XXS, WICK-4 IQ4_XS | [prices/qwen4](prices/qwen4) | [prices](https://github.com/MouseWurX/WickTrim/blob/6044aa6caa4fff6b1f5c5a91e0bf0a3cd95b69ae/runs/prices/prices.sh), llama.cpp's rounding | [`6def1b04`](https://github.com/MouseWurX/Bob/commit/6def1b04f02cb73151c717a7cbab584960d1d55c) | [wiki](scores/qwen4-uncensored-3bit-wiki.tsv), [code](scores/qwen4-uncensored-3bit-code.tsv): WICK-3 |
| Qwen 4 Uncensored | WICK-3-R IQ3_XXS | the same | [qwen4-uncensored-3bit](https://github.com/MouseWurX/WickTrim/tree/e70309d51f33f138155a6425d00cda031cf75d20/runs/qwen4-uncensored-3bit) | [`968ca80c`](https://github.com/MouseWurX/Bob/commit/968ca80c5dba1efb3d0bd449e63a88a28069500d) | the same: R-3 |
| Glimmer 1.5 30B | WICK-10.7GB IQ2_XXS, WICK-11.5GB IQ3_XXS | [prices/glimmer](prices/glimmer), corrected as for WICK-3-RT below, planned by [glimplan.py](https://github.com/MouseWurX/WickTrim/blob/e70309d51f33f138155a6425d00cda031cf75d20/runs/glimmer-tuned/glimplan.py): E-10 and E-11 | [glimtwo.sh](https://github.com/MouseWurX/WickTrim/blob/04e1bc28f1f8d37609e8f3e16ff01324721332be/runs/glimmer-two/glimtwo.sh), then half of the length put back by [stretch.py](https://github.com/MouseWurX/WickTrim/blob/e70309d51f33f138155a6425d00cda031cf75d20/runs/glimmer-two/stretch.py) | [`495e7efa`](https://github.com/MouseWurX/WickTrim/commit/495e7efa173c3908ce1746efbe7bbb46f32d66e4) (WickTrim) | fresh text: [wiki](scores/glimmer-two-wiki-new.tsv), [C](scores/glimmer-two-code-c.tsv), [other code](scores/glimmer-two-code-more.tsv): S-10, S-11 |
| Glimmer 1.5 30B | WICK-10.7GB IQ2_XXS, WICK-11.5GB IQ3_XXS, the first ones, replaced on 24 December under the same names | [prices/glimmer](prices/glimmer), corrected as for WICK-3-RT below, planned by [glimplan.py](https://github.com/MouseWurX/WickTrim/blob/e70309d51f33f138155a6425d00cda031cf75d20/runs/glimmer-tuned/glimplan.py): E-10 and E-11 | [glimmat.sh](https://github.com/MouseWurX/WickTrim/blob/04e1bc28f1f8d37609e8f3e16ff01324721332be/runs/glimmer-new-plans/glimmat.sh), llama.cpp's rounding | [`495e7efa`](https://github.com/MouseWurX/WickTrim/commit/495e7efa173c3908ce1746efbe7bbb46f32d66e4) (WickTrim) | fresh text: [wiki](scores/glimmer-new-plans-wiki-new.tsv), [C](scores/glimmer-new-plans-code-c.tsv), [other code](scores/glimmer-new-plans-code-more.tsv): B-10, B-11 |
| Glimmer 1.5 30B | WICK-14.1GB-R Q3_K_M | the same: 14 | [glimre.sh](https://github.com/MouseWurX/WickTrim/blob/6044aa6caa4fff6b1f5c5a91e0bf0a3cd95b69ae/runs/glimmer-tuned/glimre.sh) | [`9a9548f2`](https://github.com/MouseWurX/WickTrim/commit/9a9548f21ce7e7c73c7c5aa61f6e8e1d112b4938) (WickTrim) | [fresh text](glimmer-tuned/fresh.json): OURS-14.1; [wiki](scores/glimmer-remade-wiki.tsv), [code](scores/glimmer-remade-code.tsv): R-14 |
| Glimmer 1.5 30B | WICK-3-RT IQ3_XXS, replaced by WICK-11.5GB | [prices/glimmer](prices/glimmer), corrected with [glimmer-layer-check](https://github.com/MouseWurX/WickTrim/tree/6044aa6caa4fff6b1f5c5a91e0bf0a3cd95b69ae/runs/glimmer-layer-check) and [glimsplit.sh](https://github.com/MouseWurX/WickTrim/blob/6044aa6caa4fff6b1f5c5a91e0bf0a3cd95b69ae/runs/glimmer-tuned/glimsplit.sh), planned by [glimplan.py](https://github.com/MouseWurX/WickTrim/blob/e70309d51f33f138155a6425d00cda031cf75d20/runs/glimmer-tuned/glimplan.py) | [glimre.sh](https://github.com/MouseWurX/WickTrim/blob/6044aa6caa4fff6b1f5c5a91e0bf0a3cd95b69ae/runs/glimmer-tuned/glimre.sh), then the forward tune in [glimcode.sh](https://github.com/MouseWurX/WickTrim/blob/e70309d51f33f138155a6425d00cda031cf75d20/runs/glimmer-tuned/glimcode.sh) | [`9a9548f2`](https://github.com/MouseWurX/WickTrim/commit/9a9548f21ce7e7c73c7c5aa61f6e8e1d112b4938) (WickTrim); the layer groups [`ec64894b`](https://github.com/MouseWurX/Bob/commit/ec64894ba6223351f53a36bc6bd41a1127ce882e) | [fresh text](glimmer-tuned/fresh.json): TUNED-11.5; before the tune [wiki](scores/glimmer-remade-wiki.tsv), [code](scores/glimmer-remade-code.tsv): R-11 |
| Glimmer 1.5 30B | WICK-3-R IQ3_XXS, replaced by WICK-3-RT | [prices/glimmer](prices/glimmer), corrected with [glimmer-layer-check](https://github.com/MouseWurX/WickTrim/tree/6044aa6caa4fff6b1f5c5a91e0bf0a3cd95b69ae/runs/glimmer-layer-check) | [glimmer-3bit](glimmer-3bit) | [`2fac0c3c`](https://github.com/MouseWurX/Bob/commit/2fac0c3c803a8dd91f8d777cdfebe03104600ad1) | [wiki](scores/glimmer-3bit-wiki.tsv), [code](scores/glimmer-3bit-code.tsv): R-3 |
| Glimmer 1.5 30B | WICK-4-R IQ4_XS | the same, with writing speed counted | [glimmer-iq4xs](glimmer-iq4xs) | [`bbf7a837`](https://github.com/MouseWurX/Bob/commit/bbf7a83715b05fbb3c891ec24a536f6fe5a703ed) | [wiki](scores/glimmer-iq4xs-wiki.tsv), [code](scores/glimmer-iq4xs-code.tsv): R-4 |
| Glimmer 1.5 30B | WICK-4-R Q4_K_M, WICK-5-R Q5_K_M | the same | [glimmer-4-5bit](glimmer-4-5bit) | [`6597080a`](https://github.com/MouseWurX/Bob/commit/6597080a108b5def6e216f0367139060f50c2bb6) | [wiki](scores/glimmer-4-5bit-wiki.tsv), [code](scores/glimmer-4-5bit-code.tsv): R-4K, R-5 |
| Cascade 3 30B | WICK-M MXFP4 | [prices/cascade](prices/cascade) | [prices](https://github.com/MouseWurX/WickTrim/blob/6044aa6caa4fff6b1f5c5a91e0bf0a3cd95b69ae/runs/prices/prices.sh), llama.cpp's rounding | [`a643946c`](https://github.com/MouseWurX/Bob/commit/a643946cea4bb913baa7ea60003cf84c188e639c) | on its model page |
| Cascade 3 30B | WICK-14GB-R MXFP4 | [prices/cascade](prices/cascade), corrected with its own layer check | [cascade-14gb](cascade-14gb) | [`3b4c2d18`](https://github.com/MouseWurX/Bob/commit/3b4c2d18f49e325eb02c11f469d9859cb02935e9) | [wiki](scores/cascade-14gb-wiki.tsv), [code](scores/cascade-14gb-code.tsv): WICK |
| Cascade 3 30B | WICK-15GB-R, WICK-16GB-R, WICK-17GB-R MXFP4 | [prices/cascade](prices/cascade), corrected with the 14 GB file's layer check | [cascade-sizes](cascade-sizes), experts copied from the 14, 18 and 19 GB files | [`ec64894b`](https://github.com/MouseWurX/Bob/commit/ec64894ba6223351f53a36bc6bd41a1127ce882e) | [wiki](scores/cascade-sizes-wiki.tsv), [code](scores/cascade-sizes-code.tsv): MIX-15, MIX-16, MIX-17 |
| Cascade 3 30B | WICK-18GB-R MXFP4, WICK-23GB-R Q5_0 | none: every expert has one type | [cascade-18-23gb](cascade-18-23gb) | [`2e7aca3b`](https://github.com/MouseWurX/Bob/commit/2e7aca3b2f95c60098d73b50f1986bff7f8f3cbd) | [wiki](scores/cascade-18-23gb-wiki.tsv), [code](scores/cascade-18-23gb-code.tsv): R-18, R-23 |
| Cascade 3 30B | WICK-19GB-R IQ4_NL | none: every expert has one type | [cascade-19gb](cascade-19gb) | [`2e7aca3b`](https://github.com/MouseWurX/Bob/commit/2e7aca3b2f95c60098d73b50f1986bff7f8f3cbd) | [wiki](scores/cascade-iq4nl-wiki.tsv), [code](scores/cascade-iq4nl-code.tsv): R-NL |
| NemoChonk Nano 95B-A7B | WICK-2-R IQ2_XXS | [prices/nemochonk](prices/nemochonk), corrected with its own layer check | [nemochonk-2bit](nemochonk-2bit) | [`ec64894b`](https://github.com/MouseWurX/Bob/commit/ec64894ba6223351f53a36bc6bd41a1127ce882e), first half [`9ae1aa15`](https://github.com/MouseWurX/Bob/commit/9ae1aa15eeb2b18da549c77235ad99ad19ffbd55) and [`20871e1c`](https://github.com/MouseWurX/Bob/commit/20871e1c0fb0dc66566905a513e689e026286647) | [wiki](scores/nemochonk-2bit-wiki.tsv), [code](scores/nemochonk-2bit-code.tsv): WICK-R |
| NemoChonk Nano 95B-A7B | WICK-27GB-R IQ2_XXS | the 29.8 GB file's experts; the rest is mix S3 of [nemosmall.py](https://github.com/MouseWurX/WickTrim/blob/6044aa6caa4fff6b1f5c5a91e0bf0a3cd95b69ae/runs/nemochonk-sizes/nemosmall.py), chosen from [parts.json](nemochonk-sizes/parts.json) | [nemosmall.sh](https://github.com/MouseWurX/WickTrim/blob/6044aa6caa4fff6b1f5c5a91e0bf0a3cd95b69ae/runs/nemochonk-sizes/nemosmall.sh), llama.cpp's rounding outside the experts | [`9a9548f2`](https://github.com/MouseWurX/WickTrim/commit/9a9548f21ce7e7c73c7c5aa61f6e8e1d112b4938) (WickTrim) | [fresh text](nemochonk-sizes/result.json): S3 |
| NemoChonk Nano 95B-A7B | WICK-34GB-R IQ2_M, WICK-46GB-R IQ3_M | [prices/nemochonk](prices/nemochonk), planned by [plan.py](https://github.com/MouseWurX/WickTrim/blob/e70309d51f33f138155a6425d00cda031cf75d20/runs/nemochonk-sizes/plan.py) | [nemoladder.sh](https://github.com/MouseWurX/WickTrim/blob/6044aa6caa4fff6b1f5c5a91e0bf0a3cd95b69ae/runs/nemochonk-sizes/nemoladder.sh); the 34 GB file joined by [nemo34.sh](https://github.com/MouseWurX/WickTrim/blob/6044aa6caa4fff6b1f5c5a91e0bf0a3cd95b69ae/runs/nemochonk-sizes/nemo34.sh) | [`ec64894b`](https://github.com/MouseWurX/Bob/commit/ec64894ba6223351f53a36bc6bd41a1127ce882e), the join [`9a9548f2`](https://github.com/MouseWurX/WickTrim/commit/9a9548f21ce7e7c73c7c5aa61f6e8e1d112b4938) (WickTrim) | [fresh text](nemochonk-sizes/result.json): OURS-34, OURS-46; [wiki](scores/nemochonk-sizes-wiki.tsv), [code](scores/nemochonk-sizes-code.tsv): W-46 |
| NemoChonk Nano 95B-A7B | WICK-40GB-R IQ3_XXS | none: every expert has one type | [nemoladder.sh](https://github.com/MouseWurX/WickTrim/blob/6044aa6caa4fff6b1f5c5a91e0bf0a3cd95b69ae/runs/nemochonk-sizes/nemoladder.sh) | [`ec64894b`](https://github.com/MouseWurX/Bob/commit/ec64894ba6223351f53a36bc6bd41a1127ce882e) | [fresh text](nemochonk-sizes/result.json): OURS-40; [wiki](scores/nemochonk-sizes-wiki.tsv), [code](scores/nemochonk-sizes-code.tsv): POOL3 |
| Dory2.0 4B | Wicked-Dory2.0-4B-GGUF: 2.4GB-IQ4_XS, 2.7GB-Q4_K_M, 3.0GB-Q5_K_M | every part tested at every type: [single-tests.tsv](dory2/single-tests.tsv), planned by [plan.py](dory2/plan.py), type lists in [plans](dory2/plans) | our learned rounding on the finished plans, on Lamplight `13f2fe10` | see [dory2](dory2) | [new text, six kinds](dory2/scores.tsv) |

In every score table the columns are: name, mean KL divergence from the full model, its error, how often both models pick the same next
word (%), and the perplexity ratio. STOCK rows are llama.cpp's own files at the same type. The Glimmer IQ4_XS row of `glimmer-4-5bit` is
a first try that wrote too slowly to publish. `qwen4-parts`, `qwen4-head-check` and `glimmer-head-check` are checks that swap one small
part of a file at a time. `glimmer-gsq-rco` is our two files beside eight public ones ([script](glimmer-gsq-rco), [study 29](../docs/studies.md#29-glimmer-beside-public-gsq-rco-files)),
and `qwen4-gsq-rco` three beside seven ([script](qwen4-gsq-rco), [study 30](../docs/studies.md#30-qwen-4-beside-public-gsq-rco-files)); T8 in a name means the shared 8-bit word table.
MIX-18 in `cascade-sizes` was not published ([study 32](../docs/studies.md#32-the-same-mix-at-18-gb)); its other rows are in [study 31](../docs/studies.md#31-cascade-3-at-in-between-sizes).
The other rows of `cascade-iq4nl` are explained in [study 28](../docs/studies.md#28-cascade-3-with-iq4_nl-experts).

[`fresh-text`](fresh-text) scores our 3-bit Glimmer and 2-bit NemoChonk files beside nine public ones on text that nothing of ours has read ([study 34](../docs/studies.md#34-two-files-on-fresh-text)).
Its two `.json` files hold the scores, and `SOURCES.txt` says where the texts come from. The texts themselves are not in this repository.
[`every-maker`](every-maker) scores the rest of both models on the same texts: our other files, Unsloth's, and Xylolabs' regular ones ([study 42](../docs/studies.md#42-every-maker-on-fresh-text)), and the same for Qwen 4 on our usual texts ([study 45](../docs/studies.md#45-every-maker-on-qwen-4)).
STOCK rows there are Xylolabs' regular files, their own mix of types, and not llama.cpp's recipe, although the scripts call them "llama.cpp". `glimmer.json`, `nemochonk.json` and `qwen4.json` hold these and
the earlier scores together, "new" marks the ones from this run, OURS-11.5 in `glimmer.json` is WICK-3-RT, OURS-14.1 was released later as WICK-14.1GB-R, and OURS-12.4 is not released.
In `qwen4-in-between`, STOCK is llama.cpp's file with our joining matrices, T8 means with the 8-bit word table, PAGE-3 is our published 3-bit file, and BEFORE-24 is the 24 GB plan with llama.cpp's rounding.

In `nemochonk-2bit`, PROBE-n is layer n squeezed alone, PLAN is the plan with llama.cpp's rounding, and "jobs" in `result.json` is a score on our private job text, of the same kind as the text behind the prices.
Its step `x_to_hess.py` is [in Bob](https://github.com/MouseWurX/Bob/blob/ec64894ba6223351f53a36bc6bd41a1127ce882e/app/model-lab/forge/pod/trellis/x_to_hess.py).

In `nemochonk-sizes`, PROBE-n is layer n squeezed alone to IQ3_XXS and UP-n only its up experts, POOL3 is every expert at IQ3_XXS with our rounding, STOCK the same with llama.cpp's, and W-41 is a mix we did not publish
([study 38](../docs/studies.md#38-three-bigger-sizes-of-nemochonk)). S1 and S2 in `result.json` were not published either ([study 37](../docs/studies.md#37-nemochonk-with-smaller-types-outside-the-experts)). `types/` lists every weight's type, read from the published files.

In `glimmer-split`, PLAN-3 is our first plan, XYLO Xylolabs' types, both with llama.cpp's rounding, HEAD5 is PLAN-3 with a smaller output layer, N1 to N3 are the new plans, and the other rows are XYLO with one group of matrices at IQ2_XXS
([study 39](../docs/studies.md#39-what-glimmers-parts-really-cost)). In `glimmer-remade`, N-11, N-12 and N-14 are the new plans with llama.cpp's rounding, R- the same with ours, and RE-4K and RE-5 new plans for two bigger sizes that we did not use
([study 40](../docs/studies.md#40-glimmer-planned-again-at-three-sizes)). `fresh.json` in `glimmer-tuned` has the scores on fresh text and by language ([study 41](../docs/studies.md#41-forward-tune-on-the-remade-glimmer-file)).

[`glimmer-why`](glimmer-why) looks for the cause of Glimmer's loss on Wikipedia. In `result.json`, N-11 and N-12 are our plans with llama.cpp's rounding, X-11 and X-12 Xylolabs' types with the same, R-11 our finished file before its forward tune, and the rest three layers alone
([study 43](../docs/studies.md#43-where-glimmers-wikipedia-loss-comes-from)). `again.json` is the rounding we stopped after a quarter of the layers ([study 44](../docs/studies.md#44-glimmer-rounded-again-with-more-varied-text)).

[`glimmer-new-plans`](glimmer-new-plans) has two runs with llama.cpp's rounding ([study 46](../docs/studies.md#46-new-plans-and-a-bigger-importance-matrix-for-glimmer)). N-11 is the plan of study 40, O-11 the same with a smaller token table and output layer, E- the new plans, U-11 Unsloth's types, all with our first importance matrix.
V- are the new plans with Unsloth's matrix and B- with our bigger one. The numbers are the sizes in GB: 10 is 10.67, 11 is 11.50 and 14 is 14.10.

[`stretch`](stretch) puts the full length back into the rows of 18 finished files ([study 47](../docs/studies.md#47-rows-stretched-back-to-full-length)). In `scores.tsv`, OURS- is a file as it is and -S the same one stretched, by size in GB (OURS-3 is Qwen 4's WICK-3-R). The Glimmer part is [`glimlen.sh`](https://github.com/MouseWurX/WickTrim/blob/e70309d51f33f138155a6425d00cda031cf75d20/runs/stretch/glimlen.sh), with its scores in `scores/glimmer-stretch-*`:
O11 is the 11.5 GB file of study 40, O14 the 14.1 GB one, B11 and B10 the ones of study 46, -full has all of the length back and -plain as much as llama.cpp's own rounding keeps.

[`glimmer-two`](glimmer-two) made the released 10.67 and 11.50 GB files ([study 48](../docs/studies.md#48-glimmer-with-our-rounding-and-half-the-stretch)). Q0, Q5 and Q1 are a quarter of the layers with no stretch, half and all of it, R- the finished files without it and S- with half.
The run took the files of study 46, rounded a quarter of the layers, scored those three choices, rounded the rest with the best one, and took what the two sizes share from the bigger file.

The scripts of `glimmer-new-plans` and `glimmer-two` are not kept here, only in [the history](https://github.com/MouseWurX/WickTrim/tree/04e1bc28f1f8d37609e8f3e16ff01324721332be/runs). They rounded plans whose prices were calculated and not measured part by part, and we don't want anyone to make a new file that way. The plans, scores and lessons stay.

[`qwen06-program`](qwen06-program) is the program's next version on the whole of Qwen3 0.6B ([study 49](../docs/studies.md#49-the-program-start-to-finish-on-a-whole-small-model)). `tests.tsv` has every part squeezed alone to each of 24 types, with the KL divergence on both texts, `prices.tsv` the prices from that, `types.txt` the plan and `report.md` the scores.

[`qwen06-one-line`](qwen06-one-line) is the same model from one pasted line on a rented card, on seven texts ([study 55](../docs/studies.md#55-from-one-pasted-line-on-a-rented-card)), with the same files. Its report names three makers' files that are one and the same.

[`plan-method`](plan-method) compares ways of planning ([studies 50](../docs/studies.md#50-prices-from-real-tests-or-from-a-calculation), [51](../docs/studies.md#51-planned-expert-types-against-one-type-for-all), [52](../docs/studies.md#52-prices-from-a-squeezed-model-and-from-whole-files), [56](../docs/studies.md#56-a-second-round-of-tests-from-inside-the-plan) and [57](../docs/studies.md#57-planning-from-a-squeezed-start)). Each row of
`qwen3-0.6b.tsv` and `granite-1b.tsv` is one file's KL divergence on every piece of text, with the kind of text on top. The `-plans` files say which type each part got, and `compare.py` prints the studies' tables from the scores. It makes no plans. The `second-round-` and `small-files-` files are study 56's and the `squeezed-start-` files study 57's, in the same form. The `squeezed-start-dory2` ones are [study 58](../docs/studies.md#58-dory20-planned-at-home)'s. Its `-tests` file has all 1,032 tests.

[`dory2`](dory2) is the whole of Dory2.0 4B ([study 53](../docs/studies.md#53-dory20-every-part-tested-at-every-size)): every test, the three plans, and the scores of our files beside 17 from eight other makers. `python runs/dory2/plan.py` makes the plans again and checks them against the published files.

## How to read these scripts

They are records. Each `.sh` is the script that ran, with its notes rewritten so that others can follow them; apart from a few printed
messages, no command was changed. So:

- `$TP` and `$P` are the folder with the tools, a checkout of Bob at the commit above. The same tools, tidied, are in
  [`src/wicktrim/scripts`](../src/wicktrim/scripts) under the same names, and our next runs use those.
- `kc_...` commands come from our [rental kit](https://github.com/MouseWurX/Bob/tree/ec64894ba6223351f53a36bc6bd41a1127ce882e/app/model-lab/kit-common):
  they watch the money, time the steps and retry downloads. None of them touches a model.
- "Brain" in a message or a variable means the model, "IST" is ISTA DASLab's GSQ-RCO file, which we scored beside ours.
- `shared/` holds helpers that several runs carried a copy of. Scripts that upload files or write model pages are left out.
- The first three runs (the prices) are given as one shortened script, [`prices/prices.sh`](https://github.com/MouseWurX/WickTrim/blob/6044aa6caa4fff6b1f5c5a91e0bf0a3cd95b69ae/runs/prices/prices.sh), because the original also
  carried an older method and was fixed while it ran.
