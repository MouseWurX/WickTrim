# Limits

- **We are not ahead of every rival.** On fresh text ([study 42](studies.md#42-every-maker-on-fresh-text)), our 14.1 GB Glimmer file drifts 11% more than Xylolabs' of the same size on Wikipedia, and near 12.4 GB we have released nothing.
  At 15.3 GB Xylolabs' regular IQ4_XS file, not labelled GSQ-RCO, is closer than ours on Wikipedia: ours drifts 18% more. At 11.5 GB we are level with Unsloth's on Wikipedia, and ahead on code only ([study 48](studies.md#48-glimmer-with-our-rounding-and-half-the-stretch)). For NemoChonk we have nothing near 50 GB, where Xylolabs' and Unsloth's files have a third to a half of our biggest file's drift. On Qwen 4, Unsloth's files are closer on code below 19 GB: ours drift 5% to 26% more than ones about 0.8 GB smaller ([study 45](studies.md#45-every-maker-on-qwen-4)). ISTA DASLab's file is about level with ours, and Xylolabs' next size up is closer on code. Our plan with our learned rounding at
  their size is unproven in our lab, as we have yet to test.
- **Nobody outside has repeated a result yet**, as far as we know. We have repeated one full-size file ourselves. [docs/reproduce.md](reproduce.md) has what you need to be the first.
- **Part of the text behind the prices is private**, so our prices can't be calculated again by others, only used. The jobs in it are not the ones we judge
  models on, but some are of the same kind. The Qwen 4 prices were calculated on the Uncensored version of the model.
- **Our prices are calculated, and only partly checked.** No published file comes from a run that squeezed every part for real. Cascade had every expert layer squeezed, NemoChonk 8 of 28, Glimmer 6 of 52 layers and 12 groups of matrices for its three smallest files, and Qwen 4 nothing
  ([the table](method.md)). On Qwen3 0.6B, testing every part gave clearly better plans than a simple calculation, which is not the formula we use ([study 50](studies.md#50-prices-from-real-tests-or-from-a-calculation)). What it would gain on a large model is unproven in our lab, as we have yet to test.
- **A plan can lose to a plain file.** On the experts of Granite 1B, a plan made with every test drifted 2.8% more than giving every expert the same type ([study 51](studies.md#51-planned-expert-types-against-one-type-for-all)). The program doesn't compare its plan with such a file yet.
- **A joining matrix fix was chosen by test scores.** On Qwen 4 no plan or rounding read our two test texts, but we did choose the types of its small joining matrices by the scores on both.
- **The Glimmer plans leaned on the Wikipedia test text.** The layer check behind them used the same text that we score with, so their Wikipedia scores may look
  better for it. On fresh text our first 3-bit file fell further behind Xylolabs' (18% on Wikipedia, against 6% before). The plans of the 10.7, 11.5 and 14.1 GB files used both of our usual texts, so go by their fresh scores. No plan, price or importance matrix read the fresh texts, but we chose between versions of these three by their scores on them, and how far to stretch the 10.7 and 11.5 GB ones, so small leads may be partly luck. On fresh text the 15.26 GB file is behind Xylolabs' regular file of its size on Wikipedia, and the two bigger ones are ahead of theirs. We have not scored llama.cpp's own recipe there yet. NemoChonk's layer check used both of our usual texts,
  so use its fresh scores. Its 27.3 GB file was picked out of three on the fresh texts themselves, so its 4% lead over Xylolabs' on Wikipedia may be partly luck. The three mixed Cascade files used only our finished files' total scores on it ([details](reproduce.md#what-you-cant-repeat-and-why)).
- **The rounding text is not job text.** Half of it is wikitext-2 and half is code, our own public source, and for three of our Glimmer files (10.7, 11.5 and 14.1 GB) the code is two thirds. A model that sees other text may gain less. On an 11.5 GB Glimmer file, since replaced, the same rounding helped code and made Wikipedia worse, by 19% on fresh text ([study 43](studies.md#43-where-glimmers-wikipedia-loss-comes-from)). More varied text did not fix it in a first try ([study 44](studies.md#44-glimmer-rounded-again-with-more-varied-text)), and we don't know the whole cause yet. The rounding leaves 2- and 3-bit rows 3% to 14% too short.
  Putting half of that length back removed the Wikipedia loss in the 10.7 and 11.5 GB files ([study 48](studies.md#48-glimmer-with-our-rounding-and-half-the-stretch)). It is not a cure for every model: on Cascade and most of our Qwen 4 files, putting all of it back made things worse ([study 47](studies.md#47-rows-stretched-back-to-full-length)). We have not tried half there, and the program doesn't do this step.
- **Forward tune is not part of the program.** It is a script of its own. It helped one full-size file out of three, none of our files on Hugging Face has it now, and a tuned file has to be tuned again if its weights are rounded again.
- **The newest part of the plan is hardly tested.** The program now also plans the output head and the word embeddings, and keeps small matrices between layers
  (`hc_*` on Qwen 4) at 8 bits where there is room, all inside the same file size. It has done so on small models only, and is unproven in our lab, as we have
  yet to test, at full size. None of our published files were made this way. Our Qwen 4 files show that
  keeping these matrices helps, but they were made with our own run scripts, which added the bytes on top and kept some of the matrices at 16 bits. A separate word
  table, like Qwen 4's, is still copied from the llama.cpp file, and the report names every weight that is squeezed without a plan.
- **Closer is not the same as more capable.** We have measured closeness, not jobs. In the one early test of both, a file 38% closer passed 8 of 65 jobs and stock passed 10.
- **The packaged program has run on small models only**, on a processor: a 0.6B model three times, and a made-up test model. It is unproven in our lab, as we have yet to test, on a graphics card or a full-size model.
- **All four full-size models have files that came out ahead of llama.cpp's**, but each needed changes to the method first, and some of their files tied, lost or broke. Expect the same on yours. The report tells you.
- **Your own prompts** have been tested up to the reading step, not through a finished file.
- **llama.cpp's own planner** has been compared on the 0.6B model only.
- **The stop check is new.** Replayed on the numbers we had measured for Glimmer, it stops the plan that lost to Xylolabs' file and passes the later one that beat that file's types. It has
  stopped and passed plans on a 0.6B model, and one plan it passed there was rounded and came out ahead. Its rounding check, on three layers, is weak: on Glimmer three layers came out 6% closer on Wikipedia with a rounding that made the whole file 19% worse there ([study 43](studies.md#43-where-glimmers-wikipedia-loss-comes-from)). A pass is no
  promise: the finished file can still lose.
- **No experts are cut.** The paper describes cuts as the 0-bit step of the same plan. No cut it chose has been measured, and this program makes none.
- **Speed on home cards** is unproven in our lab, as we have yet to test. The planner does not price speed yet. Our
  Qwen 4 files write at 96% to 106% of the speed of llama.cpp's on a rented A100, in single runs that can be 5% off, and our first plan for a 4-bit Glimmer file was 11% slower
  on another A100. The one we published in its place came from timing four plans on the card, which the
  program doesn't do.

## What is next

Full-size runs with this program, the big word table as part of the plan, finished files judged on held-out jobs, and speed as part of the plan.
