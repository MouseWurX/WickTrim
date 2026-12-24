# Limits

- **We are not ahead of every rival.** On fresh text ([study 42](studies.md#42-every-maker-on-fresh-text)), Xylolabs' and Unsloth's Glimmer files of our 3-bit size are closer on plain English, where ours drifts 15% more than either, and Unsloth's is closer on code other than C too.
  At 15.3 GB even Xylolabs' regular IQ4_XS file, without GSQ-RCO, is closer than ours on Wikipedia: ours drifts 18% more. For NemoChonk we have nothing near 50 GB, where Xylolabs' and Unsloth's files have a third to a half of our biggest file's drift. On Qwen 4, Unsloth's files are closer on code below 19 GB: ours drift 5% to 26% more than ones about 0.8 GB smaller ([study 45](studies.md#45-every-maker-on-qwen-4)). ISTA DASLab's file is about level with ours, and Xylolabs' next size up is closer on code. Our plan with our learned rounding at
  their size is unproven in our lab, as we have yet to test.
- **Nobody outside has repeated a result yet**, as far as we know. We have repeated one full-size file ourselves. [docs/reproduce.md](reproduce.md) has what you need to be the first.
- **Part of the text behind the prices is private**, so our prices can't be measured again by others, only used. The jobs in it are not the ones we judge
  models on, but some are of the same kind. The Qwen 4 prices were measured on the Uncensored version of the model.
- **The Glimmer plans leaned on the Wikipedia test text.** The layer check behind them used the same text that we score with, so their Wikipedia scores may look
  better for it. On fresh text our first 3-bit file fell further behind Xylolabs' (18% on Wikipedia, against 6% before). The new one used both of our usual texts in its plan, so go by its fresh scores. We kept its last step, the forward tune, because all three
  fresh scores got better. On fresh text the 15.26 GB file is behind Xylolabs' regular file of its size on Wikipedia, and the two bigger ones are ahead of theirs. We have not scored llama.cpp's own recipe there yet. NemoChonk's layer check used both of our usual texts,
  so use its fresh scores. Its 27.3 GB file was picked out of three on the fresh texts themselves, so its 4% lead over Xylolabs' on Wikipedia may be partly luck. The three mixed Cascade files used only our finished files' total scores on it ([details](reproduce.md#what-you-cant-repeat-and-why)).
- **The rounding text is half code**, our own public source, and for the new Glimmer file two thirds. A model that sees other text may gain less. On that Glimmer file the rounding helped code and made Wikipedia worse, by 19% on fresh text ([study 43](studies.md#43-where-glimmers-wikipedia-loss-comes-from)). More varied text did not fix it in a first try ([study 44](studies.md#44-glimmer-rounded-again-with-more-varied-text)), and we don't know the cause yet.
- **Forward tune is not part of the program.** It is a script of its own. It helped one full-size file out of three, and a tuned file has to be tuned again if its weights are rounded again.
- **The part-by-part test is new.** Since 24 December 2026 every part is tested alone at every size before anything is planned. None of our published files were made that way: their prices were calculated and
  corrected on a few measured layers. The new way was tried on a 0.6B model only, on a processor, and is unproven in our lab, as we have yet to test, at full size or on a graphics card. It takes many hours, and parts can cost more together
  than alone. The program holds the sum against whole layouts, and stops if it is off by more than 1.5 times.
- **What can't be tested stays at full size**, such as a separate word table with rows that no type fits, or a matrix the engine doesn't load. The file is then bigger than it could be.
- **Closer is not the same as more capable.** We have measured closeness, not jobs. In the one early test of both, a file 38% closer passed 8 of 65 jobs and stock passed 10.
- **The packaged program has run on small models only**, on a processor: a 0.6B model three times before the part-by-part test came in, and a made-up test model. It is unproven in our lab, as we have yet to test, on a graphics card or a full-size model.
- **All four full-size models have files that came out ahead of llama.cpp's**, but each needed changes to the method first, and some of their files tied, lost or broke. Expect the same on yours. The report tells you.
- **Your own prompts** have been tested up to the measuring step, not through a finished file.
- **llama.cpp's own planner** has been compared on the 0.6B model only.
- **The stop check is new.** It now asks more than it did: the plan, with ordinary rounding, has to beat the rivals' finished files. The older version, replayed on the numbers we had measured for Glimmer, stops the plan that lost to Xylolabs' file and passes the later one that beat that file's types. It has
  stopped and passed plans on a 0.6B model, and one plan it passed there was rounded and came out ahead. Its rounding check, on three layers, is weak: on Glimmer three layers came out 6% closer on Wikipedia with a rounding that made the whole file 19% worse there ([study 43](studies.md#43-where-glimmers-wikipedia-loss-comes-from)). A pass is no
  promise: the finished file can still lose.
- **No experts are cut.** The paper describes cuts as the 0-bit step of the same plan. No cut it chose has been measured, and this program makes none.
- **Speed on home cards** is unproven in our lab, as we have yet to test. The planner does not price speed yet. Our
  Qwen 4 files write at 96% to 106% of the speed of llama.cpp's on a rented A100, in single runs that can be 5% off, and our first plan for a 4-bit Glimmer file was 11% slower
  on another A100. The one we published in its place came from timing four plans on the card, which the
  program doesn't do.

## What is next

Full-size runs with this program, the big word table as part of the plan, finished files judged on held-out jobs, and speed as part of the plan.
