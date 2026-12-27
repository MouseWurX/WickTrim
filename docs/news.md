# News

- **27 December 2026.** Plans under 3 bits a weight get a second round of tests: parts whose size was a close call are tested again from inside the plan, with everything else squeezed. On Qwen3 0.6B at 2.8 bits the plan then drifts 9.6% less on text it had never seen. From 3 bits up it gains nothing and isn't done. The idea came out of four new papers; the others lost, or
  gained too little ([study 56](studies.md#56-a-second-round-of-tests-from-inside-the-plan)). The program itself has not made a whole real model this way yet.
- **26 December 2026.** Seven files of Dory2.0 4B, from 1.5 to 3.0 GB, planned from 12,632 single tests. On average each has less error than every other file we scored near its size. On Wikipedia text, Xylolabs' files are better at 1.8, 2.1, 2.7 and 3.0 GB. An eighth, at 1.3 GB, got stuck repeating itself and isn't published ([study 53](studies.md#53-dory20-every-part-tested-at-every-size)).
- **26 December 2026.** WickTrim starts from one pasted line, on a rented machine or your own. It looks at the model for free first, picks a size if you don't, can stop at a time limit, and switches a rented machine off when it is done ([how](../README.md#can-i-make-my-own)). Its first real model, Qwen3 0.6B at 368 MB on a rented RTX 4090, drifts 52% less than llama.cpp's own planner's file and 66% less than Unsloth's ([study 55](studies.md#55-from-one-pasted-line-on-a-rented-card)).
- **25 December 2026.** One rule for winning, in one place: a plan has to win clearly overall and may not be worse on any text. Before, it had to be 2% ahead on every single text ([the rule](method.md#the-rule-for-winning)).
- **25 December 2026.** The program's first whole model since every part is tested: Qwen3 0.6B at 346 MB, 9,456 readings. The finished file drifts 39% less than llama.cpp's own planner's on Wikipedia and 42% less on code, and beats six files from other makers by more. It writes 10% slower than the fastest
  of them. Two texts, one small model ([study 49](studies.md#49-the-program-start-to-finish-on-a-whole-small-model)).
- **25 December 2026.** The planner no longer goes by the mean of the texts alone. In a trial on a tiny model its plan was 51% to 94% closer than three rivals on six texts, and lost to one of them on pictures, which it still does there ([limits](limits.md)). It now reads the rivals' layouts as whole models too and plans for a lead on every text
  ([method](method.md)).
- **25 December 2026.** Models that can see. Their picture reader (llama.cpp's `mmproj` file) used to be left out. Now every part of it is tested at every size too, every part of the model is also tested on questions about pictures, one plan covers both files, and it has to beat the rivals' files on pictures
  as well ([method](method.md)). Tried on a tiny model only; no real one has been made with it yet.
- **25 December 2026.** The last scripts that skipped a step are gone too: those that rebuilt our old plans from calculated prices, tested only some parts or sizes, joined files, stretched or tuned finished files, or decided what to publish. Their prices, plans and scores stay ([what's left](../runs/README.md)).
- **25 December 2026.** Five more kinds of text: medicine, science and engineering, math, chats with tool calls, and long chats. Every part is tested on all seven, and a plan has to beat the rivals' files on each of them before it is rounded ([method](method.md)). No file has been made with them yet.
- **25 December 2026.** The program does more of the process by itself. Chat models read the test texts inside a chat turn. Every part is tested at 24 types, where it was 12. A faster reader starts each test at the changed layer, and llama.cpp repeats a few of the tests to check it. The run stops when early
  and late layers are priced too far apart, or when the plan's whole model drifts much more than its parts foretold. `--beat` takes several rival files, and your own prompts count in the prices ([method](method.md)).
- **24 December 2026.** No plan without a test of every part. The program and its scripts now squeeze every part of a model alone, at every size, before they plan, and round only a plan that has beaten the rivals' finished files of
  the same size. The calculated prices, the shorter tests, `--quick`, `--anyway` and every script that went around the tests are gone ([how it works now](method.md)). Our published files were made the old way and stay as they are.
- **25 December 2026.** We corrected how we describe the method, here, on the model pages and in the paper. We had written that WickTrim "measures" which parts matter. For our published files it calculated that, and we checked it by really squeezing parts on three of our four large models, never all of them. Qwen 4 was calculated only.
  The scores of the files don't change ([what each run did](method.md)).
- **25 December 2026.** Three more studies on small models of what real tests are worth. At six sizes of Qwen3 0.6B, plans from testing the parts drift 48% to 89% less than Unsloth's files of the same size, and plans from a simple calculation 14% to 87% less ([study 50](studies.md#50-prices-from-real-tests-or-from-a-calculation)).
  On the experts of Granite 1B our plan lost to a plain file ([study 51](studies.md#51-planned-expert-types-against-one-type-for-all)). No published file was made this way yet.
- **24 December 2026.** The 10.67 and 11.50 GB files of [Muse Glimmer 1.5 30B](https://huggingface.co/MouseWurX/Muse-Glimmer-1.5-30B-WickTrim-GGUF) were replaced under the same names. The new ones have the same plans with our learned rounding, scaled half-way back to length. They drift 11% to 19% less on code and are
  about level on Wikipedia. They are now the closest of their size that we've scored, though at 11.50 GB Unsloth's is level with ours on Wikipedia ([study 48](studies.md#48-glimmer-with-our-rounding-and-half-the-stretch)). The same step does not help every model, and on Cascade it did harm ([study 47](studies.md#47-rows-stretched-back-to-full-length)).
- **24 December 2026.** Three new files of [Muse Glimmer 1.5 30B](https://huggingface.co/MouseWurX/Muse-Glimmer-1.5-30B-WickTrim-GGUF): 10.67, 11.50 and 14.10 GB. The first two have new plans, a bigger importance matrix and llama.cpp's ordinary rounding, and are the closest of their size
  that we've scored, by a little at 11.50 GB. The 14.10 GB one is better than Xylolabs' on code and worse on Wikipedia. The new 11.50 GB file replaces WICK-3-RT, with 16% less drift on Wikipedia ([study 46](studies.md#46-new-plans-and-a-bigger-importance-matrix-for-glimmer)). The first two were replaced again later the same day.
- **24 December 2026.** A correction: we had said that Xylolabs' regular files use ordinary rounding. They don't say how they round, and the one Glimmer file we checked isn't plain llama.cpp rounding.
- **24 December 2026.** Unsloth's Qwen 4 files on our test ([study 45](studies.md#45-every-maker-on-qwen-4)). On Wikipedia text no file we've scored beats ours for the same room on the card. On code, Unsloth's do below 19 GB.
- **24 December 2026.** Every maker's Glimmer and NemoChonk files on the same fresh text: ours, Xylolabs', ISTA DASLab's, and Unsloth's ([study 42](studies.md#42-every-maker-on-fresh-text)). Our Glimmer files are the closest at 16.9 and
  19.8 GB, but at 15.3 GB a regular file by Xylolabs, not labelled GSQ-RCO, beats ours on Wikipedia, and at 11.5 GB Unsloth's and Xylolabs' both do. Our NemoChonk files are ahead up to 40 GB. Rivals' 50 GB files are far closer than our biggest. We also found that Glimmer's loss on Wikipedia comes from our
  rounding and not our plan, and a first try at fixing it brought no gain ([43](studies.md#43-where-glimmers-wikipedia-loss-comes-from), [44](studies.md#44-glimmer-rounded-again-with-more-varied-text)).
- **23 December 2026.** A new 11.50 GB file of [Muse Glimmer 1.5 30B](https://huggingface.co/MouseWurX/Muse-Glimmer-1.5-30B-WickTrim-GGUF), in place of our first. On fresh text it is 22% to 29% closer on code than the old one and about level on
  Wikipedia. Beside Xylolabs' GSQ-RCO file of the same size it is 22% closer on C code and 10% on other code, and 15% further on Wikipedia. Its last step, [forward tune](https://github.com/MouseWurX/WickTrim/blob/e70309d51f33f138155a6425d00cda031cf75d20/src/wicktrim/scripts/forward_tune.py), is new here
  ([study 40](studies.md#40-glimmer-planned-again-at-three-sizes), [study 41](studies.md#41-forward-tune-on-the-remade-glimmer-file)).
- **23 December 2026.** Four more sizes of [Mistral 5 Nano "NemoChonk" 95B](https://huggingface.co/MouseWurX/NemoChonk-Nano-95B-A7B-Preview-WickTrim-GGUF): 27.32, 33.99, 39.99 and 45.92 GB. On fresh text the 27 and 40 GB files are closer than Xylolabs' GSQ-RCO files and
  0.9 and 1.4 GB smaller, though at 3 bits the lead on code is only 4% to 5% ([study 37](studies.md#37-nemochonk-with-smaller-types-outside-the-experts), [study 38](studies.md#38-three-bigger-sizes-of-nemochonk)).
- **23 December 2026.** The program now stops before the long rounding when its plan would lose to the file you want to beat ([how](method.md)). It also tests on source code. On Qwen3 0.6B
  the plan passed and the file came out 42% to 46% closer than the one from llama.cpp's planner, but writes slower ([study 36](studies.md#36-the-program-with-the-stop-check)).
- **23 December 2026.** Four more sizes of [Qwen 4 35B-A3B](https://huggingface.co/MouseWurX/Qwen4-35B-A3B-WickTrim-GGUF): 24.08, 25.09, 27.24 and 29.40 GB, 49% to 62% closer than llama.cpp's files with the same small matrices.
  Two of them write at 92% and 95% of the speed ([study 35](studies.md#35-four-more-sizes-of-qwen-4)).
- **23 December 2026.** [NemoChonk Nano 95B-A7B Preview](https://huggingface.co/MouseWurX/NemoChonk-Nano-95B-A7B-Preview-WickTrim-GGUF) at 29.83 GB, our first file of a 95B model. On fresh text it is 14% closer than Xylolabs' GSQ-RCO file on
  Wikipedia and 70% to 76% on code, for 1.6 GB more ([study 34](studies.md#34-two-files-on-fresh-text)).
- **23 December 2026.** On the same fresh text our 3-bit Glimmer file is further behind Xylolabs' than we had measured: 18%, 9% and 16% more drift, where the old tests said 6% and 12%.
- **23 December 2026.** Our 17.98 GB Cascade 3 file, made again from public parts with one script, in 65 minutes for $2.27: the same scores ([how](reproduce.md#3-a-full-size-file-made-twice)).
- **23 December 2026.** Cascade 3 at 15.19, 16.00 and 17.00 GB, mixed from finished files with nothing rounded again: 22% to 38% closer than public files of 16 and 17 GB
  ([study 31](studies.md#31-cascade-3-at-in-between-sizes)). Now on the [model page](https://huggingface.co/MouseWurX/Nemotron-Labs-Cascade-3-30B-A3B-WickTrim-GGUF), for cards that can't fit the 18 GB file.
- **23 December 2026.** Our files beside 15 public GSQ-RCO files by two makers, ISTA DASLab and Xylolabs, on Qwen 4 and Glimmer. At 3 bits we are ahead of some and behind
  others ([the numbers](results.md#against-gsq-rco)).
- **23 December 2026.** [Nemotron-Labs Cascade 3 30B-A3B](https://huggingface.co/MouseWurX/Nemotron-Labs-Cascade-3-30B-A3B-WickTrim-GGUF) at 17.98 GB: 30% closer than llama.cpp's file of the same types, bytes and speed, from
  our rounding alone. At 18.90 GB, with IQ4_NL experts, ours is 9% closer than llama.cpp's on wikitext and 10% on code. At 22.57 GB it is level on wikitext and 9% closer on code.
- **23 December 2026.** [Muse Glimmer 1.5 30B](https://huggingface.co/MouseWurX/Muse-Glimmer-1.5-30B-WickTrim-GGUF) at IQ4_XS size, 31% closer than llama.cpp's and 99% as fast. It replaces a plan that was too slow to publish.
- **23 December 2026.** The program now plans the output head and the word embeddings too. On Qwen3 0.6B that made its file 39% closer at the same size
  ([study 25](studies.md#25-the-program-with-the-head-and-embeddings-planned)). At full size it is unproven in our lab, as we have yet to test.
- **23 December 2026.** New [Qwen 4 35B-A3B](https://huggingface.co/MouseWurX/Qwen4-35B-A3B-WickTrim-GGUF) files at all four sizes, with the small joining
  matrices at 8 bits or more: 29% to 59% closer than llama.cpp's files. The idea came from ISTA DASLab's file, and ours is now about level with it at 3 bits
  ([the numbers](results.md#against-gsq-rco)).
- **22 December 2026.** [Muse Glimmer 1.5 30B](https://huggingface.co/MouseWurX/Muse-Glimmer-1.5-30B-WickTrim-GGUF) at two more sizes: 52% closer than
  llama.cpp's Q4_K_M and 37% closer than its Q5_K_M. A third, at IQ4_XS size, was closer but too slow, so we did not publish it.
- **22 December 2026.** [Qwen 4 35B-A3B](https://huggingface.co/MouseWurX/Qwen4-35B-A3B-WickTrim-GGUF), Qwen's own weights, at four sizes: 22% to 41% closer than llama.cpp's
  files. In the same test, [ISTA DASLab's GSQ-RCO file](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) came out ahead of ours.
- **22 December 2026.** [Nemotron-Labs Cascade 3 30B-A3B](https://huggingface.co/MouseWurX/Nemotron-Labs-Cascade-3-30B-A3B-WickTrim-GGUF) at
  14.31 GB, meant for 16 GB cards: 78% closer than our own plain mix of the same size. Not yet tried on a real 16 GB card.
- **22 December 2026.** WickTrim is out as a program and a desktop app.
- **22 December 2026.** [Muse Glimmer 1.5 30B](https://huggingface.co/MouseWurX/Muse-Glimmer-1.5-30B-WickTrim-GGUF) at 3 bits, 35% closer
  than stock. Our first try had lost to stock; checking the prices on real layers fixed it.
- **22 December 2026.** Learned rounding for [Qwen 4 35B-A3B Uncensored](https://huggingface.co/MouseWurX/Qwen4-35B-A3B-WickTrim-GGUF):
  the 3-bit file goes from 33% to 39% closer than stock.
- **21 December 2026.** The first plain-GGUF files, for Qwen 4 35B-A3B Uncensored at 3 and 4 bits.
