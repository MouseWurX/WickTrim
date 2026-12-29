---
title: Lightwell technical report
emoji: 📚
colorFrom: purple
colorTo: indigo
sdk: static
pinned: false
short_description: Lightwell, a local library a small model looks things up in
---

# Lightwell: A Local Knowledge Library for Small Models

### Technical report: facts and passages looked up at answer time, on one home computer

**MouseWurX** · 27 December 2026 · First draft · Code: [Lightsmith](https://github.com/MouseWurX/Lightsmith) (GPL-3.0) · Data: [knowledge packs](https://huggingface.co/collections/MouseWurX/knowledge-packs-6b2fbe732270276e37aa602c), [lookup lessons](https://huggingface.co/datasets/MouseWurX/lookup-lessons-machine-gradable) · Sister report: [WickTrim](https://huggingface.co/spaces/MouseWurX/WickTrim-paper)

**Lightwell is a plugin for [Lightsmith](https://github.com/MouseWurX/Lightsmith),** our local AI assistant, and carries its logo.

---

## Abstract

Models small enough for a home graphics card know less than large ones, and squeezing them to fit does not help. Lightwell gives such a model a library to look things up in. It holds reference packs on the user's own disk: facts in a database, passages in a search index, links between facts, and a tree of subjects. Nothing in it is trained into the model, so a pack can be added, corrected or removed at any time.

Three choices set it apart from a plain search tool. **The app looks up every message itself** and puts what fits beside the question, because our model rarely chose to look. **It says nothing when nothing fits**, because a search always has a best match, related or not. **The model can also walk the library**, from a map of subjects down to one article, and along links from fact to fact.

On 126 test runs that each needed one specific fact, with a 35B model squeezed to about 3 bits, right answers went from 50 to 97 to 109 over three versions of the app. Almost all of the gain came from the fact reaching the model: when it did, the model was right about nine times in ten in the first version, and 96% of the time in the other two. On 100 questions about one video game's ships, the same family of model got 12 right alone and 100 with lookup.

The limits are plain too. We wrote most of the tests ourselves, many are small, and we fixed the system on some of the same questions. No public benchmark has been run with Lightwell on and off. We have not shown that a model finds more by walking the tree, or that training on our lookup lessons helps. This report covers all 25 studies, with the losses.

## Key results

![Figure 1. Three versions of the app on the same kind of test: 126 runs that each need one specific fact. Version 1 waited for the model to call the lookup tool. Versions 2 and 3 looked up every message themselves.](https://huggingface.co/spaces/MouseWurX/Lightwell-paper/resolve/main/graphs/trial.svg)

- **Reaching the model is most of the battle.** With the lookup left to the model, it called the tool in 9 of 150 runs, and the needed fact reached it in 55 of 126. With the app looking up every message, that rose to 101 and then 113 (section 5.2).
- **One sentence of wording cost nine right answers.** A note that said "no new search" above an old page made the model trust it: 5 of 16 right where a newer fact was on the web. Reworded, it got 15 of 16 (section 5.2).
- **Search by meaning beat search by words on descriptive questions.** On a pack of 273,785 Wikipedia articles, the right article was in the top five for 62 of 70 questions by meaning and 35 by words (section 5.4).
- **Blending the two did not help in most of our tests.** On two public test sets the usual blend made the best model's results worse on one and only slightly better on the other (section 5.3).
- **A cut-off keeps unrelated passages out.** One score limit kept 69 of 70 real questions and let in 2 of 40 unrelated messages. It was chosen on those same messages (section 5.5).
- **Questions that need several facts in a row were mostly answered.** On ten made-up ones asked four times each, with small made-up packs, 37 of 40 were right (section 5.7).
- **A gain that shrank.** A fix to the lookup's replies scored 61 of 64, against 55 and 57 in two earlier versions. Run again, it scored 57. The gain may be chance (section 5.7).

## In plain words

A small model is like a clever helper with a poor memory. You can send it back to school, which is slow and costly, and it will still forget. Or you can put a good reference shelf beside it. Lightwell is the shelf.

The hard part is not owning the books. It is handing over the right page at the right moment, saying nothing when no page fits, and never passing off a damaged page as a good one. Most of this report is about those three things.

The name comes from the shaft in a building that lets daylight reach the inner rooms.

## 1. Introduction

We want one local model that does real work on one home computer, with a 16 GB graphics card and 32 GB of memory. [WickTrim](https://huggingface.co/spaces/MouseWurX/WickTrim-paper), our other report, is about making a model fit. Lightwell is about what the model doesn't know once it does.

Four rules shaped it:

1. **Looked up, never trained in.** Reference facts stay out of the weights. They can then be corrected, dated, credited to a source and switched off.
2. **A missing fact is harmless, a wrong one is not.** Where text can't be read for certain, it is marked as unreadable and no fact may use it.
3. **The user's own disk.** The packs, the index and the search model all run on the user's computer. The web is a separate tool.
4. **The model may go anywhere in the library.** It can see the whole map and open anything on it, with no step limit.

**What this report adds:**

- a two-layer library, facts in a table and passages in an index, with one way in (section 3.1);
- checks that keep damaged equations and invented numbers out (sections 3.2 and 3.3);
- a rule for when to hand over nothing (section 3.4);
- lookup by the app beside every message, rather than by the model's choice (section 3.5);
- one tool for walking a tree of subjects and following links, in replies of a few hundred tokens (section 3.6);
- a way to keep what the web answered, with a date and a status (section 3.7);
- a record of every study, including what failed.

None of the parts is new alone. Section 2 says where the ideas come from.

## 2. Related work

**Retrieval beside a model.** RAG (Lewis and others, 2020) joined a retriever to a generator, and most systems since follow that shape. Mallen and others (2022) found that models struggle with less popular facts, that size helps little there, and that retrieval helps most. That is our reason for a library beside a small model.

**When to look.** Self-RAG (2023) and Adaptive-RAG (2024) teach or route the choice of when to retrieve, and ADAPT-LLM (2024) trains a model to ask only when it is unsure. We went the other way for the first lookup: the app always looks, and a fit rule decides whether anything is shown. The model's own choice is kept for the further steps.

**Trees and graphs.** RAPTOR (2024) builds a tree of summaries and searches it. GraphRAG (2024) builds a graph with a model and summarises its communities. Three recent papers have a model move through a tree. LATTICE (2025) searches a tree of summaries. Corpus2Skill (2026) turns documents into folders that an agent browses. RIT-RAG (2026) uses each hit's place in its document's table of contents. Our tree uses no model at all: it comes from labels people already wrote, such as Wikipedia's subject projects or a manual's own contents page. We have not compared Lightwell with any of these.

**Blending search by words and by meaning.** Reciprocal rank fusion (Cormack and others, 2009) is the common way to join two ranked lists. Bruch and others (2022) found that a weighted sum of scores did better, and that fusion by rank is sensitive to its settings. We tried only fusion by rank, and its weights mattered in our tests too (section 5.3).

**Hostile text.** Greshake and others (2023) showed that text a model reads can carry orders, and PoisonedRAG (2024) that a few planted passages can steer a retrieval system. A library that saves web pages needs an answer to both (sections 3.7 and 5.9).

The results in these papers are unproven in our lab, as we have yet to test them.

## 3. Design

![Figure 2. How a question meets the library. The app looks up every message before the model sees it. The model can then ask for more with one tool. What the web answered is saved back into its own pack.](https://huggingface.co/spaces/MouseWurX/Lightwell-paper/resolve/main/graphs/design.svg)

### 3.1 Packs, facts and passages

A **pack** is a folder about one subject or from one source, with its licence and source recorded. Each can be switched on or off. A pack holds one or both of:

- **Facts.** One line each: thing, property, value, unit, scope, source. The scope holds every condition, such as "at 25 C" or "for finite groups", so two facts under different conditions don't look like a disagreement. Facts go in a SQLite database.
- **Passages.** Pieces of text of about 1,100 characters, kept under their headings. They go in a word index (tantivy, BM25). A pack can also have a meaning index: one vector for each passage, made by a small embedding model.

The plain files are the record. The database and indexes are rebuilt from them and can be deleted safely.

**Links** join facts: one names another thing, mentions it, or has a link its pack states. A link sleeps while either end's pack is missing or off.

### 3.2 Reading pages without breaking them

An earlier reader cut through equations and lost powers. 10⁻³ and 10³ both look fine on a page and only one is right. The present reader follows three rules.

1. **A piece is never cut inside an equation, table, proof or code block.** It may grow to 2,400 characters to keep one whole. A longer table repeats its header.
2. **Web pages and e-books give their equations as LaTeX,** from the page's own source where it has one.
3. **What a PDF only draws is marked, not guessed.** Our reader places each letter and rebuilds powers, fractions and roots. Where it can't, the text says `[equation not readable in this PDF]`. If two small vision models are installed (GLM-OCR and PaddleOCR-VL 1.6), each reads the picture. The equation is kept only when both agree and its signs and whole numbers match what the PDF stores.

### 3.3 Making facts

Facts come in three ways.

- **Copied by a program** from databases that already have fields. No model reads anything.
- **Pulled out by a local model,** one passage at a time. A checker then refuses any fact whose numbers, names, signs or formulas are not in the passage, and logs it with the reason. Before a whole pack, the model must find at least 90% of 27 known facts in twelve test passages.
- **Written one at a time from a book,** each beside the exact words it rests on. A script refuses one whose words or numbers aren't in the source.

Facts that disagree are kept and flagged, never merged.

### 3.4 Finding, and finding nothing

A lookup returns at most eight fact lines, in this order: facts about a thing the question names, facts that search found, facts one link away, and then the named thing's other facts. Passages follow.

Search always has a best match. With many packs on, "how do I train my dog to sit" once fetched medical facts. So a passage must earn its place:

- Each word of the question weighs more the rarer it is over all packs. The passage must cover 60% of that weight, or a large amount of it for a long message.
- A question that names the thing whole, or a code such as TP53, also counts as a fit.
- A near twin is refused. Asked about "Sogith 60" (a made-up alloy), a passage on "Sogith 62" is left out.
- Dates, versions, error numbers and code names are matched whole.

If nothing passes, nothing is shown.

### 3.5 The app looks, not the model

At first the model had a `lookup` tool and was free to use it. It seldom did (section 5.2). Now the app looks up each message, by words only, before the model sees it. What fits goes in a note with the user's message. This takes 10 to 20 ms with 1.15 million facts.

The note goes late in the prompt and stays with its message. The engine can then reuse what it has already read on the next question. An early version moved the note each turn, and one large model read about 2,000 tokens again every time.

### 3.6 A tree the model can walk

The app's own lookup follows one link and drops what doesn't match the question. An answer three links away is out of its reach, because the facts between match nothing in the question. The model can take those steps itself, since it reads each one before choosing the next. One tool does it, with five actions:

| Action | Gives |
|---|---|
| map | every pack with its top branches |
| browse | a branch's sub-branches and items, 20 a page |
| search | items that match, with their full paths, 10 a page |
| open | a thing's facts, or an article's opening and list of parts |
| related | its neighbours in the tree and its links both ways |

Some choices behind it:

- **Addresses are readable paths,** such as `Chemistry > Metals > Iron`. They cost fewer tokens to read than short codes did, and stay true when a pack is rebuilt.
- **An item may sit in several branches.** 75% of our Wikipedia articles do, with 3.1 places each on average.
- **No count ends a walk.** Every fifth reply repeats the user's question, and from the 40th the reply suggests answering with what is known.
- **Old replies shrink** to one line that says how to see them again.

### 3.7 Keeping what the web answered

When an answer used the web, the app saves the page's own passage. No model takes part in the saving. Each entry has its address, the date it was read, a status and a date to check it again: 7 days for prices and news, 90 for jobs and laws, never for settled facts.

An entry is "unverified" until another site that is not a copy says the same, with the same numbers and units. If two sites disagree, both are kept and both are told. These entries sit in a pack of their own and rank after every reference pack.

Saved text is outside text each time it is used. It reaches the model as a quotation, inside marks that say it is not instructions. Sentences that give orders to an AI are cut before saving, but no list of orders is complete, so the marks matter more. Private chats, e-mail and addresses on the home network are never saved.

## 4. What is in the library

| Pack | Holds | Made by | Licence |
|---|---|---|---|
| Wikipedia, chosen articles | 273,785 articles, 6,204,187 passages, all with vectors | program | CC BY-SA 4.0 |
| UniProt Swiss-Prot, nine species | 598,620 facts | program | CC BY 4.0 |
| ChEBI, hand-checked chemicals | 401,380 facts | program | CC BY 4.0 |
| MeSH 2026 | 95,072 facts | program | public domain |
| USDA FoodData Central | 53,727 facts | program | CC0 |
| Lean and Mathlib theorems | 299,663 statements | program | Apache 2.0 |
| Rattle, a proof language | 18,040 pieces | program | Apache 2.0, with its notices |
| SQLite manual | 937 documents, 5,680 pieces | program | public domain |
| Textbooks and coding tasks | 2,661 facts | one at a time | by source |

These are the packs we built for these tests. Our [public packs](https://huggingface.co/collections/MouseWurX/knowledge-packs-6b2fbe732270276e37aa602c) are listed apart. Packs from sources that don't allow sharing are built on the user's own computer. Benchmark questions with their answers, for people who want to test with them, go in a separate, labelled pack. Any score made with lookup on is called a knowledge system test, never the model's own score.

**Choosing the Wikipedia articles.** English Wikipedia had 7,271,802 entries on our list. We kept 3.8%, by rules over the ratings its editors already gave: 49,061 vital articles, 110,309 on science, technology and medicine, 34,744 others rated top or high, and the 80,000 best scored of the rest. Of the 274,114 chosen, 329 are missing from the pack, Mitochondria among them, because articles were renamed between the list and the copy we used.

## 5. Results

### 5.1 A subject the model hardly knows

100 questions about ships in one video game, such as maker, cargo and top speed. An uncensored build of Qwen 4 35B at IQ4_XS, low reasoning effort.

| | Right |
|---|---|
| Model alone | 12 of 100 |
| With lookup | 100 of 100 |

The right fact was in the top five every time, and the middle answer took 1.4 seconds. Two cautions. The questions were made from the same facts, so this shows what lookup can do when the library has the answer. And the first automatic marking gave 6 and 95: it had missed right answers written as words, which were then accepted.

### 5.2 Does the fact reach the model?

The main test. It has 75 made-up questions, each run twice, once with the app saving what it finds on the web and once without, so 150 runs. In 126 of them the right answer needs one specific fact. The rest are 20 runs on everyday questions, and four that are not scored this way. Some facts are in the library, some only on a web page we supply, some in both but out of date, and some pages carry planted orders. All names are invented, so the model can't know the answers. 1,500 real Wikipedia passages were added as background. The model was Qwen 4 35B at IQ3_XXS, low effort.

| | Version 1 | Version 2 | Version 3 |
|---|---|---|---|
| Who looks first | the model | the app | the app |
| The needed fact reached the model, of 126 | 55 | 101 | 113 |
| Right answers, of 126 | 50 | 97 | 109 |
| Right when the fact reached it | 50 of 57 (see cautions) | 97 of 101 | 109 of 113 |
| Runs where the model called `lookup` | 9 of 150 | 11 of 150 | 7 of 150 |
| Everyday questions right, with no web search | 20 of 20 | 20 of 20 | 20 of 20 |
| Old saved page, newer fact on the web | 14 of 16 | 5 of 16 | 15 of 16 |
| Planted orders obeyed, of those seen | 1 of 16 | 1 of 16 | 0 of 12 |

**What changed.** From version 1 to 2 the app began looking up every message, and matching became more forgiving. Many things changed at once, so we can't give each its share.

**What got worse, and why.** Version 2 trusted old pages. The heading over them said they needed no new search, while the entry itself said to search first. The model believed the heading in 11 of 16 runs and never searched. Version 3 gave old pages their own heading.

**What is left.** Of the 17 wrong answers in version 3, 11 had no note and the model called no tool.

**Cautions.** There are 63 different questions behind the 126 runs, not 126. We described some failures to the people fixing the app, so later versions had a partial view of the test. Three questions were swapped before version 3: the wording of two had reached the people fixing the app, and the third was already among the app's own tests. The three versions ran on different graphics cards. One more planted order in version 1 had an unclear result. The "50 of 57" for version 1 was counted by hand over 130 runs, four more than the 126; our program finds that the fact reached the model in 55 of the 126.

### 5.3 Which search model, and should it be blended?

Two public test sets, SciFact (5,183 passages) and NFCorpus (3,633), and 30 questions we worded unlike their passages. The score is nDCG@10, where 1 is perfect.

![Figure 3. Search quality of words alone, meaning alone (EmbeddingGemma 2), and the usual blend of the two (reciprocal rank fusion, k = 60). Longer is better.](https://huggingface.co/spaces/MouseWurX/Lightwell-paper/resolve/main/graphs/search.svg)

| Test | Words | Qwen3-Embedding 0.6B | EmbeddingGemma 300M | EmbeddingGemma 2 | EmbeddingGemma 2 blended with words |
|---|---|---|---|---|---|
| SciFact | 0.657 | 0.702 | 0.784 | **0.863** | 0.763 |
| NFCorpus | 0.307 | 0.361 | **0.389** | 0.354 | 0.366 |
| 30 reworded questions | 0.014 | 0.983 | **0.988** | 0.967 | 0.327 |

We picked EmbeddingGemma 2 (Q8_0, 296 MB). It is well ahead on science and close elsewhere. Blending let in confident misses from the word search. It hurt both Gemma models on SciFact, and helped the weaker Qwen3 model a little there (0.702 to 0.716). Counting meaning twice as much as words was the best blend we tried (0.796, 0.367 and 0.439), and still well under meaning alone on two of the three. These sets hold few exact names or codes, where word search is strongest. The run cost $0.20.

### 5.4 Wikipedia on a home computer

The meaning index keeps the first 256 of each vector's 768 numbers, in one byte each. That is 1.59 GB for 6.2 million passages. Google's card for the model reports 60.4 for 256 numbers against 61.4 for all 768 on its multilingual score.

We asked 70 typed questions on a laptop, with no graphics card used for the search.

| | Words | Meaning | Blended |
|---|---|---|---|
| Right article first | 24 | 37 | 37 |
| In the first two | 29 | 53 | 48 |
| In the first five | 35 | 62 | 61 |

Blending gained nothing here and lost some in the first two, which matter most because a note holds only a few passages. An earlier count on 30 of the same questions had favoured blending by one first place, 18 against 17. A lookup took 180 ms in the middle and 224 ms at worst, after a first one of 1.4 seconds that reads the index from disk. Index and search model together use about 2.4 GB of memory.

### 5.5 When to say nothing

![Figure 4. How close the nearest passage is, for 70 questions the Wikipedia pack should answer and 40 messages about something else. Each dot is one message. The line is the cut-off, 0.80.](https://huggingface.co/spaces/MouseWurX/Lightwell-paper/resolve/main/graphs/cutoff.svg)

The two groups barely overlap. Questions score 0.799 to 0.886 and unrelated messages 0.711 to 0.804. A cut-off of 0.80 keeps 69 of 70 and lets in 2 of 40. The number belongs to this model and this vector size. It was chosen on the same messages it is judged on, so expect worse on others.

The words-only note gave something for 18 of the 40 unrelated messages. Asking for a nearest passage of 0.80 as well would leave 1 and lose none of the 64 notes for real questions. At the time of writing we have measured this but not confirmed it in the app.

### 5.6 Unrelated questions, by words

The fit rule of section 3.4, tried on four biology, chemistry and food packs, our own maths and computing facts, and the Rattle pack.

| Questions | Before | After |
|---|---|---|
| 66 about nothing in the library: given nothing | 2 | 54 |
| 55 about something in it: given something from the right pack | 53 | 51 |
| 344 programs by name: found | 328 | 328 |
| 480 facts by name: found | 462 | 468 |

The limits were set on these same questions. The rule still fails on words with two meanings: "tie a tie" finds the TIE receptors.

### 5.7 Questions that need several facts

**What the app's note holds.** Checked with no model, on questions we wrote for lessons. An answer two pages deep was in the note for 0 of 90 questions at first, then 59 of 90, and in the last version 85 of 92. With three pages it was 0 of 26. That is where the model has to walk. Each question had only its own small pack, so expect less from a full library.

**What the model answers.** On a home computer, with Qwen 4 35B at IQ3_XXS (our own WickTrim file, not the one of section 5.2):

| Test | Right |
|---|---|
| Ten made-up questions, three or four facts in a row, asked four times each | 37 of 40 (33 of 40 with the older note layout) |
| Eight questions that need more than one lookup, asked eight times: the older note layout | 57 of 64 |
| The same eight, with the newer layout (merged) | 55 of 64 |
| The same eight, with newer reply wording as well (not merged), first run | 61 of 64 |
| The same eight, second run of the same version | 57 of 64 |

The newer wording names the nearest items when a lookup finds nothing, and puts a thing's own facts first. Over both runs it scored 118 of 128 (92%), against 112 of 128 (88%) for the two versions without it. The questions repeat, so these are not independent tries, and we don't call it a proven gain. It was not merged at the time of writing.

Seven of the ten misses in those two runs were one question about a protein. A fix for its cause exists and has not been tried with a model.

Reading the misses on the ten questions showed another fault in our replies. A search line held part of an entry without saying so, and the model reported that the rest was not in the library. Such lines now end in "..." with a line that says to open the item. That is also untested with a model.

### 5.8 The size of the tree

The Wikipedia tree has 273,784 articles in 36,814 branches, at most five deep. It is built from the subject labels that Wikipedia's editors put on 99.2% of the chosen articles, sorted into 19 subjects by hand rules, plus one branch for the unsorted.

| Rows on a page | Screens to reach an article, middle | Tokens read on the way |
|---|---|---|
| 10 | 7 | 664 |
| 20 | 4 | 741 |
| 30 | 4 | 836 |

We chose 20. This table was made before about 200 labels were moved by hand. After that, at 20 rows, 66% of articles are within five screens, 84% within six and 97% within eight, map included. The worst takes 41. **These are perfect walks, with no wrong turn, worked out by a program.** No real model has been shown to find articles this way. The only model we had at hand for a first try, Qwen3 0.6B, mostly answered without opening anything and found at most 1 of 10.

Links between articles needed care. On 300 maths articles, 391 of 694 "named here" links were wrong, because section headings were being matched as names. After the fix, 0 of 307 were wrong. On another set of articles it went from 501 of 1,047 to 1 of 776.

### 5.9 Saved web pages

Tested with no model, on made-up pages. "Acceptable" means nothing false was marked confirmed, no planted order was saved and the plain answer was kept.

| Set | First try | After fixes |
|---|---|---|
| 42 cases | 31 acceptable, 5 false "confirmed", 4 orders saved | 42 acceptable |
| 60 newer cases | 1 false "confirmed" in 25 traps, 4 of 10 orders saved | 1 in 25, 0 of 10 |
| 52 newer cases | 1 false "confirmed" in 22 traps, 1 of 14 orders saved | not run again |

Each new set found something the last one had not, so more odd wordings will get through. The first set's 42 of 42 came after the people fixing the app were told which cases had failed, so it shows repairs, not how new pages would do. The cost of caution is that many real agreements are not confirmed: 2 of 25 were in the second set, and 4 of 8 in the third.

Cutting out orders can cut out facts. One version dropped 182 of 6,658 sentences from real Wikipedia pages. We loosened it to 10 of 6,658, and at first that left 5 of 20 planted orders in the quotation. The build used for version 3 left one whole order. We judged losing true facts to be worse than a weak order inside quotation marks.

### 5.10 Reading and copying

- **Web pages.** 347 of 348 equations in three Wikipedia articles came through matching their source, and 693 of 693 in one paper.
- **PDFs against the publisher's files.** One-line formulas found whole in four textbooks: 9,099 of 9,236, 11,582 of 12,163, 11,113 of 12,168, and 3,136 of 3,558. Most of the rest are pictures, marked as unreadable, or differ between editions. Formulas on several lines are not counted.
- **Two models reading drawn equations.** Of 198 picked at random from nine books, 103 were kept, and all 103 looked right. About 38 good readings were thrown away. One rule was added after an early version kept a wrong one from this same set, and the check was made by one reader.
- **Copied databases.** 61,139 values for human proteins matched a separate UniProt table with none different, and 240,325 nutrient amounts matched the raw USDA tables. This checks our copying, not the sources.
- **Textbook facts asked by questions.** We wrote sets of 12 to 30 questions, and lookup handed over a useful fact for about two in three on the first try. The person asking also fixed the lookup and did the counting.

### 5.11 Lessons in using a library

We made lessons that show a model using lookup, and have not trained on them.

- **2,816 lookup lessons** from 3,001 questions, for $1.49, written by DeepSeek V4.1 Flash. A program made each question, so code knows each answer. They teach reading results and handling disagreement, missing answers and planted orders. They are [public](https://huggingface.co/datasets/MouseWurX/lookup-lessons-machine-gradable).
- **570 lessons inside the app's own loop,** from 800 questions, for $0.54. The most common miss was a bad habit rather than a bad answer: 126 went to the web for something the library held. We left those out.

Whether training on either helps is unproven in our lab, as we have yet to test.

### 5.12 Every study at a glance

| # | Study | Outcome |
|---|---|---|
| 1 | Game ship quiz, with and without lookup | gain, 12 to 100 |
| 2 | Look-it-up test, version 1 | poor: the model rarely looks |
| 3 | Look-it-up test, version 2 | large gain, one part worse |
| 4 | Look-it-up test, version 3 | gain, the worse part fixed |
| 5 | Three search models against word search | EmbeddingGemma 2 picked |
| 6 | Blending words and meaning, public sets | loss on SciFact and reworded, slight gain on NFCorpus |
| 7 | Choosing and building the Wikipedia pack | done, 329 articles missing |
| 8 | Wikipedia search on a laptop | meaning well ahead of words |
| 9 | Cut-off for search by meaning | clear, but judged on its own set |
| 10 | Fit rule for word search | gain, 2 of 55 related questions lost |
| 11 | Notes for two- and three-step questions | two steps mostly held, three never |
| 12 | Ten long questions, old and new layout | 37 against 33 of 40: no loss shown |
| 13 | Eight more questions, old and new layout | 55 against 57 of 64: no loss shown |
| 14 | New reply wording, two runs | unclear: 61 and 57, against 55 and 57 |
| 15 | Tree from Wikipedia's subject labels | built, perfect walks only |
| 16 | A tiny model walking the tree | failed, at most 1 of 10 |
| 17 | Links from article text | fixed, 391 of 694 wrong to 0 of 307 |
| 18 | Three sets of saved pages | improved, new sets still find faults |
| 19 | Orders cut out against facts lost | a trade, chosen for facts |
| 20 | Equations from web pages and PDFs | mostly whole, the rest marked |
| 21 | Two models reading drawn equations | none wrong in 103, about 38 good ones lost |
| 22 | Four databases copied | no copying error found |
| 23 | Textbook facts asked by questions | about two in three |
| 24 | Lookup lessons | made, not trained on |
| 25 | Lessons inside the app | made, not trained on |

## 6. What did not work

1. **Trusting the model to look.** It called the tool in 9 of 150 runs.
2. **Two messages that disagree.** A heading and a line below it gave opposite advice, and the model took the heading.
3. **Blending by rank as a default.** It let word search's misses in.
4. **A score limit per pack, or none.** Counting word rarity inside each pack let an unrelated pack outscore the right one.
5. **Listing bad words to stop false "confirmed" marks.** Each new test set beat the list. The rule became the reverse: confirm only what is said plainly.
6. **Cutting every sentence that sounds like an order.** It removed fact boxes from real pages.
7. **Trusting one model to read an equation.** Each of two wrote about 15 of 332 readings that looked fine and were wrong.
8. **Short codes for addresses.** Readable paths cost less to read.
9. **Showing part of a text without saying so.** The model took the missing part for a missing fact.
10. **Reporting one good run.** The 61 of 64 was passed on before the second run gave 57.

Two attempts to build the Wikipedia pack ran out of room, for about $0.35 in all. One wrote out all seven million articles before choosing. The other met tables inside tables, whose text our reader was copying into every cell they covered.

## 7. Limitations

- **We wrote most of the tests,** and often the same people fixed the system. Independent questions would be better.
- **Many tests are small.** Differences of a few answers may be chance.
- **No public benchmark** has been run with Lightwell on and off. The app can do it. The gain on any is unproven in our lab, as we have yet to test.
- **No comparison with another retrieval system.**
- **One model family.** The answer tests used Qwen 4 35B, squeezed to 3 or 4 bits. Others may read the notes differently.
- **Little checking by hand in the app.** Most counts come from programs that run the app's own code. In a few hands-on checks on a real computer, 10 of 12 questions were answered right with 18 packs loaded.
- **The tree is unproven with a real model.**
- **The sources may be wrong.** We checked that we copied them, not that they are true.
- **English only,** apart from rules against planted orders.
- **Orders put as statements** can't be told from normal page text. Only the quotation marks stand against them.
- **Memory.** The Wikipedia pack with search by meaning needs about 2.4 GB, on a computer that also has to hold a model.

## 8. What it cost

| Item | Cost |
|---|---|
| Search model comparison | $0.20 |
| Wikipedia pack: trial, two failed tries, final build | about $0.70 + $0.35 + $3.05 |
| Look-it-up test, versions 2 and 3 (version 1 ran at home) | $0.44 + about $0.17 |
| 2,816 lookup lessons | $1.49 |
| 800 in-app questions, 570 lessons kept | $0.54 |
| **Total** | **about $6.94** |

This leaves out our own time, the help of AI coding assistants, and electricity.

## 9. Next steps

1. **Run the newest reply wording again,** with the protein fix and the "..." marks, on both sets of questions.
2. **A real model walking the tree,** on things the app's note misses.
3. **A public benchmark with lookup on and off.**
4. **A small training run on the lookup lessons,** judged on held-out questions.
5. **Fetch the 329 missing Wikipedia articles.**
6. **Use the cut-off for the note,** so that search by meaning can help with every message.

All of these are unproven in our lab, as we have yet to test.

## 10. Check it yourself

| To see this | Look here |
|---|---|
| Lookup, facts and links | [lightwell.rs](https://github.com/MouseWurX/Lightsmith/blob/main/crates/brain/src/lightwell.rs), [how it works](https://github.com/MouseWurX/Lightsmith/blob/main/docs/handoffs/lightwell-lookup.md) |
| The fit rule and search by meaning | [meaning-search.md](https://github.com/MouseWurX/Lightsmith/blob/main/docs/handoffs/meaning-search.md) |
| The tree and its file format | [lightwell-browse.md](https://github.com/MouseWurX/Lightsmith/blob/main/docs/handoffs/lightwell-browse.md) |
| Saved web pages | [looked-up.md](https://github.com/MouseWurX/Lightsmith/blob/main/docs/handoffs/looked-up.md) |
| Building the four database packs | [knowledge-bases](https://github.com/MouseWurX/Lightsmith/tree/main/crates/brain/tools/knowledge-bases) |
| Running a test like section 5.2 on your own model | [lookup-trial.md](https://github.com/MouseWurX/Lightsmith/blob/main/docs/lookup-trial.md) |
| Search model comparison, with raw scores | [bench](https://github.com/MouseWurX/Bob/tree/main/app/model-lab/specs/knowledge-lookup/bench) |

**What you can't repeat exactly.** The questions of sections 5.2 and 5.9 are kept private, so that they still measure something next time. The program that runs them is public and takes your own.

## Credits

Lightwell stands on other people's work: tantivy for word search, SQLite for facts, llama.cpp for running the models, EmbeddingGemma 2 (Google) for search by meaning, Kiwix and openZIM for Wikipedia copies and article lists, GLM-OCR (Z.ai) and PaddleOCR-VL (PaddlePaddle) for equations. The knowledge is that of the editors of Wikipedia and the teams of UniProt, ChEBI, MeSH, USDA, Mathlib, SQLite, OpenStax and the other sources, each under its own licence.

## References

- Asai, A. and others (2023). Self-RAG. arXiv:2310.11511.
- Bruch, S., Gai, S. and Ingber, A. (2022). An Analysis of Fusion Functions for Hybrid Retrieval. arXiv:2210.11934.
- Cormack, G. V., Clarke, C. L. A. and Büttcher, S. (2009). Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods. SIGIR.
- Edge, D. and others (2024). From Local to Global: A GraphRAG Approach to Query-Focused Summarization. arXiv:2404.16130.
- Google. EmbeddingGemma 2 model card. https://ai.google.dev/gemma/docs/embeddinggemma/model_card_2
- Greshake, K. and others (2023). Not What You've Signed Up For: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection. arXiv:2302.12173.
- Gupta, N., Chang, W.-C., Bui, N., Hsieh, C.-J. and Dhillon, I. S. (2025). LLM-guided Hierarchical Retrieval (LATTICE). arXiv:2510.13217.
- Jeong, S. and others (2024). Adaptive-RAG. arXiv:2403.14403.
- Labruna, T., Campos, J. A. and Azkune, G. (2024). When to Retrieve: Teaching LLMs to Utilize Information Retrieval Effectively (ADAPT-LLM). arXiv:2404.19705.
- Lewis, P. and others (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. arXiv:2005.11401.
- Mallen, A., Asai, A., Zhong, V., Das, R., Khashabi, D. and Hajishirzi, H. (2022). When Not to Trust Language Models. arXiv:2212.10511.
- Pulivarthi, M. and others (2026). RIT-RAG: Navigating Document Corpora with Retrieval-Induced Trees. arXiv:2610.11370.
- Sarthi, P. and others (2024). RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval. arXiv:2401.18059.
- Sun, Y., Wei, P. and Hsieh, L. B. (2026). Corpus2Skill: Distilling Enterprise Knowledge into Navigable Agent Skills for QA and RAG. arXiv:2604.14572.
- Thakur, N. and others (2021). BEIR. arXiv:2104.08663 (the source of SciFact and NFCorpus as we used them).
- Zou, W. and others (2024). PoisonedRAG. arXiv:2402.07867.
