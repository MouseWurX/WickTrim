# Credits

WickTrim is made by MouseWurX, and was developed inside [Bob](https://github.com/MouseWurX/Bob), our local AI agent.

## Who made this

From the [technical report](https://huggingface.co/spaces/MouseWurX/WickTrim-paper):

I am not an engineer and I have no formal training in this field. I worked this out by trial and error, with AI assistants that
wrote much of the code, and I got lucky a few times. Some earlier work we knew and built on, and the Credits name it. Other work we
found only on 28 December 2026, after this report was already public: ProQuant, DartMoQP, Bayesian Bits and Collaborative
Compression. Where our work overlaps with theirs, they published first. If we have missed someone, please tell us and we will add them.

*MouseWurX*

## Used at run time, not included here

- **llama.cpp and ggml** ([ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), MIT), by Georgi Gerganov and
  contributors: the GGUF format, every quantization type, and the tools that convert, write and measure the files.
- **PyTorch** (BSD-3-Clause), **transformers**, **accelerate**, **huggingface_hub** and **safetensors** by Hugging Face
  (Apache-2.0), **NumPy** (BSD-3-Clause).
- **WikiText-2** (CC BY-SA), by Stephen Merity, Caiming Xiong, James Bradbury and Richard Socher
  ([arXiv 1609.07843](https://arxiv.org/abs/1609.07843)): the Wikipedia text. This and all the other texts here are downloaded, not included.
- **Source code** from Lua, Requests, Serde, jQuery, zlib, Click, axios, jq, Jinja, fd and Preact, each under its own open licence, listed with the exact versions in [`text.py`](src/wicktrim/text.py).
- **Medicine, science and engineering**: 59 journal articles under CC BY from [PubMed Central](https://pmc.ncbi.nlm.nih.gov)'s open files. Each article's number is in `text.py`; its authors are named on its page there.
- **Math**: Jiri Lebl's [Basic Analysis](https://github.com/jirilebl/ra) and [Notes on Diffy Qs](https://github.com/jirilebl/diffyqs) (CC BY-SA 4.0), the [Open Logic Project](https://openlogicproject.org) (CC BY 4.0), Jason Siefken's
  [IBL Linear Algebra](https://github.com/siefkenj/IBLLinearAlgebra) (CC BY-SA 3.0), Evan Chen's [Napkin](https://github.com/vEnhance/napkin) (CC BY-SA 4.0), and Robert Beezer's [A First Course in Linear Algebra](https://github.com/rbeezer/fcla) (GFDL).
- **Tool calls**: Nous Research's [hermes-function-calling-v1](https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1) (Apache-2.0).
- **Long chats**: from Nebius's [SWE-rebench-openhands-trajectories](https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories) (CC BY 4.0), by Maria Trofimova, Anton Shevtsov, Ibragim Badertdinov, Konstantin Pyaev, Simon Karasik and Alexander Golubev. We leave out the agent's
  orders and cut long tool answers.
- **Photos** for models that can see: 24 that their makers gave away for any use (CC0) on [pxhere](https://pxhere.com), from the collection [nyuuzyou/pxhere](https://huggingface.co/datasets/nyuuzyou/pxhere). Which ones is in [`pictures.py`](src/wicktrim/pictures.py). The 24 charts, forms and
  screens beside them are our own drawings and are included.
- **UltraTerminal** ([harness-hub/UltraTerminal](https://huggingface.co/datasets/harness-hub/UltraTerminal)): `ultra_jobs.py` can
  take tasks from it, only those under permissive licences. Part of the text behind our large models' prices. Not included.
- **NemoChonk's layers** in PyTorch: Hugging Face's draft by vasqu
  ([transformers PR 52217](https://github.com/huggingface/transformers/pull/52217), Apache-2.0), used at a pinned commit, not included.
  The settings in `nemochonk_tiny.py` follow Mistral's `params.json`. Reading the BF16 originals follows NVIDIA's NeMo Automodel.

## In the run scripts

- **Lamplight** ([MouseWurX/lamplight](https://github.com/MouseWurX/lamplight)): our llama.cpp, MIT like the original. It wrote and
  scored the large files.
- **The rental kit** in [Bob](https://github.com/MouseWurX/Bob) (GPL-3.0): the `kc_` commands. Linked, not included.
- The published files stay under the licences of the models they were made from, named on each model page.

## In the window

- **Lightsmith** ([MouseWurX/Lightsmith](https://github.com/MouseWurX/Lightsmith), GPL-3.0): the colours, icons, type and
  most of the controls.
- **egui** (Emil Ernerfeldt and contributors, MIT or Apache-2.0), **egui_software_backend**, **rfd**, **open**,
  **serde_json** and **resvg**: drawing, folder dialogs and reading what the program reports. The versions are in
  `gui/Cargo.lock`, each under its own licence.

## Ideas

- **YAQA** (Albert Tseng, Zhaofeng Sun, Christopher De Sa; [arXiv 2505.22988](https://arxiv.org/abs/2505.22988)): judging a
  weight's error from both its input and its output side. Our records and the drift estimate follow the paper; the code is
  our own.
- **RCO** (Helcig and Alistarh, ISTA-DASLab; [arXiv 2605.00649](https://arxiv.org/abs/2605.00649),
  [IST-DASLab/RCO](https://github.com/IST-DASLab/RCO), Apache-2.0): picking a type for each weight under an exact size. Our
  picker is our own code and spends the bytes by drift.
- **MoE-XBench** (Benazir et al.; [arXiv 2608.21693](https://arxiv.org/abs/2608.21693)): compression steps that look fine alone can do harm together. That is why
  parts of a hard-squeezed plan are now tested again from inside it. The tests and the way they go into the prices are our own.
- **NariQ** (Nari Labs; [arXiv 2611.26157](https://arxiv.org/abs/2611.26157)): types chosen per part on a model's own
  agent work, the idea our planner grew from.
- **One budget for cuts and types**, where removing an expert is the 0-bit choice of the same plan. The ideas behind this were already out there. The budget
  follows NariQ and RCO (above), which we knew before we started. An appendix of RCO's paper (E.2) also lets each expert be pruned or given 2 to 5 bits. Our notes from then don't mention it, but we had the paper, so we don't claim to have got here without RCO.
  We wrote our version on 29 November 2026, without knowing of the four below. We learned of them on 28 December, after they were public and so was our paper. We have run none of the four, and no cut our planner chose has been measured.
  - **Bayesian Bits** (van Baalen et al., 2020; [arXiv 2005.07093](https://arxiv.org/abs/2005.07093)): 0 bits as one more choice beside the other bit sizes.
  - **ProQuant** (Chen, Yan, Bao, Chen, Zhang, October 2026; [arXiv 2610.30779](https://arxiv.org/abs/2610.30779)): the closest to ours. It picks which experts to remove and how many bits the rest get in one step.
  - **DartMoQP** (Zhang, Wang, Li, Qiao, Zhang, December 2026; [arXiv 2612.18252](https://arxiv.org/abs/2612.18252)): the same for slices inside each expert.
  - **Collaborative Compression** (Chen et al., 2025; [arXiv 2509.25689](https://arxiv.org/abs/2509.25689)): cuts experts first, then mixes llama.cpp's types under a memory budget.
- **FWSP** (Lin Yao; [arXiv 2611.34612](https://arxiv.org/abs/2611.34612)): editing a finished file with forward passes only, checked in pairs and undone
  on a loss. The idea behind [`forward_tune.py`](https://github.com/MouseWurX/WickTrim/blob/e70309d51f33f138155a6425d00cda031cf75d20/src/wicktrim/scripts/forward_tune.py), which we no longer use. The paper has no public code; ours is our own.
- **GSQ** (Dadgarnia et al., ISTA-DASLab; [arXiv 2604.18556](https://arxiv.org/abs/2604.18556),
  [IST-DASLab/GSQ](https://github.com/IST-DASLab/GSQ), Apache-2.0): the goal our better rounding works toward. The search
  is a different one and our own, so files made with it are not GSQ files.
- **HOPE** (Alex M. Tseng, Prannay Kaul, Luca Zancato, Wei Xia, Stefano Soatto, Amazon;
  [arXiv 2609.18916](https://arxiv.org/abs/2609.18916), [awslabs/HOPE](https://github.com/awslabs/HOPE), Apache-2.0):
  `hess_hf.py` also adds up HOPE's statistics on which experts work together, the same sums as its `calibrate.py`. This
  program does not use them yet.
- **Dory2.0** (NVIDIA; [ggml-org/llama.cpp PR 32766](https://github.com/ggml-org/llama.cpp/pull/32766), MIT): `dory2.py` follows the
  model graph in that pull request. The block solver for its delta products is our own.
