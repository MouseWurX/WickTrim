# Credits

WickTrim is made by MouseWurX, and was developed inside [Bob](https://github.com/MouseWurX/Bob), our local AI agent.

## Used at run time, not included here

- **llama.cpp and ggml** ([ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), MIT), by Georgi Gerganov and
  contributors: the GGUF format, every quantization type, and the tools that convert, write and measure the files.
- **PyTorch** (BSD-3-Clause), **transformers**, **accelerate**, **huggingface_hub** and **safetensors** by Hugging Face
  (Apache-2.0), **NumPy** (BSD-3-Clause).
- **WikiText-2** (CC BY-SA), by Stephen Merity, Caiming Xiong, James Bradbury and Richard Socher
  ([arXiv 1609.07843](https://arxiv.org/abs/1609.07843)): the default text. It is downloaded, not included.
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
- **NariQ** (Nari Labs; [arXiv 2611.26157](https://arxiv.org/abs/2611.26157)): types chosen per part on a model's own
  agent work, the idea our planner grew from.
- **FWSP** (Lin Yao; [arXiv 2611.34612](https://arxiv.org/abs/2611.34612)): editing a finished file with forward passes only, checked in pairs and undone
  on a loss. The idea behind `forward_tune.py`. The paper has no public code; ours is our own.
- **GSQ** (Dadgarnia et al., ISTA-DASLab; [arXiv 2604.18556](https://arxiv.org/abs/2604.18556),
  [IST-DASLab/GSQ](https://github.com/IST-DASLab/GSQ), Apache-2.0): the goal our better rounding works toward. The search
  is a different one and our own, so files made with it are not GSQ files.
- **HOPE** (Alex M. Tseng, Prannay Kaul, Luca Zancato, Wei Xia, Stefano Soatto, Amazon;
  [arXiv 2609.18916](https://arxiv.org/abs/2609.18916), [awslabs/HOPE](https://github.com/awslabs/HOPE), Apache-2.0):
  `hess_hf.py` also adds up HOPE's statistics on which experts work together, the same sums as its `calibrate.py`. This
  program does not use them yet.
- **Dory2.0** (NVIDIA; [ggml-org/llama.cpp PR 32766](https://github.com/ggml-org/llama.cpp/pull/32766), MIT): `dory2.py` follows the
  model graph in that pull request. The block solver for its delta products is our own.
