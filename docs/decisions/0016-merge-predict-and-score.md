# 0016: Merge, predict and score the verifier

## Decision

**Three small commands.** `merge_lora` folds the adapter into the base model and saves it with its tokenizer. `predict` runs a model over the test rows with greedy decoding and writes one `{id, prediction}` line per row. `score_verifier` reads the gold rows and the predictions and prints accuracy, precision, recall and F1 for each label, and the macro F1. The scorer is pure Python. The other two import `torch` and `transformers` only inside the functions that need them, as in decision 0015.

**Reading the answer.** The scorer takes the first whole word in the answer that is one of the three labels. It matches whole words only, so `UNSUPPORTED` is never read as `SUPPORTED`. If no label word appears, the answer counts as `NONE`: it is wrong for its row and lowers recall, and it is not credited to any label's precision.

**Macro F1.** The headline number is the mean of the three label F1 scores. The three labels have equal counts in the dataset, so accuracy and macro F1 will be close. Macro F1 is still the number to report because it also shows which label fails.

**GGUF.** `finetune/pace/to_gguf.sh` calls the conversion and quantize tools from a llama.cpp checkout (`LLAMA_CPP` must point to it) and writes a Q4_K_M file by default.

## Measured

- 23 new tests, 593 in total with the database, `make check` passes.
- 8 hand-made bugs in the scorer and the merge checks. 7 were caught at once. The harmonic mean one survived, because my first tests had equal precision and recall. I added a case with precision 0.5 and recall 1.0, and it is now caught.

## Not done

- Nothing here has run on a model. There is no GPU and no model download in this workspace. The first real numbers come from PACE.
- `merge`, `load_model` and `generate` have no test. Tests replace them with fakes.
- `to_gguf.sh` was only checked for its argument errors. The conversion itself has not run.
- The scorer does not read the `reason` text. A right label with a wrong reason scores as correct.
- A model that always answers `SUPPORTED` is the floor. The scorer can show it, but I have not added a baseline command.
