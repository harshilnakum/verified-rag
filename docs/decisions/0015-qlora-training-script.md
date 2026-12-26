# 0015: The QLoRA training script

## Decision

**Shape.** The script has three small modules. `train_config.py` reads and checks the settings. `train_data.py` turns the dataset rows into token ids and pads batches. `train_lora.py` is the command and the only file that imports `torch`, `peft` and `transformers`, and it does so inside the functions that need them. That keeps the logic testable on a laptop without a GPU or the heavy libraries. The libraries are in a separate `train` dependency group so `make install` stays light.

**Loss on the answer only.** The prompt (system and user messages) gets the label `-100`, which the loss ignores. The loss counts only the assistant answer and the end token. The model should learn to produce the JSON verdict and not to repeat the passages.

**Too long rows.** A row longer than `max_length` is dropped and counted, never cut. A cut prompt would remove the end of the claim or a passage and teach the model a wrong label.

**Settings.** 4-bit NF4 with double quantization, bf16 compute, LoRA rank 16, alpha 32, dropout 0.05 on all attention and MLP projections, learning rate 2e-4 with cosine decay and 3 percent warmup, batch 4 with 4 accumulation steps (16 examples per step), 2 epochs, gradient checkpointing, a paged 8-bit AdamW. With 3999 training rows that is 250 steps per epoch and 500 in total. These are the usual QLoRA defaults. They are not tuned.

**Model id.** The committed config holds the placeholder `SET_MODEL_ID` and the loader refuses it. The id is given with `--base-model` or in a local config. The exact id of the planned base model is still open, so no id is guessed in the repo.

**PACE.** `finetune/pace/train.sbatch` asks for one GPU, 8 CPUs, 64 GB and 6 hours, and reads `BASE_MODEL` from the environment. It stops with an error if that is unset.

**Dry run.** `--dry-run` prints the base model, the label counts of both splits and the step plan, and exits without loading a model.

## Why

Most training bugs are data bugs: wrong masks, cut prompts, silent label shifts. Those can be tested without a GPU, so they are tested. The part that needs a GPU is a thin call into `Trainer`.

## Not done yet

The training functions (`load_model`, `train`, the arguments) have never run. There is no GPU here and the model weights cannot be downloaded. Their first run is on PACE. Until then they are untested code, and the interview answer must say so. The only checks are the 56 tests of the config, the encoding and the command line, with a fake tokenizer.

## Options considered

- Full fine-tuning: needs far more memory than one PACE GPU gives.
- Loss on the whole sequence: wastes capacity on text the model never needs to write.
- Cutting long rows: keeps more data but can change the label.
- `trl` SFTTrainer: less code, but hides the masking, which is the part to verify.
