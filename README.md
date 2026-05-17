# MicroGPT Transformer Gremlin

A tiny C++17 GPT-style Transformer built for learning and poking with a stick.

This is a **real causal Transformer architecture**, but intentionally tiny and slow:

- char-level tokenizer
- token embeddings
- positional embeddings
- pre-norm Transformer blocks
- causal multi-head self-attention
- feed-forward MLP
- final LayerNorm
- language-model head
- cross-entropy next-token training
- AdamW optimizer
- gradient clipping
- binary save/load
- CLI train/generate modes
- optional OpenCL backend for dense forward projections

It is not meant to compete with real LLM libraries. It is meant to be readable.

## Build

```bash
cmake -S . -B build
cmake --build build -j
```

OpenCL is optional. CMake enables it when OpenCL headers/libraries are found.

To force CPU-only build:

```bash
cmake -S . -B build -DMICROGPT_ENABLE_OPENCL=OFF
cmake --build build -j
```

## Quick demo training

```bash
./build/microgpt --train data/tiny_poems.txt --save gremlin.mgpt --epochs 25 --steps 800 --prompt moon
```

## Generate from saved model

```bash
./build/microgpt --load gremlin.mgpt --prompt "rust station" --max-new 300
```

## OpenCL backend

List devices:

```bash
./build/microgpt --list-opencl
```

Use OpenCL:

```bash
./build/microgpt \
  --load gremlin.mgpt \
  --backend opencl \
  --opencl-platform 0 \
  --opencl-device 0 \
  --prompt "moon station"
```

Training can also use `--backend opencl`, but the current backend is intentionally partial: dense `Linear::forward()` projections run on OpenCL, while attention softmax, manual backpropagation, AdamW, and sampling remain CPU-side. For very tiny models, CPU can still be faster because OpenCL transfer overhead is high.

## Better training attempt

```bash
./build/microgpt \
  --train data/tiny_poems.txt \
  --save gremlin.mgpt \
  --epochs 150 \
  --steps 2000 \
  --context 64 \
  --embed 32 \
  --heads 2 \
  --layers 1 \
  --ff 128 \
  --lr 0.0015 \
  --prompt void
```

## Data format

The model only sees raw text. The suggested format is:

```text
<PROMPT>moon</PROMPT>
<RESPONSE>
Moonlight sleeps on silver stone,
Night winds whisper all alone.
</RESPONSE>
```

Inference seeds the model with:

```text
<PROMPT>your prompt</PROMPT>
<RESPONSE>
```

Then it samples characters until `</RESPONSE>` or the max-new-character limit.

## Math documentation

Start here if you have never seen this code before:

```text
docs/MATH_WALKTHROUGH.md
```

It explains the model primarily from the math/data-flow perspective:

```text
text -> token IDs -> embeddings -> attention -> feed-forward -> logits -> sampling
```

OpenCL-specific notes are here:

```text
docs/OPENCL_BACKEND.md
```

## Important limitations

- Training is batch-size 1.
- Backpropagation is written manually for readability.
- Character-level tokenization is simple but inefficient.
- The included dataset is intentionally tiny.
- OpenCL acceleration is partial and mainly educational in this version.
- The model needs repeated examples to learn anything coherent.
- This is educational code, not a production ML framework.

## Project layout

```text
include/microgpt/
  config.hpp            model/training/generation config
  tensor.hpp            tiny 2D tensor helper
  parameter.hpp         trainable parameter + AdamW state
  tokenizer.hpp         char-level tokenizer
  layers.hpp            Linear, LayerNorm, FeedForward, CausalSelfAttention, TransformerBlock
  model.hpp             MicroGPT model
  train.hpp             corpus training and generation helpers
  serialization.hpp     binary save/load
  opencl_backend.hpp    optional OpenCL runtime + Linear::forward acceleration
src/
  *.cpp                 implementations
docs/
  MATH_WALKTHROUGH.md   readable math/data-flow explanation
  OPENCL_BACKEND.md     OpenCL build and backend notes
```


# Terminology / Tuning Glossary

This section explains the most important machine-learning terms used by the project.

## Token

A token is the smallest piece of text the model understands.

This project currently uses a **character-level tokenizer**, meaning:

```text
"moon"
→ ['m', 'o', 'o', 'n']
```

Each character becomes an integer ID.

Example:

```text
'm' = 42
'o' = 55
'n' = 49
```

The model does NOT directly understand text. It only understands token IDs and vectors of floating point numbers.

---

## Vocabulary (vocab)

The vocabulary is the full list of known tokens.

For a character tokenizer this usually contains:

- letters
- digits
- spaces
- punctuation
- newline characters

Example:

```text
vocab size = 96
```

This means the model knows 96 possible character tokens.

Larger vocabularies:
- can represent text more efficiently
- require larger output layers
- increase memory usage

---

## Context Length

Context length is how many previous tokens the model can "see".

Example:

```text
context = 64
```

The model can only look at the last 64 tokens while predicting the next one.

Longer context:
- improves memory of previous text
- increases attention computation cost
- uses more VRAM/RAM

Attention complexity grows approximately like:

```text
O(context²)
```

because every token compares itself against many other tokens.

---

## Embedding Size

Tokens are converted into vectors called embeddings.

Example:

```text
embedding size = 32
```

This means every token becomes:

```text
[token] → [32 floating point numbers]
```

Embeddings let the model store learned relationships between symbols.

---

## Attention Head

Each attention head learns different relationships between tokens.

One head may learn:
- punctuation structure

Another may learn:
- repeated words
- rhyme patterns
- sentence flow

Multiple heads allow the model to observe several patterns simultaneously.

---

## Epoch

An epoch is one full pass over the training process.

Example:

```text
epochs = 10
```

means:

```text
repeat training 10 times
```

More epochs:
- improve learning at first
- eventually cause overfitting
- increase training time

---

## Step

A step is one optimizer update.

During each step:

```text
1. Run forward pass
2. Compute predictions
3. Compute loss
4. Backpropagate gradients
5. Update weights
```

---

## Loss

Loss measures how wrong the model currently is.

Large loss:
- predictions are bad

Small loss:
- predictions are closer to expected output

Training tries to minimize loss over time.

---

## Learning Rate

Learning rate controls update strength.

Small learning rate:
- slower but stable learning

Large learning rate:
- faster learning
- may explode/diverge

---

## Transformer Block

A Transformer block contains:

```text
LayerNorm
→ Self Attention
→ Residual Add
→ LayerNorm
→ FeedForward
→ Residual Add
```

This structure is repeated several times.

---

## Self-Attention

Self-attention allows tokens to look at previous tokens.

Example:

```text
"The cat sat because it was tired"
```

The token:

```text
"it"
```

can learn to attend to:

```text
"cat"
```

instead of unrelated tokens.

This is the core idea behind GPT-style models.

---

## Why OpenCL May Not Speed Up Tiny Models

Users often expect GPUs to massively accelerate all neural networks.

However, tiny educational models behave differently.

This project currently accelerates only matrix-heavy forward operations.

Reasons speedup may be small:

1. Model is extremely tiny
   - GPU launch overhead becomes comparable to actual work.

2. CPU ↔ GPU memory transfer overhead
   - Sending small tensors to GPU repeatedly is expensive.

3. Batch size = 1
   - GPUs prefer large parallel workloads.

4. Attention logic still partly runs on CPU
   - Only dense linear projections are OpenCL accelerated.

5. Educational architecture prioritizes readability over kernel fusion.

---

## How To Get Larger OpenCL Speedups

The biggest gains usually come from:

- larger batch sizes
- larger embedding sizes
- larger context lengths
- larger datasets
- moving ALL attention operations to GPU
- minimizing CPU↔GPU transfers
- fused kernels
- persistent GPU buffers

Tiny models are often already "fast enough" on CPU.



# Experiment Configuration

The repository includes a real runtime experiment config:

```text
configs/default_experiment.cfg
```

Load it with:

```bash
./build/microgpt --config configs/default_experiment.cfg --train data/tiny_poems.txt --save gremlin.mgpt --prompt moon
```

CLI flags override config values, which is useful for controlled experiments:

```bash
./build/microgpt --config configs/default_experiment.cfg --embed 128 --layers 4 --backend opencl
```

Print the effective config without training:

```bash
./build/microgpt --config configs/default_experiment.cfg --print-config
```

Users are encouraged to:
- modify model size
- compare CPU vs OpenCL scaling
- measure convergence
- study overfitting
- experiment with architecture tradeoffs

Additional reading:

```text
docs/EXPERIMENT_GUIDE.md
docs/OPENCL_PERFORMANCE.md
docs/MATH_WALKTHROUGH.md
```



# OpenCL Backend Upgrade

The OpenCL backend is no longer forward-only.

It now accelerates:

```text
Linear::forward()
Linear::backward()
```

and uses reusable OpenCL buffers to avoid creating/destroying GPU buffers on every layer call.

This is still partial GPU training, not a full PyTorch-style GPU engine. The readable CPU code still owns:

```text
attention softmax
attention backward
LayerNorm
GELU
AdamW
gradient clipping
sampling
```

For details, read:

```text
docs/GPU_BACKEND_UPGRADE.md
docs/OPENCL_PERFORMANCE.md
```


# Prompt/Response Boundary Fix

Training data may still be written with readable tags:

```text
<PROMPT>moon</PROMPT>
<RESPONSE>
Moonlight sleeps on silver stone.
</RESPONSE>
```

During new training runs, the program now converts these visible tags into
invisible control tokens. This prevents the model from learning `<RESPONSE>` and
`<PROMPT>` as normal generated text.

See:

```text
docs/SEQUENCE_BOUNDARIES.md
```

Important: old `.mgpt` files trained with visible tags may still leak tag text.
Retrain from scratch with the updated code for the clean behavior.

# Sequence-Window Trainer Update

Training now uses a sequence-window multi-target trainer.

Old behavior:

```text
one Transformer pass = one supervised target
```

New behavior:

```text
one Transformer pass = many supervised row targets from the same context window
```

This is closer to real GPT training and reduces the need for huge `steps_per_epoch` values.

Useful docs:

```text
docs/SEQUENCE_WINDOW_TRAINER.md
docs/GOBLIN_OUTPUT_TROUBLESHOOTING.md
```

Recommended first run for readable output:

```bash
./build/microgpt \
  --config configs/readable_goblin.cfg \
  --train data/tiny_poems_extended.txt \
  --save gremlin_readable.mgpt \
  --prompt moon
```

Recommended GPU comparison run:

```bash
./build/microgpt \
  --config configs/gpu_sequence_medium.cfg \
  --train data/tiny_poems_extended.txt \
  --save gremlin_gpu.mgpt \
  --prompt moon
```

For direct CPU vs OpenCL comparison, run the same config twice and override only backend:

```bash
./build/microgpt --config configs/gpu_sequence_medium.cfg --backend cpu    --train data/tiny_poems_extended.txt --save cpu.mgpt
./build/microgpt --config configs/gpu_sequence_medium.cfg --backend opencl --train data/tiny_poems_extended.txt --save gpu.mgpt
```

# Training Stability Fixes

This version contains important code-level training fixes for prompt/response experiments:

```text
docs/TRAINING_STABILITY_FIXES.md
```

Key changes:

- training windows are bounded to one prompt/response example
- training now sees left-padded prompt-start contexts, matching generation
- first response tokens are loss-boosted with `response_start_boost`
- generation can ban unknown tokens and hard repeated-character runs

Recommended first readable run:

```bash
./build/microgpt \
  --config configs/readable_goblin.cfg \
  --train data/tiny_poems_extended.txt \
  --save gremlin_readable.mgpt \
  --prompt moon
```

For debugging generation quality, use conservative sampling:

```bash
./build/microgpt --load gremlin_readable.mgpt --prompt moon --temperature 0.2 --top-k 2
```
