== Lecture 1: Tokenisation

A tokeniser converts between raw inputs (bytes) and sequences of integers (tokens).

Raw text is generally represented as Unicode strings.

A language model places a probability distribution over sequences of tokens.

So we need a procedure that encodes strings into tokens, and decodes tokens into strings.

=== Some observations
- A word and its preceding space are part of the same token
- A word at the beginning and in the middle are represented differently
- Numbers are tokenised into very few digits


Compression ratio of a tokeniser is the number of bytes per token. The larger the compression ratio, the shorter the sequence (really good because attention is quadratic).

Can increase vocab size, but it leads to sparsity.

Simply assigning one unicode character to a number is inefficient because a lot of characters are very rare.

Can turn strings into bytes. Most common unicode encoding is UTF-8. So some characters can be represented by 1 byte. Results in a longer sequence, but the numbers are smaller. Compression ratio of 1 which is also bad.

Can break a sentence into chunks of words and punctuation, keeping words together, keeping each token meaningful.

Compression ratio is better but still not great because vocab can be huge, with so many words model wont learn much about them. Doesn't have a fixed vocab size, and new words can mess it up.

Byte Pair Encoding (BPE) is goo!

From the 90s. Main idea is to train the tokeniser on raw text to construct a vocabulary tailored to the data. Common sequences of bytes are represented by a single token, rare ones are represented by more.

Start with each byte as a token, and successively merge the most common pair of adjacent tokens.

To encode new material, apply the same merges which you applied.



== Syllabus stuff

Notable refinements to basic transformer:
- Activation functions: ReLU, SwiGLU
- Positional encodings: sinusoidal, RoPE
- Normalisation: LayerNorm, RMSNorm, QK norm, pre-norm vs post-norm
- Attention: full, sparse/local attention, group-query attention, multi-head latent attention
- Recurrence/state-space models/linear attention: Mamba, Gated DeltaNet
- MLP: dense, mixture of experts
- Shape (hidden dimension, depth, number of heads, number of experts)

=== Training
- Loss function (next token prediction, multi-token prediction)
- Optimiser such as AdamW, SOAP, Muon
- Initialisation scale, Xavier init, MuP
- Learning rate schedule, cosine, WSD
- Regularisation, dropout, weight decay
- Batch size, critical batch size
- MoE specific, load balancing

High-level principle is about balancing:
- Expressivity
- Stability
- Efficiency

=== Basics
Resource accounting:
$ "total flops" = 6 dot 70 e 9 dot 1 e 12 $
- For training 70B parameters on 1T tokens

Compute and memory are not done in the same place, so efficiently transferring between the two is important.

Roofline analysis helps us understand whether we are compute or memory bound.

Benchmarking and profiling.

=== Kernels
A kernel is a function that runs on GPU. When using PyTorch, each primitive operation launches a standard kernel. Can write custom kernels to really speed stuff up. The main principle of this optimisation is organising computation to minimise data movement (like doing stuff concurrently from one memory read and then ending with one write).

More stuff:
- Operator fusion (matmul + activation), tiling (flash attention)
- Warp divergence, memory coalescing, bank conflicts, occupancy, bulk-async memory transfers
- Write kernels in stuff such as CUDA and Triton

=== Parallelism
When training on lots of GPUs, the principle of minimising data movement still holds. Use methods such as gather, reduce, and all-reduce. Shard memory (parameters, activations, gradients, optimiser states) across GPUs. And splitting up computation in numerous ways.

=== Inference
Goal of inference is to generate tokens given a prompt (to actually use a model). Needed for reinforcement learning, test-time compute, and evaluation.

Inference has two phases: prefill and decode.

Prefill is when tokens are given, this can be done all at once (compute bound).

Decoding is sequential, done one token at a time (memory bound because it has to read a lot in each iteration).

Methods to speed up inference:
- Use cheaper model (model pruning, quantisation, distillation)
- Speculative decoding, use a cheaper "draft" model to generate tokens and use full score in parallel.
- System optimisations such as fused kernels, continuous batching.

=== Scaling laws
When you have a huge amount of compute to do for a model, you cannot use normal hyperparam tuning, so choosing good parameters is super important.

Think of a scaling recipe, takes a flop budget and gives hyperparameters.

Found by:
- Run smaller experiments to compute loss at those scales
- Fitting scaling laws to predict loss of the recipe at the target scale.

Now using this you can:
- Optimise the scaling recipe targeting a larger scale using smaller scale experiments.
- Predict loss at target scale before actually running it.

In order to get these predictable scaling laws, parametrise the model in a way to get hyperparameter transfer. Predictability is at least as import as optimality.

For model size N and tokens D, $D = 20 N$ is roughly optimal.
- Not taking into account inference costs.

=== Evaluation
- Internally it guides model development
- Externally measures absolute quality of a real use case

Perplexity runs on private documents not on the internet (to avoid contamination). There are also other evals such as terminal-bench etc.

LLMs are quite general purpose, so they need a diverse set of evals.

=== Data curation
Often getting stuff from the internet. Contentious on free use etc. Also converting from HTML and PDF etc, also involves a lot of filtering, deduplicating, data mixing, and generating synthetic.

Pretraining data: Large and diverse

Mid-training data: high quality, long-context

Post-training data: supervised fine-tuning (conversations, traces)

=== Alignment

Can improve model further with weak supervision.

Template:
- Generate responses
- Score the responses
- Update model

Uses algorithms such as:
- Proximal policy optimisation (PPO) from RL
- Direct policy optimisation (DPO) for preference data, simpler than PPO
- Group relative preference optimisation (GRPO) removes value function.

Challenges:
- RL algorithms are unstable and hard to tune
- At scale requires a lot of new infrastructure (inference with async rollouts)
- Constantly trading off systems efficiency and on-policyness

-----------------------

Efficiency is king.
- Resources is data + hardware
- Optimising for what you have.
