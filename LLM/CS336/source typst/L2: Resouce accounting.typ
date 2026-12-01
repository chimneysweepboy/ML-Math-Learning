= Lecture 2: Resource management and PyTorch

Models are comprised of lots of tensors, tensors have shapes and precisions.

== Tensors memory
Almost everything can be stored as a floating point number. Standard for science is float32 (1 sign, 8 bit exponent, 23 bit fraction). In deep learning float32 can get messy.

*Memory usage of tensors*
With a 4x8 matrix of f32, so $4 dot 8 dot 4 = 128 "bytes"$ (4 bytes per number)

For a matrix in feedforward layer of GPT-3:
$ 2304 dot 1024 dot 1024 = "2.3GB" $

*f16*
For f16 there is 1 bit sign, 5 bit exponent, 10 bit mantissa.
- This is too little for modern DL.

*bfloat16*
Developed by google brain. Gives more bits to the exponent (1 sign, _8_ bits for exponent, _7_ bits for mantissa). This has greater range (same as f32) but poorer resolution, which is an ok tradeoff for DL because there is less under/overflow.

*fp8*
2 different versions, one has 4 for exponent and 3 for mantissa, other has 5 for exponent and 2 for mantissa.
- H100s support these two

*fp4*
Only 4 bits, common to scale all the values by some constant which changes the range.

=== Implications on training
- Training with f32 works best but uses a lot of memory.
- Training with fp8, float16, and bf16 can be risky and unstable.

So it has become common to use mixed precision training.
- Use bf16 for parameters, activations, and gradients.
- Use fp32 for optimiser states.
- PyTorch has a library which does this automatically (AMP).

=== Tensors on GPUs
Make sure to do this and take advantage of the goated parallelism from GPUs.

=== Computing with tensors
*Einops*
Easy to mess up dimensions of tensors, which are really important to get right. Einopions are named, inspired by Einstein summation notation. Like genraralised matrix multiplication with good bookkeeping.

=== Tensor operation flops
A FLOP (floating point operation) is a basic operation like addition or multiplication.
- FlOPs, plural of floating point operation
- FLOP/s is floating point operations per second, used to measure the speed of hardware

GPT-3 took 3.13e23 FLOPs, GPT-4 is speculated to have taken 2e25 FLOPs.

H100 has peak performance of 1979 teraFLOP/s with sparsity, 50% without, so it is common to divide spec number by 2.

If you have 8 H100s for 1 week:
$ "total flops" = 8 * (60 dot 60 dot 24 dot 7) dot "H100_flop_per_sec" $

=== Linear model
- $b$ points
- each point is $d$-dimensional
- linear model maps each $d$-dimensional vectors to a $k$-dimensional output
- number of flops is $"flops" = 2 dot B dot D dot K$

=== FLOPs of other operations
- Element-wise operation on $m times n$ matrix requires $O(m n)$ FLOPs.
- Addition of two $m times n$ matrices requires $m n$ FLOPs.

Interpretation:
- B is number of data points
- (D, K) is number of parameters
- FLOPs for forward pass is $2 dot "#tokens" dot "#parameters"$
This generalises to Transformers (first order approximation)

FLOPs calculations to wall clock time (seconds). Time 1 matmul, and divide total flops by that.

GPU spec sheet has a FLOP peak performance. FLOP/s depend a lot on the data type.

== MFU: Model FLops Utilisation
Defined as:
$ "actual_flops_per_sec" / "promised_flops_per_sec" $
- Usually MFU of $>= 0.5$ is quite good. Will be higher if matmuls dominate.

== Summary
- Matmuls dominate the computation
- Number of FLOP/s depends on hardware and data type.
- MFU

== Arithmetic intensity
Compute process:
- Send inputs from memory to accelerator
- Perform computation
- Send output back to memory

Depends upon:
- Accelerator speed (FLOP/s)
- Memory bandwidth (byte/s)

h100 FLOP/s is 1979e12/2 (without sparsity), and h100 B/s is 3.35e12

*ReLU*
$n = 1024 dot 1024$ and have $upright(x) = (1_(1),...,1_(n))$ with $y = bold("torch.reLU")(upright(x))$

Bytes is $2 dot n + 2 dot n$, reading $upright(x)$ and writing $upright(y)$, with bf16 taking 2 bytes. Flops is $n$ computations.

Communication time = $"bytes" / "H100_bytes_per_sec"$

Computation time = $"flops" / "H100_flop_per_sec"$

Assuming we can overlap communication and computation time perfectly:
$ "total_time" = max("communication time", "computation time") $

Bottleneck:
- Memory-bound: communication time > computation time
- Compute-bound: computation time > communication time

ReLU is memory bound.

Accelerator intensity: how much work can accelerator do per bytw transferred? $"h100_accelerator_intensity" = "H100_flop_per_sec" / "H100_bytes_per_sec"$

Arithmetic intensity is how much actual work per byte for this workload? Arithmetic intensity = $"flops"/"bytes"$

Memory-bound: Arithmetic intensity < accelerator intensity
Compute-bound: accelerator intensity < arithmetic intensity

In general we will be memory bound, so higher arithmetic intensity is good. For example use more complex activation functions.

Matrix multiplication is compute bound, bytes grows $n^(2)$ and flops grows $n^(3)$, so works good for larger batch sizes and matrices.

Number precision also plays a part in both arithmetic and accelerator intensity.

=== Deep linear network
Deep network with $L$ layers, and $D times B$-dimensional inputs, activations, and outputs.

With $D = 8$, and $L = 3$, the number of parameters is $(D dot D) dot L = 192$.

=== Gradient FLOPs
Ignoring ReLU, have $B = 1024$ and $D=256$.

For back pass in example we need to compute:
- h1_grad = $(d"loss")/(d"h1")$
- w2_grad = $(d "loss")/(d w 2)$

So number of backward flop = $2 dot B dot D dot D + 2 dot B dot D dot D$, so 2x more expensive than forward pass.

So:
- Forward pass: $2("# data points")("# parameters")"FLOPs"$
- Back pass: $4("# data points")("# parameters")"FLOPs"$

So total is: $6("# data points")("# parameters")"FLOPs"$

This is just multi layer perceptron but it a good approximation for short context length transformers.

=== Optimiser
AdaGrad optimiser:
- AdaGrad = SGD + averaging by grad^2

When you take an optimiser step, for each parameter group doing the calculations.

=== Memory
parameters: Parameter memory = $2 dot (D dot D dot L)$
- 2 bytes for bf16
Activations: activation_memory = $2 dot B dot D dot L$

Gradients: gradient_memory = $2 dot "# parameters"$

Optimiser states: Optimiser state memory = $4 dot "# parameters"$
- Customary to use fp32 for stability (accumulating averages over powers over many steps)

== Compute
For one step, number of parameters is $D dot D dot L$, and flops = $6 dot B dot "num_parameters"$

=== Gradient accumulation
Large batch sizes improve training stability but activation memory scales with batch size, which can become too large.

Gradient accumulation:
- Compute gradient in small batches
- Accumulate the gradients (dont zero out)
- Every batch size / micro batch size stedpd, update the parameters and zero out the gradients

=== Activation checkpointing
For training, need to store the activations of all layers. For inference we don't compute gradients, only need to store current layers activations.

In the forward pass, keep only activations at subset of layers, in back pass recompute missing activations from the last checkpoint, trading off memory for compute.

If you store each layers activations, then activation memory is $O(L)$ with no recomputation. If you store no activations, then activation memory is $O(1)$ and compute is $O(L^(2))$, and if you store every $sqrt(L)$ layers, then activation memory is $O(sqrt(L))$ and computation is $O(sqrt(L))$ which balances nicely.
