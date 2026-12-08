#align(center)[
  = Bishop Positional encoding
]

Motivation behind positional encoding is that because the query, value, key matrices, and the MLP are the same for all the input tokens, the transformer is equivariant w.r.t the input permutation.

Construct a position encoding vector $upright(r)_(n)$ for each input position $n$ and combine with input token embedding $upright(x)_(n)$ by adding them:
$ tilde(upright(x))_(n) = upright(x)_(n) + upright(r)_(n) $
- Requires that positional encoding vectors have same dimensionality as token embedding vectors.

Intuitively this works because two random vectors in high dimensional space will pretty much be orthogonal. So the network can process the token identity information and position information separately.

Because of residual connections across each layer, position information doesn't get lost when going through multiple layers.

An ideal positional encoding should:
- Provide unique representation for each position
- Be bounded
- generalise to longer sequences
- have a consistent way to express the number of steps between any two input vectors irrespective of their absolute position

Using sinusoidal functions we can construct:
$ r_(n i) = cases(sin(n/L^(i/D)) & "if i is even", cos(n/L^((i-1)/D)) & "if i is odd") $

Another approach is to have a vector of weights at each token position that can be learned with the rest of the model parameters. Because they are not shared they are no longer invariant to input permutations. However with this approach, does not generalise well to longer input sequences, so works best only when input length is quite constant.


