#align(center)[
  Transformers
]

Fundamental concept behind transformer architecture is attention.

In the sentence "I swam across the river to get to the other bank", the specific meaning of the word bank is reliant on the context before it, so building something to properly interpret this is important. In addition some words provide more to that context than others.

Attention uses weighting factors that depend on the specific input data, unlike the fixed weights of a NN.

A transformer is like a more advanced form of embedding, in which a given vector is mapped to a location that depends on the other vectors in the sequence.

=== Transformer processing
Input to a transformer is a set of vectors ${upright(x)_(n)}$ with dimension $D$, where $n = 1, ..., N$. These data vectors are _tokens_. The elements $x_(n i)$ of the tokens are called _features_.

A data vectors are combined into a $N times D$ matrix $upright(X)$ where the $n$th row is the token vector $upright(x)^(top)_(n)$, and where $1,...,N$ labels the rows.\

The main part of a transformer is a function that takes in a data matrix and creates a transformed matrix $tilde(upright(X))$ of the same dimension as the output $upright(X) = "TransformerLayer"[upright(X)]$.

Using multiple transformer layers can make networks learn rich internal representations. Each transformer layer contains its own weights and biases which can be learned using gradient descent and a suitable cost function.

The two parts of a transformer layer consist of an attention mechanism and the second acts on each row independently.

=== Attention coefficients
Input tokens: $upright(x_(1)),...,upright(x_(N))$ in an embedding space

We want to map these to another set $upright(y_(1)),...,upright(y)_(N)$ with same number of tokens but in a new embedding space with richer semantic structure. The value of $upright(y)_(n)$ should depend on all the vectors $upright(x_(1)),...,upright(x)_(N)$. With attention, this dependence should be stronger for the more relevant inputs.

A simple way to represent this is with a linear combination with _attention weights_ $a_(n m)$:
$ upright(y)_(n) = sum^(N)_(m = 1) a_(n m)upright(x)_(m) $
Attention weights should have the following constraints:
$ a_(n m) >= 0 \ sum^(N)_(m = 1) a_(n m) = 1 $
So trivially $0<= a_(n m)<= 1$. For the case $a_(m m) = 1$ it follows that $a_(n m) = 1$ for $n != m$ and then $upright(y)_(m) = upright(x)_(m)$.

We have a different set of coefficients for each output vector $upright(y)_(n)$ to which the constraints apply separately to for each value of $n$.

=== Self-attention
Encoding each file into a _key_ vector, each file encoded is a _value_, a user comparing some values to find most similar is a _query_. Using binary 1 or 0 to return a single vector is called _hard attention_. For transformers we use _soft attention_ which uses continuous variables to measure a degree of match between queries and keys, then weight these differences. This makes it differentiable, so can train with gradient descent.

Each input vector $upright(x)_(n)$ can be treated as a value vector. We can also use $upright(x)_(n)$ as the key vector for an input token $n$. We can use $upright(x)_(m)$ as the query vector for output $upright(y)_(m)$ which can be compared to each of the key vectors.

A measure of similarity is to take dot product $upright(x)^(top)_(n) upright(x)_(m)$, and to impose the constraints from before we can use the softmax function to transform the dot product:
$ a_(n m) = (exp(upright(x)^(top)_(n)upright(x)_(m)))/(sum^(N)_(m = 1) exp(upright(x)^(top)_(n)upright(x)_(m))) $
- No probabilistic interpretation of softmax, it is used just to normalise the weights.

So we can write:
$ upright(Y) = "Softmax"[upright(X)upright(X)^(top)]upright(X) $

This process is called _self-attention_. With the dot product as a measure of similarity it is called _dot product self-attention_.

=== Network parameters
From previous definition, the transformation from input vector to output has no adjustable parameters, also each of the feature values in a token vector have an equal role in determining attention coefficients. To address this define the transformation as such:
$ tilde(upright(X)) = upright(X U) $
- $upright(U)$ is a $D times D$ matrix of learnable weight parameters.

Giving us:
$ upright(Y) = "Softmax"[upright(X U U^(top) X^(top))]upright(X U) $

This allows for more flexibility but $upright(X U U^(top) X^(top))$ is symmetric and we do not want all word relationships to be symmetric.

Can create a more flexible model by having the queries and keys to have independent parameters.

We can define:
$ upright(Q) = upright(X W^(q)) \ upright(K) = upright(X W^(k)) \ upright(V) = upright(X W^(v)) $

$upright(W^(k))$ has dimension $D times D_(upright(k))$ with $D_(upright(k))$ being the length of the key vector. $upright(W^(q))$ must have the same dimension so we can have dot products between the query and key vectors, typical choice is $D_(upright(k)) = D$. $upright(W^(v))$ is the dimension of the output vectors $D times D_(upright(v))$. Multiple transformer layers can be stacked on top of each other if each layer has the same dimension.

Generalising we get:
$ upright(Y) = "Softmax"[upright(Q K^(top))]upright(V) $
- $upright(Q K^(top))$ has dimension $N times N$ and $upright(Y)$ has dimension $N times D_(upright(v))$.

=== Scaled self-attention
Gradients of softmax become exponentially small for small inputs of high magnitude, so we re-scale the product of query and key vectors:
$
  upright(Y) = "Attention"(upright(Q),upright(K),upright(V))) = "Softmax"[(upright(Q K)^(top))/(sqrt(D_(upright(k))))]upright(V)
$
This is _scaled dot product self-attention_.

#align(center)[
  #image("999.png", width: 350pt)
]

=== Multi-head attention
There might be multiple patterns of attention that are relevant at the same time, so to avoid averaging over these effects we can use multiple attention heads in parallel. This will consist of identically structured copied of the single head with independent learnable parameters.

With $upright(H)_(h) = "Attention"(upright(Q)_(h),upright(K)_(h),upright(V)_(h))$, for $h = 1,...,H$.

Heads are concatenated into a single matrix, linearly transformed with $upright(W)^(upright(o))$.

$ upright(Y)(upright(X)) = "Concat"[upright(H_(1)),...,upright(H)_(H)]upright(W)^(upright(o)) $
- $upright(W)^(upright(o))$ is weight matrix for weighting and recombining the heads.

#align(center)[
  #image("998.png", width: 270pt)
]

=== Transformer layers
Multi-head self-attention is the core part of a transformer network. To improve training efficiency we can introduce residual connections that bypass the multi-head structure, so input and output dimension must be the same, $N times D$. This is followed by layer normalisation which also improves training efficiency.
$ upright(Z) = "Layernorm"[upright(Y(X) + X)] $
Sometimes layer norm is replaced by a pre-norm where the normalisation layer is applied before the multi-head self-attention which can be more effective for optimisation.
$ upright(Z) = upright(Y(X')) $
- With $upright(X') = "Layernorm"[upright(X)]$

The output vectors are constrained to the subspace spanned by the input vectors, limiting the expressivity of the attention layer. Can enhance the flexibility by post processing with a standard non-linear NN with $D$ inputs and outputs, called $"MLP"[dot]$ meaning multi-layer perceptron.

To preserve the transformers ability to process sequences of varying lengths, the same shared network is applied to each of the output vectors. Also this can be improved further by using a residual connection. Leading to:
$ tilde(upright(X)) = "LayerNorm"[upright("MLP")[upright(Z)] + upright(Z)] $

#align(center)[
  #image("997.png", width: 100pt)
]

Again can use pre-norm:
$ tilde(upright(X)) = upright("MLP")(upright(Z')) + upright(Z) $

=== Computational complexity
Attention layer has $N$ input and output vectors of length $D$, so a fully connected NN would have $cal(O)(N^(2) D^(2))$ parameters, with the computation cost of one forward pass being of the same order.

For an attention layer, with $D_(upright(k)) tilde.eq D_(upright(v)) tilde.eq D$, the number of parameters will be $cal(O)(D^(2))$. With $N$ input tokens, the computational steps for evaluating dot products in self-attention layer is $cal(O)(N^(2)D)$. The subsequent NN layer has $D$ inputs and outputs, so has cost of $cal(O)(D^(2)))$. Since it is shared across tokens, has complexity linear in $N$, so overall cost is $cal(O)(N D^(2))$. So depending upon the sizes of $N$ and $D$, either the transformer layer or the MLP can dominate the computational cost.

=== Positional encoding
See positional encoding folder.

== Natural language
First we have to convert words into a numerical representation suitable for NNs. Through a process called word embedding we can map words into a lower dimensional space where each word is represented as a dense vector of usually a few hundred dimensions.

=== Word embedding
Embedding process can be defined with matrix $upright(E)$ of size $D times K$ ($D$ is dimensionality of embedding space and $K$ is dimensionality of dictionary). For each one-hot encoded input $upright(x)_(n)$ we can calculate corresponding embedding vector:
$ upright(v)_(n) = upright(E) upright(x)_(n) $

In word2vec, a two layer NN is used to do learn this matrix. Build training set of samples which comprise of $M$ adjacent words from a text. Samples are considered independent, and error function is sum of the error for each sample. This has two main variants:
- Continuous bag of words guesses the missing middle word of a given sequence
- Skip-grams predicts the surrounding words of a given word

These models are viewed as self-supervised because labels come from the text itself by masking out the relevant parts of a sample.

Once the model is trained, the embedding matrix $upright(E)$ is the transpose of the second-layer weight matrix for the continuous bag of words approach and first layer for skip-grams.

The end result of this is that words that are semantically related are mapped to nearby positions in the embedding space.

The learned embedding space can have an even richer structure than just representing proximity, allowing for simple vector arithmetic for example:
$ upright(v)("Paris") - upright(v)("France") + upright(v)("Italy") tilde.eq upright(v)("Rome") $

Word embeddings are commonly used in pre-processing, can be regarded as the first layer of a deep NN.

=== Tokenisation
A fixed dictionary cannot cope with words not in the dictionary or misspelled words, also doesn't take into account punctuation or other types of sequences (like computer code). An alternative approach would be to work with characters instead of words, so dictionary comprises of characters. Downside to this approach is that semantic structure of the language is discarded.

We can combine the benefits of both methods with tokenisation, converting strings of words and punctuation into tokens, including common words, fragments of longer/less common words, and individual characters which can be combined into rarer words.
- This tokenisation system can also be applied to other modalities entirely such as images.

Byte pair encoding merges characters that often are adjacent then iteratively merges into longer strings.
- To ensure words aren't merged the second token cannot be a white space.
#linebreak()
=== Bag of words
Joint distribution $p(upright(x_(1)),...,x_(N))$ of an ordered sequence of vectors (such as words) is:
$ p(upright(x_(1)),...,upright(x)_(N)) = product^(N)_(n = 1)p(upright(x)_(n)) $
Maximum likelihood solution for this is derived by setting the probabilities to the fraction of times which the word appears in the training set.

The naive Bayes classifier assumes words are independent within each class $cal(C_(k))$ but with a different distribution for each class:
$ p(upright(x)_(1),...,upright(x)_(N)|cal(C)_(k)) = product^(N)_(n = 1) p(upright(x)_(n)|cal(C)_(k)) $

Given prior class probabilities $p(cal(C)_(k))$, the posterior class probabilities for a new sequence are: $ p(cal(C)_(k)|upright(x_(1)),...,upright(x)_(N)) prop p(cal(C)_(k)) product^(N)_(n = 1) p(upright(x)_(N)|cal(C)_(k)) $
- A small level of probability is assigned uniformly to avoid zeros.

=== Autoregressive models
Bag-of-words ignores word order, we can address this with an autoregressive approach.

WLOG we can decompose the distribution over the sequence of words into a product of conditional distributions:
$ p(upright(x)_(1),...,upright(x)_(N)) = product^(N)_(n = 1) p(upright(x)_(n)|upright(x_(1)),...,upright(x)_(n-1)) $
- Think of it in terms of $upright(x)_(n) | ...$ not the as that expression as the first term of the sequence

Can simplify this to just take $L$ previous words, with $L=2$
$
  p(upright(x)_(1),...,upright(x)_(N)) = p(upright(x_(1)))p(upright(x_(2)|x_(1)))product^(N)_(n = 3) p(upright(x)_(n)|upright(x)_(n - 1),upright(x)_(n - 2))
$

Models with $L=1$ are called bi-gram models, $L=3$ are called tri-gram, generalises to n-gram.

=== Recurrent neural networks
Techniques such as $n$-grams scale very poorly with sequence length because they store the full table of conditional distributions. We can scale much more efficiently with parametrised models based on NNs.

A word or group of words can have the same meaning as it shows up throughout the text, so if we can reuse that can share parameters, that would be really handy. To do so we can take inspiration from hiiden markov models, and introduce a hidden variable $upright(z)_(n)$ which is associated with each step $n$ in the sequence. The NN takes in as input both the current word $upright(x)_(n)$, and the current hidden state $upright(z)_(n - 1)$ and produces an output word $upright(y)_(n)$ as well as the next state $upright(z)_(n)$. We chain together copies of this network in which the weight values are shared across the copies, the result is a Recurrent Neural Network.

=== Backprop through time
For RNNs, during forward prop, the activation values are propagated all the way from the first input in the sequence through to all the output nodes in the sequence, error signals are then backpropagated along the same paths. This is called backpropagation through time.

RNNs are also susceptible to vanishing/exploding gradients, as well as limited long-range dependency. To deal with this we can use additional signal paths that bypass processing steps, allowing information to be remembered over a larger number of time steps. Common examples are Long short-term memory (LSTM) models, and gated recurrent unit (GRU) models. These are also limited, hard to parallelise, complex training, and more compute intensive.

== Transformer language models

