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

=== Multi-head attention
There might be multiple patterns of attention that are relevant at the same time, so to avoid averaging over these effects we can use multiple attention heads in parallel. This will consist of identically structured copied of the single head with independent parameters.
