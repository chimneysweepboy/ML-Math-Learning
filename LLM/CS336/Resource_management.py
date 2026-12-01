import torch
from einops import einsum, reduce
x = torch.zeros(4)  # Vector

y = torch.zeros(4, 8)  # Matrix

# Can generalise dimension from here


# einops
x = torch.ones(3, 4)
y = torch.ones(4, 3)

# old way
z = x @ y

# with einops
z = einsum(x, y, "seq1 hidden, hidden seq2 -> seq1 seq2")

# More complex example

x = torch.ones(2, 3, 4)  # batch seq1 hidden
y = torch.ones(2, 3, 4)  # batch seq2 hidden

# old way
z = x @ y.transpose(-2, -1)  # batch seq1 seq2

# einops way
z = einsum(x, y, "batch seq1 hidden, batch seq2 hidden -> batch seq1 seq2")
# Dimensions that arent named in the output are summed over.

# Can use ... to represent broadcasting over any number of dimensions
z = einsum(x, y, "... seq1 hidden, ... seq2 hidden -> ... seq1 seq2")

# Einops reduce
x = torch.ones(2, 3, 4)
# old way
z = x.sum(dim=-1)
# einops way
z = reduce(x, "... hidden -> ...", "sum")

# Einops rearrange
x = torch.ones(3, 8)  # seq1 total_hidden


# Linear model
B = 1024
D = 256
K = 64

x = torch.ones(B, D)
w = torch.randn(D, K)

y = x @ w

# we have one multiplication and one addition per (i,j,k) triple so
actual_num_flops = 2 * B * D * K

B = 1024
D = 256

x = torch.ones(B, D)
w1 = torch.randn(D, D)
w2 = torch.randn(D, D)

# Forward pass
h1 = einsum(x, w1, "batch in, in out -> batch out")
h2 = einsum(h1, w2, "batch in, in out -> batch out")
loss = (h2.mean() - 0)**2

h1.retain_grad()
h2.retain_grad()

loss.backward()
