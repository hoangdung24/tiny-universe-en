---
title: "Tiny Transformer: Build a Transformer from Scratch"
description: "Hand-build a full Transformer from the ground up in PyTorch: attention, multi-head attention, encoder-decoder, positional encoding, and training."
---

## Introduction

Natural language processing differs from image processing in clear ways. NLP tasks are also special in their own right. For a long time, RNN (recurrent neural network) and LSTM (long short-term memory) models held the mainstream position in NLP. This was the opposite of CNN (convolutional neural network), which dominates CV. RNN and LSTM are built for sequence modeling. They beat CNN by a wide margin on NLP tasks, because those tasks mostly take sequences as input. But RNN and LSTM have drawbacks that are hard to ignore, even though they fit sequence modeling tasks well:

1. RNN computes one step at a time in a single direction. A sequence must be fed in order and computed serially. This limits the parallel power of the computer and makes the time cost too high.

2. RNN struggles to capture long-term dependencies. For very long sequences, RNN cannot capture relations between distant inputs. LSTM improves this somewhat through gate mechanisms, but RNN still captures long-term dependencies poorly.

To solve these two problems, Vaswani and others published the paper "Attention Is All You Need" in 2017. They dropped the traditional CNN and RNN architectures. They proposed a new model based entirely on the attention mechanism: the Transformer. It solved both problems, reached state-of-the-art results on many tasks at a lower time cost, and gave NLP tasks a new direction. From then on, the attention mechanism became a mainstream architecture for NLP. On top of the Transformer, many classic pretrain-finetune models appeared, such as Bert, GPT, and T5. ChatGPT also stands on the shoulders of the Transformer. It added the RLHF mechanism and trained a huge number of parameters. This led NLP into a new era of large models. But whether the model is Bert from the pretrain-finetune paradigm, or ChatGPT and LLaMA from the large model era, the Transformer is the solid base under all of them.

This article starts from that paper and combines it with a concrete Transformer code implementation. It explains, bottom-up, how to build a Transformer model with Pytorch.

The reference paper for this article is: [Attention Is All You Need](https://arxiv.org/pdf/1706.03762.pdf)

The code repositories that this article refers to include: [NanoGPT](https://github.com/karpathy/nanoGPT), [ChineseNMT](https://github.com/hemingkx/ChineseNMT), [transformer-translator-pytorch](https://github.com/devjwsong/transformer-translator-pytorch)

## 1. Attention Mechanism

Attention, that is the Attention mechanism, is one of the cores of the Transformer. Below, we introduce the Attention mechanism used in the Transformer from four angles: what Attention is, self-attention, Causal Attention, and Multi-Head Attention. We also build the Multi-Head Attention layer of the Transformer by hand.

### 1.1 What Is Attention

The Attention mechanism first came from the computer vision field. Its core idea is this: when we look at an image, we often do not need to see every detail. We only need to focus on the key parts. In NLP, we can also focus our attention on one or a few tokens. This gives more efficient and higher quality computation.

The Attention mechanism has three core variables: **Query**, **Key**, and **Value**.
We can use an example to understand what each variable means.
Suppose we have a news report and we want to find its date. Our Query can be a vector like "time" or "date"
(to make this easier to follow, we use text here, but in reality it is a dense vector).
Key and Value are the whole text. By operating on Query and Key, we get a weight.
This weight reflects the relative amount of attention to place on each token of the text, starting from the Query.
By operating on the weight and Value, the final result is the attention result over the whole text, computed from the Query.

More precisely, the Attention mechanism works by computing the relevance between **Query** and **Key**. It uses this relevance to weight the value and sum it. In this way it fits the relation between each word and the other words in the sequence.

### 1.2 Understanding the Attention Mechanism in Depth

We just said that the attention mechanism has three core variables: the query Query, the key Key, and the value Value.
Next we use a dictionary as an example. We derive the attention formula step by step, to help the reader understand the attention mechanism in depth.
First, we have a dictionary like this:

```json
{
    "apple":10,
    "banana":5,
    "chair":2
}
```

Here the dictionary key is the Key in the attention mechanism, and the dictionary value is the Value.
A dictionary supports exact string matching. For example, if the value we want to look up, that is the query Query, is "apple",
then we can match the Query against the Key directly to get the matching Value.

But what if the Query we want to match is a concept that contains several Keys?
For example, we want to look up "fruit". Then we should match both apple and banana, but not chair.
So we usually choose to combine the Values of the matching Keys to get the final Value.

For example, when our Query is "fruit", we can assign the following weights to the three Keys:

```json
{
    "apple":0.6,
    "banana":0.4,
    "chair":0
}
```

Then the value we finally look up should be:

$$value = 0.6 * 10 + 0.4 * 5 + 0 * 2 = 8$$

The different weights we give to different Keys are what we call attention scores. They say how much attention we should give each Key, in order to look up the Query.
But how do we compute the matching attention score for each Query?
Intuitively, we can say that the higher the relevance between Key and Query, the larger the attention weight it should get.
But how can we find a reasonable method that computes the correct attention scores?

In the first chapter, we mentioned the idea of word vectors. With proper training and fitting, word vectors can represent semantic meaning. So words with similar meaning sit closer in vector space, and words with different meaning sit farther apart.
We often use Euclidean distance to measure the similarity of word vectors, but we can also measure it with the dot product:

$$v·w = \sum_{i}v_iw_i$$

By the definition of word vectors, two words with similar meaning should have a dot product greater than 0. Two words with different meaning should have a dot product less than 0.

So we can use the dot product to compute the similarity between words. Suppose our Query is "fruit" and its word vector is $q$.
The word vector of our Key is $k = [v_{apple} v_{banana} v_{chair}]$.
Then we can compute the similarity between the Query and each key:

$$x = qK^T$$

Here K is the matrix formed by stacking the word vectors of all Keys.
By the definition of matrix multiplication, x is the dot product of q with each k value.
Now x reflects the similarity between the Query and each Key. We then pass it through a Softmax layer to turn it into weights that sum to 1:

$$softmax(x)_i = \frac{e^{x_i}}{\sum_{j}e^{x_j}}$$

In this way, the resulting vector reflects the similarity between the Query and each Key, and the weights sum to 1. These are our attention scores.
Finally, we multiply the attention scores with the value vectors. From this process, we get the basic formula of attention computation:

$$attention(Q,K,V) = softmax(qK^T)v$$

But at this point the value is still a scalar, and we only queried one Query this time. We can turn the value into a vector of dimension $d_v$. At the same time we query several Queries at once. We stack the word vectors of these Queries into a matrix Q. This gives the formula:

$$attention(Q,K,V) = softmax(QK^T)V$$

We are now one step away from the standard attention formula.
In the formula above, if the dimension $d_k$ of Q and K is large,
softmax is easily affected when it scales. The differences between values become large, and this hurts gradient stability.
So we scale the product of Q and K:

$$attention(Q,K,V) = softmax(\frac{QK^T}{\sqrt{d_k}})V$$

This is the core computation formula of the attention mechanism.

### 1.3 Implementing Attention

Based on the above, we can implement the attention mechanism in Pytorch very simply:

```python
'''Attention computation function'''
from torch.nn import functional as F

def attention(q, k, v):
    # Here we assume the dimensions of q, k, v are all (B, T, n_embed), which are batch_size, sequence length, and hidden dimension
    # Compute QK^T / sqrt(d_k), dimension is (B, T, n_embed) x (B, n_embed, T) -> (B, T, T)
    att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
    # Compute softmax, dimension is (B, T, T)
    att = F.softmax(att, dim=-1)
    # V * Score, dimension is (B, T, T) x (B, T, n_embed) -> (B, T, n_embed)
    y = att @ v 
    return y
```

### 1.4 Self-Attention

From the analysis above, we can see that the Attention mechanism computes similarity between the elements of two sequences one by one. It finds the relevance of each element of one sequence to each element of another sequence. Then it weights by that relevance, that is, it assigns attention.
These two sequences are the source of Q, K, and V in our computation.

But in real applications, we often only need to compute the attention result between Query and Key. There is rarely an extra value Value.
In other words, we only need to fit two text sequences.
In the classic Attention mechanism, Q usually comes from one sequence, and K and V come from another sequence. All are computed through parameter matrices, so the relation between the two sequences can be fitted.
For example, in the Decoder structure of the Transformer, Q comes from the Decoder input, and K and V come from the Encoder output. This fits the relation between encoding information and history information, so the model can combine both for future prediction.

But in the Encoder structure of the Transformer, a variant of the Attention mechanism is used: self-attention.
Self-attention computes the attention distribution of each element in the sequence over the other elements.
That is, Q, K, and V all come from the same input, computed through different parameter matrices.
In the Encoder, Q, K, and V are the products of the input with the parameter matrices $W_q$, $W_k$, $W_v$. This fits the relation of each token in the input sentence to all other tokens.

Through the self-attention mechanism, we can find how each token in a text relates to all other tokens, and model the dependencies in the text.
In code, the self-attention mechanism is implemented by passing the same input to Q, K, and V:

```python
# attn is an attention computation layer
self.attn(x, x, x)
```

The code above is part of the Encoder layer implementation. self.attn is the attention layer. The three arguments passed in are all $x$, which are the computation inputs of $Q$, $K$, $V$. So $Q$, $K$, $V$ all come from the same input, and self-attention fitting is achieved.

### 1.5 Causal Self Attention

Causal self-attention, also called masked self-attention, is a self-attention mechanism that uses an attention mask.
The mask hides tokens at certain positions. During learning, the model ignores the masked tokens.

The core reason to use an attention mask is to let the model predict only from history information, and never see future information.
Transformer models with the attention mechanism also learn through a language model task similar to n-gram.
That is, for a text sequence, the model keeps predicting the next token from the previous tokens, until it completes the whole text sequence.

For example, if the text sequence to learn is 【BOS】I like you【EOS】, the model predicts and learns in this order:

    Step 1: input 【BOS】, output I
    Step 2: input 【BOS】I, output like
    Step 3: input 【BOS】I like, output you
    Step 4: input 【BOS】I like you, output 【EOS】

In theory, as long as there is enough training data, the model can learn to model any text sequence through this process. That is, it can complete any text.

But we can see that this process is serial. Step 2 requires Step 1 to finish first, and so on until the whole sequence is complete.
We said at the start that one core advantage of the Transformer over RNN is parallel computation and higher efficiency.
If the model must run this process serially for every training sample, then it clearly does not compute in parallel, and efficiency is low.

To solve this problem, the Transformer proposed masked self-attention. Masked self-attention generates a mask to hide future information.
For example, our text sequence to learn is still 【BOS】I like you【EOS】, and the attention mask we use is【MASK】. Then the model input is:

    <BOS> 【MASK】【MASK】【MASK】【MASK】
    <BOS>    I   【MASK】 【MASK】【MASK】
    <BOS>    I     like  【MASK】【MASK】
    <BOS>    I     like    you  【MASK】
    <BoS>    I     like    you   </EOS>

In each input row, the model still sees only the previous tokens and predicts the next token. But note that the input above is no longer serial.
All rows can be fed into the model in parallel. The model only needs each sample to predict the next token from the unmasked tokens. This gives a parallel language model.

If we look at the mask above, we can see that it is an upper triangular matrix of the same length as the text sequence.
We can simply create an upper triangular matrix of the same length as the input as the attention mask, and use the mask to hide the input.
That is, when the input dimension is (batch_size, seq_len, hidden_size), our Mask matrix dimension is usually (1, seq_len, seq_len) (broadcasting handles the different samples in one batch).

In the real implementation, we generate the Mask matrix with this code:

```python
# Here we use register_buffer to register a bias attribute
# bias is an upper triangular matrix, dimension is 1 x block_size x block_size, block_size is the maximum sequence length
self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size))
                                        .view(1, config.block_size, config.block_size))
```

### 1.6 Multi-Head Attention

The Attention mechanism can run in parallel and fit long-term dependencies. But one attention computation can only fit one relation. A single Attention mechanism can hardly fit all the relations in a sentence sequence. So the Transformer uses Multi-Head attention. It runs several attention computations on the same data at once. Each attention computation fits a different relation. It concatenates the several results as the final output. This fits language information more fully and deeply.

<div align=center><img src="/images/tinytransformer/figures/transformer_multi-head-attention.webp" alt="Multi-head attention: several attention computations run in parallel on the same input, then their results are concatenated" style="zoom:50%;" width="394" height="472" /></div>

In the original paper, the authors also confirmed by experiment that each different attention head in the multi-head computation fits different information in the sentence, as shown below:

<div align=center><img src="/images/tinytransformer/figures/transformer_multi-head-visual.webp" alt="Two attention heads run self-attention on the same sentence and fit different relations" style="zoom:50%;" width="586" height="597" />	</div>

The upper and lower parts are the results of two attention heads doing self-attention on the same sentence sequence. You can see that different attention heads fit different levels of related information. By computing with several attention heads at once, the model fits sentence relations more fully.

The overall computation flow of Multi-Head attention is as follows:

<div align=center><img src="/images/tinytransformer/figures/transformer_multi-head-attention-compute.webp" alt="Multi-head attention computation flow: parallel self-attention groups, concatenation, then a linear layer" style="zoom:50%;" width="1283" height="792" /></div>

The so-called multi-head attention mechanism is really just running several groups of self-attention on the original input sequence. Then it concatenates the self-attention results from each group. Then it passes them through a linear layer to get the final output. In formula form:

$$
\mathrm{MultiHead}(Q, K, V) = \mathrm{Concat}(\mathrm{head_1}, ...,
\mathrm{head_h})W^O    \\
    \text{where}~\mathrm{head_i} = \mathrm{Attention}(QW^Q_i, KW^K_i, VW^V_i)
$$

Its most direct code implementation is not complex. For n heads there are n groups of 3 parameter matrices. Each group does the same attention computation. Because the parameter matrices differ, backpropagation produces different attention results. Then the n results are concatenated and output.

But that implementation has high complexity. We can implement the parallel multi-head computation neatly through matrix operations. The core idea is to use three combined matrices instead of the n parameter matrix groups. Here we build a MultiHeadAttention layer by hand (note that we added a Mask matrix and Dropout):

```python
import torch.nn as nn
import torch

'''Multi-head attention computation module'''
class MultiHeadAttention(nn.Module):

    def __init__(self, config, is_causal=False):
        # Constructor
        # config: configuration object
        super().__init__()
        # The hidden dimension must be an integer multiple of the head count, because later we split the input into a head count of matrices
        assert config.n_embd % config.n_head == 0
        # Wq, Wk, Wv parameter matrices, each of size n_embd x n_embd
        # Here three combined matrices replace the combination of n parameter matrices. The logic is that matrix inner products then concatenation equals concatenated matrices then inner product. Readers who are unsure can simulate this themselves; each linear layer is equivalent to a concatenation of n parameter matrices
        self.c_attns = nn.ModuleList([nn.Linear(config.n_embd, config.n_embd, bias=config.bias) for _ in range(3)])
        # Output linear layer, dimension is n_embd x n_embd
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        # Attention dropout
        self.attn_dropout = nn.Dropout(config.dropout)
        # Dropout for the residual connection
        self.resid_dropout = nn.Dropout(config.dropout)
        # Head count
        self.n_head = config.n_head
        # Hidden dimension
        self.n_embd = config.n_embd
        # Dropout probability
        self.dropout = config.dropout
        # Whether this is a Decoder Causal LM
        self.is_causal = is_causal
        # Check whether to use Flash Attention. Pytorch 2.0 supports it. We check whether torch.nn.functional.scaled_dot_product_attention exists
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention')
        
        # If we do not use Flash Attention, print a warning
        if not self.flash:
            print("WARNING: using slow attention. Flash Attention requires PyTorch >= 2.0")
            # If we implement MHSA ourselves, we need a causal mask to make sure attention can only act on the left side of the input sequence
            # Here we use register_buffer to register a bias attribute
            # bias is an upper triangular matrix, dimension is 1 x 1 x block_size x block_size, block_size is the maximum sequence length
            self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size))
                                        .view(1, 1, config.block_size, config.block_size))

    def forward(self, query, key, value):
        # Inputs are query, key, value, dimension is (B, T, n_embed)
        # print("query",query.size())
        B, T, C = query.size() # batch size, sequence length, embedding dimensionality (n_embd)
        # Compute Q, K, V. The input passes through the parameter matrix layers, dimension is (B, T, n_embed) x (n_embed, n_embed) -> (B, T, n_embed)
        q, k, v  = [self.c_attns[i](x) for i, x in zip(range(3), (query, key, value))]
        # Split Q, K, V into heads, dimension becomes (B, T, n_head, C // n_head), then swap dimensions to (B, n_head, T, C // n_head), because in attention computation we take the last two dimensions as input
        # Why reshape to B*T*n_head*C//n_head first and then swap dimensions 1 and 2, instead of reshaping directly for attention input? Because view flattens the whole input and then rebuilds it as required. Only the operation above achieves the goal of taking out the part for each head
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)

        # Attention computation 
        if self.flash:
            # Use Flash Attention directly
            y = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=self.dropout if self.training else 0, is_causal=self.is_causal)
        else:
            # Implement attention computation by hand
            # Compute QK^T / sqrt(d_k), dimension is (B, nh, T, hs) x (B, nh, hs, T) -> (B, nh, T, T)
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
            # If this is a Decoder Causal LM, we need to mask out the upper right elements
            if self.is_causal:
                # Here we slice to the sequence length, because some sequences may be shorter than block_size
                att = att.masked_fill(self.bias[:,:,:T,:T] == 0, float('-inf'))
            # Compute softmax, dimension is (B, nh, T, T)
            att = F.softmax(att, dim=-1)
            # Attention Dropout
            att = self.attn_dropout(att)
            # V * Score, dimension is (B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)
            y = att @ v 
        # Concatenate the multi-head results. First swap dimensions to (B, T, n_head, C // n_head), then concatenate into (B, T, n_head * C // n_head)
        # The contiguous function allocates a new block of memory, because Pytorch raises an error when transpose is followed by view. view works directly on the underlying storage, but transpose does not change the underlying storage, so extra storage is needed
        y = y.transpose(1, 2).contiguous().view(B, T, C)

        # Pass through the output layer, dimension is (B, T, C), then through the linear layer and residual connection
        y = self.resid_dropout(self.c_proj(y))
        return y
```

## 2. Encoder-Decoder

### 2.1 Seq2Seq Model

Seq2Seq, that is sequence to sequence, is a classic NLP task. More precisely, the model takes a natural language sequence as input $input = (x_1, x_2, x_3...x_n)$ and outputs a natural language sequence that may have a different length $output = (y_1, y_2, y_3...y_m)$. In fact, Seq2Seq is the most classic NLP task. Almost all NLP tasks can be seen as Seq2Seq tasks. For example, a text classification task can be seen as outputting a target sequence of length 1 (that is $m$ = 1 in the formula above). A part-of-speech tagging task can be seen as outputting a target sequence of the same length as the input sequence (that is $m$ = $n$ in the formula above).

Machine translation is a classic Seq2Seq task. For example, our input may be "今天天气真好" (the weather is really nice today) and the output is "Today is a good day.".

The Transformer is a classic Seq2Seq model. That is, the model takes a text sequence as input and outputs another text sequence. The overall model structure of the Transformer is shown below:

<div align=center><img src="/images/tinytransformer/figures/transformer_architecture.webp" alt="Transformer architecture: an Encoder on the left and a Decoder on the right, with a final linear and Softmax layer" style="zoom:50%;" width="636" height="847" /></div>

As shown, the Transformer consists of one Encoder, one Decoder, plus a Softmax classifier and two encoding layers. In the figure, the left box is the Encoder and the right box is the Decoder.

As a Seq2Seq model, during training the Transformer training data is a set of sentence pairs. The exact subtask can be machine translation, reading comprehension, machine dialogue, and so on. Here we use German to English machine translation as an example. During training, each sentence pair is split into input data and output data. The input data enters the Encoder from the left through the encoding layer, and the output data enters the Decoder from the right through the encoding layer. The main task of the Encoder is to encode the input data and pass it to the Decoder. The Decoder then computes from the history information of the output data and the Encoder output. The result passes through a linear layer and a Softmax classifier to output the probability of the predicted result. The overall logic is shown below:

<div align=center><img src="/images/tinytransformer/figures/transformer_datalink.webp" alt="Transformer training data flow: input data enters the Encoder, output data enters the Decoder, then a linear layer and Softmax produce the predicted probabilities" style="zoom:50%;" width="1377" height="762" /></div>

### 2.2 Fully Connected Network (FNN)

As shown, each Encoder block contains a multi-head self-attention layer plus a fully connected layer. In the Transformer, a fully connected network usually has two linear layers, with a ReLU function between them as the activation function. Here we implement an FNN layer:

```python
'''Fully connected module'''
class MLP(nn.Module):

    def __init__(self, config):
        super().__init__()
        # The Transformer fully connected module has two linear layers, with a RELU activation function in between
        # Here we set the hidden dimension to four times the output layer, but other dimensions also work
        self.c_fc    = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.relu    = nn.ReLU()
        self.c_proj  = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.relu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x
```

### 2.3 Layer Norm

Layer normalization, that is Layer Norm, is a classic normalization operation in deep learning. There are usually two mainstream normalizations for neural networks: batch normalization (Batch Norm) and layer normalization (Layer Norm).

The core purpose of normalization is to make the value range or distribution of the inputs to different layers more consistent. In a deep neural network, the input of each layer is the output of the previous layer. So after many layers, for the higher layers, parameter changes in all earlier neural layers cause large changes in their input distribution. That is, as the neural network parameters update, the output distribution of each layer differs, and the difference grows with network depth. But the conditional distribution to predict stays the same. This causes prediction error.

So deep neural networks often need normalization, to normalize the input of each layer into a standard normal distribution. Batch normalization normalizes over one mini-batch. This is equivalent to taking a part of the samples of a batch and first computing the sample mean:

$$\mu_j = \frac{1}{m}\sum^{m}_{i=1}Z_j^{i}$$

Here $Z_j^{i}$ is the value of sample i on dimension j, and m is the size of the mini-batch.

Then we compute the sample variance:

$$\sigma^2 = \frac{1}{m}\sum^{m}_{i=1}(Z_j^i - \mu_j)^2$$

Finally, we subtract the mean from each sample value and divide by the standard deviation, to turn the distribution of the samples in this mini-batch into a standard normal distribution:

$$\widetilde{Z_j} = \frac{Z_j - \mu_j}{\sqrt{\sigma^2 + \epsilon}}$$

We add the very small value $\epsilon$ here to avoid a zero denominator.

But batch normalization has some drawbacks, for example:

- When GPU memory is limited and the mini-batch is small, the sample mean and variance taken by Batch Norm cannot reflect the global statistical distribution. This makes the result worse.
- For RNN unrolled over the time dimension, the same distribution differs across sentences with high probability, so Batch Norm normalization loses meaning.
- During training, Batch Norm must save the statistics (mean and variance) of every step. During testing, because sentences have variable length, the test set may contain sentences longer than the training set. So for later-position steps there are no training statistics to use.
- With Batch Norm, every step must save and compute batch statistics. This costs both time and effort.

So layer normalization (Layer Norm) appeared. It is more common and more effective in deep neural networks. Batch Norm computes the mean and variance over all samples in each layer, while Layer Norm computes the mean and variance over all layers for each sample. This makes the distribution of each sample stable. The normalization method of Layer Norm is really the same as Batch Norm; only the dimension over which statistics are computed differs.

Layer Norm is an important part of the Transformer. The model applies Layer Norm before the computation of every network layer. Note that in the original paper figure, the attention computation and fully connected computation come first and Layer Norm comes after. This is also called Post Norm. But when actually implementing the Transformer model, the authors placed Layer Norm before the attention computation and the fully connected computation. This normalizes the input into the same range and reduces training fluctuation. It is called Pre Norm. Currently, Pre Norm is the more common strategy.

Because the built-in Layer Norm layer in Pytorch must have a bias, we build a Layer Norm layer by hand here:

```python
'''Layer normalization module'''

class LayerNorm(nn.Module):
    # Adds a bias on top of Pytorch's LayerNorm, because Pytorch's LayerNorm does not support a bias of None

    def __init__(self, ndim, bias):
        super().__init__()
        # Initialize parameters and bias
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, input):
        # Call Pytorch's LayerNorm directly
        return F.layer_norm(input, self.weight.shape, self.weight, self.bias, 1e-5)
```

### 2.4 Residual Connection

Because the Transformer model structure is complex and deep, the Transformer uses the residual connection idea to connect every sublayer, to avoid model degradation. With a residual connection, the input of the next layer is not only the output of the previous layer but also the input of the previous layer. A residual connection lets the lowest-level information pass directly to the highest layer, so high layers focus on learning the residual.

For example, in the Encoder, in the first sublayer, the input enters the multi-head self-attention layer and also passes directly to the output of that layer. Then the output of that layer is added to the original input, and then normalized. The second sublayer works the same way. That is:

$$
\rm x = x + MultiHeadSelfAttention(LayerNorm(x))
\rm output = x + FNN(LayerNorm(x))
$$

In our code implementation, we add the original value in the forward computation of the Encoder Layer to achieve the residual connection:

```python
def forward(self, x):
    # Here we add x to achieve the residual connection
    x = self.ln_1(x)
    # The Encoder uses Self Attention, so Q, K, V are all x
    x = x + self.attn(x, x, x)
    x = x + self.mlp(self.ln_2(x))
    return x
```

In the code above, self.ln_1 and self.ln_2 are both LayerNorm layers, self.attn is the attention layer, and self.mlp is the fully connected layer.

### 2.5 Encoder

After implementing the components above, we can build the Encoder of the Transformer. The Encoder consists of N Encoder Layers, and every Encoder Layer contains an attention layer and a fully connected layer. So we can first implement an Encoder Layer:

```python
'''Encoder Layer'''
class EncoderLayer(nn.Module):

    def __init__(self, config):
        super().__init__()
        # One Layer has two LayerNorms, one before Attention and one before MLP
        self.ln_1 = LayerNorm(config.n_embd, bias=config.bias)
        # The Encoder does not need a mask, so we pass is_causal=False
        self.attn = MultiHeadAttention(config, is_causal=False)
        self.ln_2 = LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

    def forward(self, x):
        # Adding x in front here achieves the residual connection
        x = self.ln_1(x)
        # The Encoder uses Self Attention, so Q, K, V are all x
        # print("x",x.size())
        x = x + self.attn(x, x, x)
        x = x + self.mlp(self.ln_2(x))
        return x
```

Then we build an Encoder from N Encoder Layers, and we add a Layer Norm at the end for normalization:

```python
'''Encoder'''
class Encoder(nn.Module):

    def __init__(self, config):
        super(Encoder, self).__init__() 
        # One Encoder consists of N Encoder Layers
        self.layers = nn.ModuleList([EncoderLayer(config) for _ in range(config.n_layer)])
        self.norm = LayerNorm(config.n_embd, bias=config.bias)

    def forward(self, x):
        "Pass through N Encoder Layers in turn"
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)
```

### 2.6 Decoder

Similarly, we can first build a Decoder Layer and then assemble N Decoder Layers into a Decoder. But unlike the Encoder, the Decoder consists of two attention layers and one fully connected layer. The first attention layer is a masked self-attention layer. It uses masked attention computation to make sure each token can only use attention scores from tokens before it. The second attention layer is a multi-head attention layer. It uses the output of the first attention layer as query, and the Encoder output as key and value, to compute attention scores. Finally, it passes through the fully connected layer:

```python
'''Decoder Layer'''
class DecoderLayer(nn.Module):

    def __init__(self, config):
        super().__init__()
        # One Layer has three LayerNorms, one before Mask Attention, one before Self Attention, and one before MLP
        self.ln_1 = LayerNorm(config.n_embd, bias=config.bias)
        # The first part of the Decoder is Mask Attention, so we pass is_causal=True
        self.m_attn = MultiHeadAttention(config, is_causal=True)
        self.ln_2 = LayerNorm(config.n_embd, bias=config.bias)
        # The second part of the Decoder is an Attention similar to the Encoder, so we pass is_causal=False
        self.attn = MultiHeadAttention(config, is_causal=False)
        self.ln_3 = LayerNorm(config.n_embd, bias=config.bias)
        # The third part is the MLP
        self.mlp = MLP(config)

    def forward(self, x, enc_out):
        # Adding x in front here achieves the residual connection
        x = self.ln_1(x)
        # The first part is a Mask Self Attention, Q, K, V are all x
        x = x + self.m_attn(x, x, x)
        x = self.ln_2(x)
        # The second part is an Attention similar to the Encoder: Q is x, K and V are the Encoder output
        x = x + self.attn(x, enc_out, enc_out)
        x = self.ln_3(x)
        x = x + self.mlp(x)
        return x
```

## 3. Building the Complete Transformer

### 3.1 Embedding


As we said in the first chapter, in NLP tasks we often need to turn a natural language input into a vector that a machine can process. In deep learning, the component that does this is the Embedding layer.

The Embedding layer is really a lookup table of embedding vectors for a fixed-size vocabulary. That is, before the input enters the neural network, we usually pass the natural language input through a tokenizer. The tokenizer splits the input into tokens and turns them into fixed indices. For example, if we set the vocabulary size to 4 and the input is "我喜欢你" (I like you), the tokenizer can turn the input into:

    input: 我
    output: 0

    input: 喜欢
    output: 1

    input：你
    output: 2

Of course, in practice the tokenizer works in a more complex way. For example, there are several ways to split, such as into words, into subwords, or into characters. The vocabulary size is usually tens of thousands to hundreds of thousands. We will not go into the details of the tokenizer here. Later we will explain in detail how a large model tokenizer runs and is trained.

So the input of the Embedding layer is usually a matrix of shape (batch_size, seq_len, 1). The first dimension is the number of items in one batch, the second is the length of the natural language sequence, and the third is the index value that the tokenizer produced for the token. For example, for the input above, the Embedding layer input would be:

    [[0,1,2]]

Its batch_size is 1, seq_len is 3, and the produced indices are as above.

Inside, the Embedding is a trainable weight matrix of size (Vocab_size, embedding_dim). Each value in the vocabulary corresponds to a row, a vector of dimension embedding_dim. An input value maps to that word vector, and then the vectors are concatenated into a matrix output of (batch_size, seq_len, embedding_dim).

This implementation is not complex. We can use the Embedding layer in torch directly:

```python
self.tok_embeddings = nn.Embedding(args.vocab_size, args.dim)
```

### 3.2 Position Encoding

The Attention mechanism gives good parallel computation. But at the same time, its attention computation also loses the relative positions in the sequence. In RNN and LSTM, the input sequence is processed recursively in the order of the sentence. So the order of the input sequence provides extremely important information, which matches the nature of natural language well.

But from our analysis of the Attention mechanism above, we can see that in the attention computation, for each token in the sequence, all other positions are equal to it. That is, "我喜欢你" (I like you) and "你喜欢我" (you like me) are completely identical to the Attention mechanism. This is clearly a huge problem with the Attention mechanism. So to use sequence order information and keep the relative position information in the sequence, the Transformer uses a position encoding mechanism. This mechanism was also used by many models later.

Position encoding encodes each token by its relative position in the sequence, and then adds the position encoding to the word vector encoding. There are many ways to do position encoding. The Transformer uses sine and cosine functions (absolute position encoding, Sinusoidal). The encoding is:

$$
PE(pos, 2i) = sin(pos/10000^{2i/d_{model}})\\
PE(pos, 2i+1) = cos(pos/10000^{2i/d_{model}})
$$

In the formula above, pos is the position of the token in the sentence. 2i and 2i+1 indicate whether the token is at an odd or even position. From the formula, we can see that the Transformer encodes tokens at odd positions and even positions with different functions.

Let us use a simple example to explain the position encoding computation. Suppose the input is a sentence of length 4, "I like to code". We get the word vector matrix $\rm x$ below, where each row is a word vector. $\rm x_0=[0.1,0.2,0.3,0.4]$ corresponds to the word vector of "I", and its pos is 0. And so on: the second row is the word vector of "like", and its pos is 1:
$$
\rm x = \begin{bmatrix} 0.1 & 0.2 & 0.3 & 0.4 \\ 0.2 & 0.3 & 0.4 & 0.5 \\ 0.3 & 0.4 & 0.5 & 0.6 \\ 0.4 & 0.5 & 0.6 & 0.7 \end{bmatrix}
$$
Then the word vectors after position encoding are:
$$
\rm x_{PE} = \begin{bmatrix} 0.1 & 0.2 & 0.3 & 0.4 \\ 0.2 & 0.3 & 0.4 & 0.5 \\ 0.3 & 0.4 & 0.5 & 0.6 \\ 0.4 & 0.5 & 0.6 & 0.7 \end{bmatrix} + \begin{bmatrix} \sin(\frac{0}{10000^0}) & \cos(\frac{0}{10000^0}) & \sin(\frac{0}{10000^{2/4}}) & \cos(\frac{0}{10000^{2/4}}) \\ \sin(\frac{1}{10000^0}) & \cos(\frac{1}{10000^0}) & \sin(\frac{1}{10000^{2/4}}) & \cos(\frac{1}{10000^{2/4}}) \\ \sin(\frac{2}{10000^0}) & \cos(\frac{2}{10000^0}) & \sin(\frac{2}{10000^{2/4}}) & \cos(\frac{2}{10000^{2/4}}) \\ \sin(\frac{3}{10000^0}) & \cos(\frac{3}{10000^0}) & \sin(\frac{3}{10000^{2/4}}) & \cos(\frac{3}{10000^{2/4}}) \end{bmatrix} = \begin{bmatrix} 0.1 & 1.2 & 0.3 & 1.4 \\ 1.041 & 0.84 & 0.41 & 1.49 \\ 1.209 & -0.016 & 0.52 & 1.59 \\ 0.541 & -0.489 & 0.895 & 1.655 \end{bmatrix}
$$
We can use the code below to get the position encoding of the example above:
```python
import numpy as np
import matplotlib.pyplot as plt
def PositionEncoding(seq_len, d_model, n=10000):
    P = np.zeros((seq_len, d_model))
    for k in range(seq_len):
        for i in np.arange(int(d_model/2)):
            denominator = np.power(n, 2*i/d_model)
            P[k, 2*i] = np.sin(k/denominator)
            P[k, 2*i+1] = np.cos(k/denominator)
    return P

P = PositionEncoding(seq_len=4, d_model=4, n=100)
print(P)
```
```python
[[ 0.          1.          0.          1.        ]
 [ 0.84147098  0.54030231  0.09983342  0.99500417]
 [ 0.90929743 -0.41614684  0.19866933  0.98006658]
 [ 0.14112001 -0.9899925   0.29552021  0.95533649]]
```
This kind of position encoding has two main benefits:

1. It lets PE handle sentences longer than any sentence in the training set. Suppose the longest sentence in the training set has 20 words, and suddenly a sentence of length 21 arrives. The formula method can compute the Embedding for position 21.
2. It lets the model compute relative positions easily. For a fixed distance k, PE(pos+k) can be computed from PE(pos). This is because Sin(A+B) = Sin(A)Cos(B) + Cos(A)Sin(B), and Cos(A+B) = Cos(A)Cos(B) - Sin(A)Sin(B).

We can also prove the advantage of this encoding method through rigorous mathematical derivation. The original Transformer Embedding can be written as:

$$\begin{equation}f(\cdots,\boldsymbol{x}_m,\cdots,\boldsymbol{x}_n,\cdots)=f(\cdots,\boldsymbol{x}_n,\cdots,\boldsymbol{x}_m,\cdots)\end{equation}
$$

Clearly, such a function has no asymmetry. That is, it cannot represent relative position information. We want an encoding method like this:

$$\begin{equation}\tilde{f}(\cdots,\boldsymbol{x}_m,\cdots,\boldsymbol{x}_n,\cdots)=f(\cdots,\boldsymbol{x}_m + \boldsymbol{p}_m,\cdots,\boldsymbol{x}_n + \boldsymbol{p}_n,\cdots)\end{equation}
$$

The added $p_m$ and $p_n$ here are the position encodings. Next we expand $f(...,x_m+p_m,...,x_n+p_n)$ with a Taylor series at the two positions m and n:

$$\begin{equation}\tilde{f}\approx f + \boldsymbol{p}_m^{\top} \frac{\partial f}{\partial \boldsymbol{x}_m} + \boldsymbol{p}_n^{\top} \frac{\partial f}{\partial \boldsymbol{x}_n} + \frac{1}{2}\boldsymbol{p}_m^{\top} \frac{\partial^2 f}{\partial \boldsymbol{x}_m^2}\boldsymbol{p}_m + \frac{1}{2}\boldsymbol{p}_n^{\top} \frac{\partial^2 f}{\partial \boldsymbol{x}_n^2}\boldsymbol{p}_n + \underbrace{\boldsymbol{p}_m^{\top} \frac{\partial^2 f}{\partial \boldsymbol{x}_m \partial \boldsymbol{x}_n}\boldsymbol{p}_n}_{\boldsymbol{p}_m^{\top} \boldsymbol{\mathcal{H}} \boldsymbol{p}_n}\end{equation}$$

We can see that term 1 does not depend on position, and terms 2 to 5 depend on only a single position. Term 6 (with f differentiated for m and n separately) depends on two positions. So we want term 6 ($p_m^THp_n$) to express relative position information. That is, we want a function g such that
$$p_m^THp_n = g(m-n)$$

We assume $H$ is an identity matrix. Then:

$$p_m^THp_n = p_m^Tp_n = \langle\boldsymbol{p}_m, \boldsymbol{p}_n\rangle = g(m-n)$$

By treating the vector [x,y] as the complex number x+yi, we build an equation based on the rules of complex arithmetic:

$$\begin{equation}\langle\boldsymbol{p}_m, \boldsymbol{p}_n\rangle = \text{Re}[\boldsymbol{p}_m \boldsymbol{p}_n^*]\end{equation}$$

Now assume there is a complex number $q_{m-n}$ such that:

$$\begin{equation}\boldsymbol{p}_m \boldsymbol{p}_n^* = \boldsymbol{q}_{m-n}\end{equation}$$
We solve this equation using the exponential form of complex numbers, and get the solution of position encoding in the 2D case:

$$\begin{equation}\boldsymbol{p}_m = e^{\text{i}m\theta}\quad\Leftrightarrow\quad \boldsymbol{p}_m=\begin{pmatrix}\cos m\theta \\ \sin m\theta\end{pmatrix}\end{equation}$$

Because the inner product is linear and additive, for higher-dimensional even-dimensional position encodings we can write them as a combination of several 2D position encodings:

$$\begin{equation}\boldsymbol{p}_m = \begin{pmatrix}e^{\text{i}m\theta_0} \\ e^{\text{i}m\theta_1} \\ \vdots \\ e^{\text{i}m\theta_{d/2-1}}\end{pmatrix}\quad\Leftrightarrow\quad \boldsymbol{p}_m=\begin{pmatrix}\cos m\theta_0 \\ \sin m\theta_0 \\ \cos m\theta_1 \\ \sin m\theta_1 \\ \vdots \\ \cos m\theta_{d/2-1} \\ \sin m\theta_{d/2-1}  \end{pmatrix}\end{equation}
$$

Now take $\theta_i = 10000^{-2i/d}$ (this form makes $\langle p_m, p_n\rangle$ tend to zero as |m−n| grows; this can be proven by integrating the position encoding, and base 10000 comes from experiment). Then we get the encoding method above.

When $H$ is not an identity matrix: the correlation between any two of the d dimensions formed by the model Embedding layer is fairly small, so it satisfies a certain decoupling property. We can treat it as a diagonal matrix. Then with the encoding above:

$$\begin{equation}\boldsymbol{p}_m^{\top} \boldsymbol{\mathcal{H}} \boldsymbol{p}_n=\sum_{i=1}^{d/2} \boldsymbol{\mathcal{H}}_{2i,2i} \cos m\theta_i \cos n\theta_i + \boldsymbol{\mathcal{H}}_{2i+1,2i+1} \sin m\theta_i \sin n\theta_i\end{equation}
$$

Using the product-to-sum identities:

$$\begin{equation}\sum_{i=1}^{d/2} \frac{1}{2}\left(\boldsymbol{\mathcal{H}}_{2i,2i} + \boldsymbol{\mathcal{H}}_{2i+1,2i+1}\right) \cos (m-n)\theta_i + \frac{1}{2}\left(\boldsymbol{\mathcal{H}}_{2i,2i} - \boldsymbol{\mathcal{H}}_{2i+1,2i+1}\right) \cos (m+n)\theta_i \end{equation}
$$

This shows that this encoding can still represent relative position.

An example of the encoding result above is shown below:

<img src="/images/tinytransformer/figures/position_encoding.webp" alt="Positional Embedding" width="1356" height="626" />

Based on the principle above, we implement a position encoding layer:

```python
'''Position encoding module'''
class PositionalEncoding(nn.Module):
    # Adds position encoding to the input

    def __init__(self, config):
        super(PositionalEncoding, self).__init__()
        # Dropout layer
        self.dropout = nn.Dropout(p=config.dropout)

        # block size is the maximum sequence length
        pe = torch.zeros(config.block_size, config.n_embd)
        position = torch.arange(0, config.block_size).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, config.n_embd, 2) * -(math.log(10000.0) / config.n_embd)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x):
        x = x + self.pe[:, : x.size(1)].requires_grad_(False)
        return self.dropout(x)
```

### 3.3 The Complete Transformer

After implementing the components above, we can assemble the whole model from the Transformer model structure. The Transformer overall contains an Embedding layer, a position encoding layer, an Encoder (with N Encoder Layers), a Decoder (with N Decoder Layers), and finally a linear layer that maps the hidden dimension to the vocabulary size. The output of the last linear layer then goes through Softmax to get the probability that the prediction maps onto the vocabulary.

We can build such a Transformer and implement some of its methods:

```python
import inspect

'''Overall model'''
class Transformer(nn.Module):

    def __init__(self, config):
        super().__init__()
        # The vocabulary size and block size must be given
        assert config.vocab_size is not None
        assert config.block_size is not None
        self.config = config
        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd),
            wpe = PositionalEncoding(config),
            drop = nn.Dropout(config.dropout),
            encoder = Encoder(config),
            decoder = Decoder(config),
        ))
        # The last linear layer: input is n_embd, output is the vocabulary size
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Initialize all weights
        self.apply(self._init_weights)

        # Show the total parameter count
        print("number of parameters: %.2fM" % (self.get_num_params()/1e6,))

    '''Count all parameters'''
    def get_num_params(self, non_embedding=False):
        # non_embedding: whether to count the embedding parameters
        n_params = sum(p.numel() for p in self.parameters())
        # If we do not count the embedding parameters, subtract them
        if non_embedding:
            n_params -= self.transformer.wpe.weight.numel()
        return n_params

    '''Initialize weights'''
    def _init_weights(self, module):
        # Initialize linear layers and Embedding layers with a normal distribution
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    '''Forward computation function'''
    def forward(self, idx, targets=None):
        # The input is idx, dimension is (batch size, sequence length); targets is the target sequence, used to compute loss
        device = idx.device
        b, t = idx.size()
        assert t <= self.config.block_size, f"This sequence cannot be computed. Its length is {t}, but the maximum sequence length is only {self.config.block_size}"

        # Pass through self.transformer
        # First pass the input idx through the Embedding layer, to get dimension (batch size, sequence length, n_embd)
        print("idx",idx.size())
        # The dimension from the Embedding layer is (batch size, sequence length, vocab_size, n_embd), so we remove the second to last dimension
        tok_emb = self.transformer.wte(idx)
        print("tok_emb",tok_emb.size())
        # Then pass through position encoding
        pos_emb = self.transformer.wpe(tok_emb) 
        # Then apply Dropout
        x = self.transformer.drop(pos_emb)
        # Then pass through the Encoder
        print("x after wpe:",x.size())
        enc_out = self.transformer.encoder(x)
        print("enc_out:",enc_out.size())
        # Then pass through the Decoder
        x = self.transformer.decoder(x, enc_out)
        print("x after decoder:",x.size())

        if targets is not None:
            # Training stage: if targets are given, compute the loss
            # First pass through the last Linear layer, to get dimension (batch size, sequence length, vocab size)
            logits = self.lm_head(x)
            # Then compute the cross entropy with targets
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        else:
            # Inference stage: we only need logits, loss is None
            # Taking -1 takes only the last item in the sequence as output
            logits = self.lm_head(x[:, [-1], :]) # note: using list [-1] to preserve the time dim
            loss = None

        return logits, loss

    '''Configure the optimizer'''
    def configure_optimizers(self, weight_decay, learning_rate, betas, device_type):
        # weight_decay: weight decay coefficient, learning_rate: learning rate, betas: AdamW betas, device_type: device type
        # First get all named parameters
        param_dict = {pn: p for pn, p in self.named_parameters()}
        # Filter out parameters that do not need updating
        param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
        # Parameters are split into two groups by dimension.
        # Parameters with dimension >= 2 (usually weights) get weight decay, while parameters with dimension < 2 (usually biases and layer normalization parameters) do not.
        decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {'params': decay_params, 'weight_decay': weight_decay},
            {'params': nodecay_params, 'weight_decay': 0.0}
        ]
        # Print the parameter counts
        num_decay_params = sum(p.numel() for p in decay_params)
        num_nodecay_params = sum(p.numel() for p in nodecay_params)
        print(f"Number of layers with weight decay applied: {len(decay_params)}; total parameter count: {num_decay_params:,}")
        print(f"Number of layers without weight decay applied: {len(nodecay_params)}, total parameter count: {num_nodecay_params:,}")
        # Check whether torch.optim.AdamW supports the fused version, which is optimized for CUDA devices. If it is available and device_type is 'cuda', use the fused version.
        fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and device_type == 'cuda'
        extra_args = dict(fused=True) if use_fused else dict()
        # Create the optimizer
        optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, **extra_args)
        print(f"Whether fused AdamW is used: {use_fused}")

        return optimizer

    '''Run inference'''
    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        # Inference stage: the input is idx, dimension is (batch size, sequence length). max_new_tokens is the maximum number of generated tokens, that is, we run inference max_new_tokens times in order
        for _ in range(max_new_tokens):
            # If the input sequence is too long, we need to truncate it to block_size
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]
            # Forward computation, to get logits, dimension is (batch size, sequence length, vocab size)
            logits, _ = self(idx_cond)
            # Use the logits of the last token as the current output, divided by the temperature coefficient to control diversity
            logits = logits[:, -1, :] / temperature
            # If using Top K sampling, set the probability of all logits except the top_k elements to 0
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            # Apply Softmax to the output result
            probs = F.softmax(logits, dim=-1)
            # Sample from the result probabilities
            idx_next = torch.multinomial(probs, num_samples=1)
            # Append the output result to the input sequence, as the next input
            idx = torch.cat((idx, idx_next), dim=1)
            # print("idx:", idx)

        return idx
```

In the code above, we mainly implement the model constructor, the forward computation function, and the generation function for the inference stage. The constructor builds each layer of the model from the given arguments. The forward computation function mainly passes data between the layers in turn, following the model structure. The forward computation runs to the last layer. If labels are also given, that is, during training, we compute the cross entropy loss with the labels after the last layer. If there are no labels, that is, during inference, we just take the result from the last layer. The core of the generation function in the inference stage is that it must generate in order. A Seq2Seq task generates in LM form. To generate a target sequence of length N, it runs inference N times in a row, each time appending the result to the input before the next generation.

With the code above, we can build a complete, runnable Transformer model.
