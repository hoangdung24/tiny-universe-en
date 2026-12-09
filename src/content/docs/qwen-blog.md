---
title: "Qwen Architecture: A Whitepaper Walkthrough"
description: "Walk through the Qwen2 model internals in PyTorch: config, decoder layers, GQA, RoPE, attention masks, MLP, and RMSNorm."
---

Live session on the Qwen model architecture: [live link](https://meeting.tencent.com/v2/cloud-record/share?id=0be29bb2-0648-4aeb-9baa-c9dc91dfc7a6&from=3&is-single=false&record_type=2)

The overall architecture of Qwen is similar to Llama2, as the figure below shows:
<img src="/images/qwen-blog/img/framework.webp" alt="framework diagram" width="4000" height="2250" />  

Notes:   
- The `tokenizer` converts text into numeric values in the vocabulary.
- The values pass through `embedding` and become one-to-one vectors.
- `attention_mask` is set to see the left side, the right side, both sides, and so on.
- For downstream tasks such as `Causal` and `seqcls`, the base model `model` is followed by a matching `Linear` layer. The loss function also differs.



## 1 Qwen2Config
Qwen2Config holds some custom hyperparameters, for example `vocab_size`, `hidden_size`, `num_hidden_layers`, and `num_attention_heads`. It is similar to a `dict` and you can call the hyperparameters inside it: `config.pad_token_id`. 
### 1.1 Qwen2Model 
#### 1.1.1 Initialization

- It sets two attributes of the model: `padding_idx` (the index of the padding token) and `vocab_size` (the size of the vocabulary).
- It initializes the embedding layer, the decoder layers, and the normalization layer of the model.
- Embedding layer (`nn.Embedding`): the model uses the embedding layer to map input tokens into dense vector representations.
- Decoder layers (`nn.ModuleList()`): the model contains many decoder layers, and `Qwen2DecoderLayer` defines each of these layers.
- Normalization layer `Qwen2RMSNorm`: the normalization layer uses Root Mean Square Layer Normalization.
- It sets whether to use `gradient_checkpoint`, mainly to save video memory.
- It calls `post_init()` to run some initialization and preparation checks.

```python
class Qwen2Model(Qwen2PreTrainedModel):
    def __init__(self, config: Qwen2Config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [Qwen2DecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        self.gradient_checkpointing = False
        # Initialize weights and apply final processing
        self.post_init()
```
About the `post_init` function:
It mainly initializes the parameters and sets up gradient checkpointing.  
```python
def post_init(self):
    """
    A method executed at the end of each Transformer model initialization, to execute code that needs the model's
    modules properly initialized (such as weight initialization).
    """
    self.init_weights()
    self._backward_compatibility_gradient_checkpointing()
```

#### 1.1.2 Forward
Here we only explain the core trunk:
```python
inputs_embeds = self.embed_tokens(input_ids)
# embed positions
hidden_states = inputs_embeds

for idx, decoder_layer in enumerate(self.layers):
    # Save every hidden_states into a tuple
    if output_hidden_states:
        all_hidden_states += (hidden_states,)
    # Send hs into each decoder_layer
    layer_outputs = decoder_layer(
        hidden_states,
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_value=past_key_value,
        output_attentions=output_attentions,
        use_cache=use_cache,
    )
    # Take the hs output by the previous decoder_layer and pass it into the next layer
    # Only the first element is needed; the second is a cache class, then we enter the next layer
    hidden_states = layer_outputs[0]
    
# Normalize the hidden_states output by the last layer  
hidden_states = self.norm(hidden_states)
    
# Add the hidden_states of the last layer
if output_hidden_states:
    all_hidden_states += (hidden_states,)
```
- If you save `output_hidden_states`, then the first entry is `input_ids` after `emb`. Then the model saves the output `hs` of `decoder_layer` from layer 1 to layer `n-1`. Finally it adds the `hs` of the last `layer` after `norm`.
- In the end the model outputs the result as `BaseModelOutputWithPast`.

### 1.2 Qwen2DecoderLayer

<div align=center>
    <img src='/images/qwen-blog/img/decoderlayer.webp' alt="Qwen2 decoder layer diagram: RMSNorm into attention, then MLP, each with a residual connection" width="328" height="727">
</div>

#### 1.2.1 Initialization
The `layer` trio: `attn` + `MLP` + `norm`.

```python
QWEN2_ATTENTION_CLASSES = {
    "eager": Qwen2Attention,  # This is the usual case
    "flash_attention_2": Qwen2FlashAttention2,
    "sdpa": Qwen2SdpaAttention,
}

class Qwen2DecoderLayer(nn.Module):
    def __init__(self, config: Qwen2Config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = QWEN2_ATTENTION_CLASSES[config._attn_implementation](config, layer_idx)

        self.mlp = Qwen2MLP(config)
        self.input_layernorm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
```
Here `input_layernorm` and `post_attention_layernorm` have the same content. Only the order of use differs.
#### 1.1.2 Forward
You can follow along with the figure for a better result:
- First copy `hidden_states` into `residual`. Then send `hidden_states` into `Norm`, and then into the `attn` module.
- After you get the output of `attn`, copy `residual` again. Then send `hidden_states` into `Norm` and `mlp`, and add the result to `residual`. The final output is this `hidden_states`.  

```python
residual = hidden_states
#  Normalize, then send into attn
hidden_states = self.input_layernorm(hidden_states)  # RMSNorm normalization
# Self Attention
hidden_states, self_attn_weights, present_key_value = self.self_attn(  
    hidden_states=hidden_states,
    attention_mask=attention_mask,
    position_ids=position_ids,
    past_key_value=past_key_value,
    output_attentions=output_attentions,
    use_cache=use_cache,
    **kwargs,
)

# Add the residual to the new hidden_states
hidden_states = residual + hidden_states

# Fully Connected
residual = hidden_states
# The same RMSNorm normalization
hidden_states = self.post_attention_layernorm(hidden_states)
hidden_states = self.mlp(hidden_states)
hidden_states = residual + hidden_states

outputs = (hidden_states,)

return outputs
```

### 1.3 Qwen2Attention
<div align=center>
    <img src='/images/qwen-blog/img/Qwen2Attention.webp' alt="Qwen2 attention block: query, key, and value projections, rotary position embedding, and output projection" width="416" height="744">
</div>

#### 1.3.1 Initialization
Core parameters explained:
- `num_key_value_heads`: the number of key-value heads.
- `num_key_value_groups`: the number of key-value groups. It is computed as `num_heads` // `num_key_value_heads`. This is the implementation of GQA!!
- `q_proj`, `k_proj`, `v_proj`, and `o_proj` are four `Linear` operations. Later `LoRa` mostly modifies these too.

```python
class Qwen2Attention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(self, config: Qwen2Config):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.max_position_embeddings = config.max_position_embeddings
        self.rope_theta = config.rope_theta
        self.is_causal = True
        self.attention_dropout = config.attention_dropout

        if (self.head_dim * self.num_heads) != self.hidden_size:
            raise ValueError(
                f"hidden_size must be divisible by num_heads (got `hidden_size`: {self.hidden_size}"
                f" and `num_heads`: {self.num_heads})."
            )
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=config.attention_bias)
        self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=config.attention_bias)
        
        self.rotary_emb = Qwen2RotaryEmbedding(
            self.head_dim,
            max_position_embeddings=self.max_position_embeddings,
            base=self.rope_theta,
        )
```
- For the parameters inside `config`, see the description in `Qwen2Config` directly.  

```python
max_position_embeddings (`int`, *optional*, defaults to 32768):
            The maximum sequence length that this model might ever be used with.
            
rope_theta (`float`, *optional*, defaults to 10000.0):
            The base period of the RoPE embeddings.
```
#### 1.3.2 Forward
- First send `hidden_states` into `Linear` to get `query`, `key`, and `value`.
- Use the rotary position embedding operation `rotary_emb`. It uses the cosine and sine parts of the rotary position embedding, multiplies them with `query` and `key`, and adds the results. This achieves the rotary position embedding effect.
- Repeat `key_states` and `value_states` `group` times, then run the `dot attn` operation.
- After the `dot attn` operation you get `attn_weights`. Add `attention_mask` to achieve the read masking operation. Then multiply by `value_states` after `softmax`, and you get `attn_output`.
- Then run a `reshape` operation on the above `attn_output`, send it into `o_proj`, and get the final output.  

```python
# Get shape information; the input hidden_states is (bs,T,hd)
bsz, q_len, _ = hidden_states.size()

# Run Linear on hidden_states to generate query, key, and value
query_states = self.q_proj(hidden_states)
key_states = self.k_proj(hidden_states)
value_states = self.v_proj(hidden_states)

 # reshape for multi-head processing -- split into blocks -- (bs,T,heads,hd_d)
query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

# Apply the rotary position embedding to the query and key tensors. It uses the cosine and sine parts of the rotary position embedding, multiplies them with the query and key tensors, and adds the results. This achieves the rotary position embedding effect
cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)
query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids)

# First repeat key_states and value_states num_key_value_groups times
key_states = repeat_kv(key_states, self.num_key_value_groups)
value_states = repeat_kv(value_states, self.num_key_value_groups)

# Use dot attn to implement q*kT/hd_d^0.5
attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)

# Then add attention_mask to attn_weights to implement the read order
attn_weights = attn_weights + attention_mask

# softmax + dropout + multiply by values_states
attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
attn_weights = nn.functional.dropout(attn_weights, p=self.attention_dropout, training=self.training)
attn_output = torch.matmul(attn_weights, value_states)

# Transpose, change the shape, and other reshape operations
attn_output = attn_output.transpose(1, 2).contiguous()
attn_output = attn_output.reshape(bsz, q_len, self.hidden_size)

# Finally run o_proj once more
attn_output = self.o_proj(attn_output)

# Return the result
return attn_output, attn_weights, past_key_value
```

#### 1.3.3 Detailed Debugging
##### 1.3.3.1 GQA
<div align=center>
    <img src='/images/qwen-blog/img/GQA.webp' alt="Grouped-query attention: several query heads share one key and value head, reducing the KV cache" width="620" height="297">
</div>

> Main idea: GQA and MQA do not need to store so much kv cache during inference. The kv cache then uses less video memory, so our LLM serving can handle more requests.

1. Define the initial tensors.
```python
import torch

## shape:(batch, seq_len, head, head_dim)
query = torch.randn(10, 128, 8, 128)
key = torch.randn(10, 128, 2, 128)
value = torch.randn(10, 128, 2, 128)

## Set the number of groups to 4 here
groups = query.shape[-2] // key.shape[-2]
```
2. Then run the operation that expands key and value.  
In `GQA`, both `key` and `value` are `group` times smaller than `query`. To make the later matrix multiplication convenient, we first expand the `head` of `key` and `value` to the same dimension as `query`. This makes the later computation convenient.  

```python
# Define the input x; n_rep is the number of times to repeat, usually the number of groups here
def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:

    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    # dont need repeat here means multi head attention
    if n_rep == 1:
        return hidden_states
    # first we expand x to (bs, seq_len, head, group, head_dim)
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    # reshape make head -> head * group
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
```
3. Matrix multiplication gives `score` and `output`.
After that comes the normal `kqv` multiplication.
```python
#(bs, head, seq_len, head_dim)
query = query.transpose(1, 2)
key = repeat_kv(key.transpose(1, 2), 4)
value = repeat_kv(value.transpose(1, 2), 4)
scores = torch.matmul(query, key.transpose(2, 3)) / math.sqrt(head_dim)
scores = torch.nn.functional.softmax(scores, dim=-1)

out = torch.matmul(scores, value)
#We transposed in the previous step, so we need to transpose back
out = out.transpose(1, 2)
```
**Aside:**   
**Why use expand and then reshape instead of the built-in tensor repeat?** 
- The `expand` method expands a tensor but does not actually allocate new memory. The tensor it returns shares the same data as the original tensor.
- The `repeat` method expands a tensor by actually copying the data. The new tensor it returns does not share data with the original tensor, and the expanded tensor uses more memory.


##### 1.3.3.2 apply_rotary_pos_emb
The meaning of position encoding is to give each dim of each token different position information.
Formula definition:  
<div align=center>
    <img src='/images/qwen-blog/img/ROPE1.webp' alt="Rotary position embedding formula applied to the query and key vectors" width="809" height="324">
</div> 

Concept: rotary encoding gives each token both relative position information and absolute position information.
- It can act on $A_{t,s}$ in the form of a self-attention matrix bias. This directly reflects the relative position information of two tokens. It can also be decomposed onto the vectors $q_{t}$ and $k_{s}$, by directly encoding the absolute position of the token.
- RoPE is essentially a rotation operation on the feature vector. Take a two-dimensional feature vector as an example. For two adjacent tokens, they correspond to the same $\theta$, defined as:  
<div align=center>
    <img src='/images/qwen-blog/img/ROPE2.webp' alt="RoPE as a rotation of a two-dimensional feature vector by angle theta" width="866" height="283">
</div> 

So the essence is this: the rotated result of $q_{t}$ and $k_{s}$ is $q_{t}$ and $k_{s}$ multiplied by cos, plus $q_{t}$ and $k_{s}$ with flipped dimensions and one negative dimension, multiplied by sin.
- For high-dimensional vectors, the interleaving of odd and even dimensions is complex. We can now simplify this by splitting the feature dimension in half, as the figure below shows. In the implementation, the operation on the front and back halves is the rotate_half operation: 
<div align=center>
    <img src='/images/qwen-blog/img/ROPE3.webp' alt="Splitting the feature dimension in half to simplify the rotate_half operation" width="777" height="548">
</div> 


Code implementation:  
First define the rotation angle.
```python
class Qwen2RotaryEmbedding(nn.Module):
    def __init__(self, dim, max_position_embeddings=2048, base=10000, device=None):
        super().__init__()
        # Define the initial values
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        # Define the rotation angle
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2, dtype=torch.int64).float().to(device) / self.dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        # Build here to make `torch.jit.trace` work.
        self._set_cos_sin_cache(
            seq_len=max_position_embeddings, device=self.inv_freq.device, dtype=torch.get_default_dtype()
        )
    # Form a unique rotation angle embedding for each token in seq (outer product)
    def _set_cos_sin_cache(self, seq_len, device, dtype):
        self.max_seq_len_cached = seq_len
        t = torch.arange(self.max_seq_len_cached, device=device, dtype=torch.int64).type_as(self.inv_freq)

        freqs = torch.outer(t, self.inv_freq)
        # Generate the angle information (use the register mechanism to generate self.cos_cached and sin_cached)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos().to(dtype), persistent=False)
        self.register_buffer("sin_cached", emb.sin().to(dtype), persistent=False)

    def forward(self, x, seq_len=None):
        # x: [bs, num_attention_heads, seq_len, head_size]
        if seq_len > self.max_seq_len_cached:
            self._set_cos_sin_cache(seq_len=seq_len, device=x.device, dtype=x.dtype)

        return (
            self.cos_cached[:seq_len].to(dtype=x.dtype),
            self.sin_cached[:seq_len].to(dtype=x.dtype),
        )
```
First generate the angles:
$$
\theta = \left(\frac{1}{10000^{2n/d}}\right)
$$

Here, n is the dimension number, and its value range is [0, 1, ..., d/2-1].  
<div align=center>
    <img src='/images/qwen-blog/img/ROPE4.webp' alt="Formula for the rotation angle at each feature dimension" width="1171" height="854">
</div> 

Then multiply the generated angle with each position to distinguish the words in a seq. This is in fact equivalent to:
$$\theta = \left(\frac{i}{10000^{2n/d}}\right)$$  
Here `i` is the row number.  
<div align=center>
    <img src='/images/qwen-blog/img/ROPE5.webp' alt="Multiplying the generated angle by each position to distinguish tokens in a sequence" width="1147" height="697">
</div> 

emb cats the two together and gets the dim dimension. It cycles once per dim/2:  
<div align=center>
    <img src='/images/qwen-blog/img/ROPE6.webp' alt="Concatenating the two halves back into the full feature dimension" width="863" height="604">
</div> 

Then, when you take out the position encoding information `cos` and `sin`, you slice out the `seq` part. The 1024 you set earlier is the maximum `pos` encoding. Each time you use it, you only need to take the current `seq_len`. The outer product computed earlier guarantees that every word in `seq` gets a different set of 1024 position encodings.
<div align=center>
    <img src='/images/qwen-blog/img/ROPE7.webp' alt="Outer product that gives every token in the sequence its own position encoding" width="906" height="824">
</div> 

Apply the rotary embedding:  
```python
# The second half and the first half are swapped, and the sign of the second half is flipped.
def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)

def apply_rotary_pos_emb(q, k, cos, sin, position_ids, unsqueeze_dim=1):
    """Applies Rotary Position Embedding to the query and key tensors.

    query and key tensors rotated using the Rotary Position Embedding.
    """
    cos = cos[position_ids].unsqueeze(unsqueeze_dim)
    sin = sin[position_ids].unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed
```
Corresponding formula:  
<div align=center>
    <img src='/images/qwen-blog/img/ROPE8.webp' alt="Applying the rotary embedding to the query and key tensors with cos and sin" width="895" height="814">
</div> 

Here the subscript t means the same row, that is the same `seq_len`. This applies to two adjacent elements.

##### 1.3.3.3 Read order attention_mask
At the first step the token can only see itself. At the second step it can only see 0, 1, and so on. All the other positions are negative infinity. 
<div align=center>
    <img src='/images/qwen-blog/img/Mask1.webp' alt="Causal attention mask before softmax: future positions are set to negative infinity" width="845" height="757">
</div> 

After softmax, the weight at the negative infinity positions becomes 0. This achieves left-to-right reading only.
<div align=center>
    <img src='/images/qwen-blog/img/Mask2.webp' alt="Causal attention mask after softmax: future positions become zero, so each token reads only left to right" width="801" height="676">
</div> 

- The `attn` shape is (bs,heads,T,T), and the `values` shape is (bs,heads,T,hd). In the end this works out to [30,30]×[30,128], where 30 is the step length of a sentence, that is the total number of words.
- Each word in `value` is described by 128 dimensions. For the first word, since `attn` is lower triangular, every dimension is multiplied only by the first nonzero element 1. All the others are ×0.
- - For the second row, the first two words have different weights. The 128 dimensions of value each follow these two weights, and over the 128 dimensions the output computes the 128 dimensions of the second word (second step or second row) from the first two rows.... This kind of weighting reflects the relation to previous words.
- The nth step corresponds to n weights. These describe the relations between steps 1 to n, and then compute each dimension.
- The result of each matrix multiplication is equivalent to the dim of the next word. The score is then judged by the mask. It can use the dim values of the first few words to weight, and then get the value on that dim of the next word.
<div align=center>
    <img src='/images/qwen-blog/img/Mask3.webp' alt="Weighting the value vectors by the masked attention scores for each output position" width="806" height="723">
</div> 
- For the inference process, the queries do not need to be the same length. This is because all weights are dim-dim, and the resulting attention_score is a seq,seq matrix. The weights have nothing to do with the size of seq. They are all parameters of the later dim dimensions.
- During inference the attention_mask may or may not be present. The model emits one token at a time and concatenates it in a loop to the next position. Each time it takes the last one, which represents the prediction of the next token.

### 1.4 Qwen2 MLP

<div align=center>
    <img src='/images/qwen-blog/img/MLP1.webp' alt="Qwen2 MLP: two parallel Linear layers, one gated by an activation, then multiplied and passed through a third Linear layer" width="268" height="367">
</div>

The input `hidden_state` is sent in parallel into two `Linear` layers. One of them is activated, then multiplied with the other. Finally it passes through one more `Linear` layer and outputs the final result.
```python
class Qwen2MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        # No need to explain these two
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size

        # Three fully connected layers
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        return down_proj
```
### 1.5 Qwen2RMSNorm
Computation formula:

<img src="/images/qwen-blog/img/RMSNorm_formulation.webp" alt="RMSNorm computation formula" width="400" height="auto">

Here:
- $x$ is the `hidden_state` input to the layer.
- $w_i$ is the value of the last dimension of `hidden_state`.
- $n$ is the number of the last dimension of the above input.
- $\epsilon$ is a very small number that prevents division by 0.

```python
class Qwen2RMSNorm(nn.Module):  # Normalization layer
    def __init__(self, hidden_size, eps=1e-6):
        """
        Qwen2RMSNorm is equivalent to T5LayerNorm
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)
```
- `torch.rsqrt` returns the reciprocal of the square root of the input.
- `.pow(2).mean(-1, keepdim=True)` squares the last dimension and takes the mean.
