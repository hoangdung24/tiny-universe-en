---
title: "Tiny Diffusion: Build a DDPM Image Generator from Scratch"
description: "Hand-build a minimal DDPM diffusion model: the forward and reverse processes, UNet, training loop, and sampling for image generation."
---

## Usage

```
pip install -r requirements.txt
```

* Download the [CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz) into the `datasets/` folder. Keep the directory structure as `datasets/cifar-10-batches-py`.
* Train the model: `python ddpm/train.py`
* Sample images: `python ddpm/sample.py`
* Compute IS and FID: `python ddpm/metrics.py`


## DDPM Formula Review

<img src="/images/tinydiffusion/fig/fig1.webp" alt="DDPM Markov chain" width="774" height="137" />

DDPM is a generative model based on a Markov chain. As the figure above shows, a forward process adds Gaussian noise to the data step by step, until only pure noise remains. A reverse process then recovers the data from the noise step by step.

The forward noising process is simple. We need to derive the reverse denoising formula from the forward process formulas. This reverse formula becomes the training objective. At training time, we only need the reverse denoising formula to train the model.

#### Symbol Definitions

$p_\theta$: the estimated probability distribution of the denoising process, produced by a network model with parameters $\theta$

$q$: the true image distribution

$x_0$: the original image

$x_t$: the image after $t$ noise steps

#### Forward Noising Process

In the forward process, we add a small amount of Gaussian noise to $x_{t-1}$ to get $x_t$ at the next time step:

$$x_t = \sqrt{1-\beta_t}x_{t-1} + \sqrt{\beta_t}\epsilon, \epsilon \sim \mathcal{N}(0,I)$$

Here $\beta_t$ is a preset variance coefficient that controls the noising process. We choose this value by hand.

This corresponds to equation (2) in the original paper (the paper uses a distribution form):

$$q(x_t | x_{t-1}) := \mathcal{N}(x_t; \sqrt{1-\beta}x_{t-1}, \beta_t I)$$

<br>

Let $\alpha_t = 1-\beta_t$. Continue the recursion and use the additive property of Gaussian distributions. Then we get the formula from $x_0$ to $x_t$:

$$x_t = \sqrt{\bar{\alpha}_t}x_0 + \sqrt{1-\bar{\alpha}_t}\epsilon, \epsilon \sim \mathcal{N}(0,I)$$

Here $\bar{\alpha}_t = \prod _{i=1}^t \alpha_i$.

This corresponds to equation (4) in the original paper:

$$q(x_t|x_0) := \mathcal{N}(x_t; \sqrt{\bar{\alpha}_t}x_0, (1-\bar{\alpha}_t)I)$$

<br>

When $t$ is large enough ($t \rightarrow T$), $x_T$ approaches the standard normal distribution $x_T \rightarrow \epsilon$. This means that after enough noising steps, the image becomes pure random noise. This is why sampling can start directly from the standard normal distribution.

#### Reverse Denoising Process

In the denoising process, we use the current $x_t$ and $t$ to predict the previous value $x_{t-1}$.
In practice, we let the model $p_\theta$ predict the noise that the forward process added, going from $x_{t-1}$ to $x_t$:

$$x_{t-1} = \frac{1}{\sqrt{\alpha_t}}(x_t - \frac{1-\alpha_t}{\sqrt{1-\bar{\alpha}_t}}\epsilon _\theta(x_t,t)) + \sigma_t z, z \sim \mathcal{N}(0,I)$$

Here $\sigma_t^2 = \frac{(1-\alpha_t)(1-\bar{\alpha}_{t-1})}{1-\bar{\alpha}_t}$. The term $\epsilon _\theta(x_t,t)$ is the noise the model predicts from $x_t$ and $t$ for the forward process.

This corresponds to equations (6) to (7) in the original paper (substitute $x_t = \sqrt{\bar{\alpha}_t}x_0 + \sqrt{1-\bar{\alpha}_t}\epsilon _\theta(x_t,t)$ and use $\bar{\alpha}_t = \prod _{i=1}^t \alpha_i$):

$$q(x_{t-1} \mid x_t, x_0) = \mathcal{N}(x_{t-1}; \tilde{\mu}_t(x_t, x_0), \tilde{\beta}_t I)$$

Here $\tilde{\mu}_t(x_t, x_0) := \frac{\sqrt{\bar{\alpha} _{t-1}} \beta_t}{1 - \bar{\alpha}_t} x_0 + \frac{\sqrt{\alpha_t} (1 - \bar{\alpha} _{t-1})}{1 - \bar{\alpha}_t} x_t$, and $\tilde{\beta}_t := \frac{1 - \bar{\alpha} _{t-1}}{1 - \bar{\alpha}_t} \beta_t$.

#### Summary

The DDPM derivation is complex. In practice, however, we only need one formula to sample an image at inference time. This is the formula for $x_{t-1}$ from the reverse denoising process. We can simplify it as:
$$x_{t-1} = a (x_t -b \epsilon _\theta(x_t,t)) + c z, z \sim \mathcal{N}(0,I)$$
Here $a$, $b$ and $c$ are known constants we can compute. The term $\epsilon _\theta(x_t,t)$ is the noise the model predicts, and $z$ is noise from the standard normal distribution.

Our training goal is to make the predicted noise $\epsilon _\theta(x_t,t)$ as close as possible to the true noise. So we only need to minimize the MSE loss between the predicted noise and the true noise.

## Hands-on Implementation

#### 1. Load the Data

We use the [CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz) for training. First download the data into the `datasets/` folder. Keep the directory structure as `datasets/cifar-10-batches-py`.

Next, we define a data transformer to process the data. For the training set, we apply a random horizontal flip and resize to $32 \times 32$. To make it convenient to add and remove Gaussian noise, we scale the data to the range $[-1,1]$. For the test set, we resize directly to $32 \times 32$ and scale to the range $[-1,1]$.
```python
train_data_transform = transforms.Compose([
    transforms.Resize((img_size, img_size)),
    transforms.RandomHorizontalFlip(),  # Random horizontal flip
    transforms.ToTensor(),  # Scale data to the [0, 1] range
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),  # Scale data to the [-1, 1] range
])
test_data_transform = transforms.Compose([
    transforms.Resize((img_size, img_size)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])
```
Next we use `torchvision.datasets.CIFAR10` to load the data and create a `DataLoader` to handle it. See `ddpm/dataloader.py` for details.

After those steps, we can write a function to visualize the data. Take the transformed data, convert the range from $[-1,1]$ to $[0,255]$, change the channel order, and convert to PIL image format. If the image is a batch, take the first image.
```python
def show_tensor_image(image):
    reverse_transforms = transforms.Compose([
        transforms.Lambda(lambda t: (t + 1) / 2),  # Scale data from [-1, 1] to the [0, 1] range
        transforms.Lambda(lambda t: t.permute(1, 2, 0)),  # Change channel order from CHW to HWC
        transforms.Lambda(lambda t: t * 255.),  # Scale data to the [0, 255] range
        transforms.Lambda(lambda t: t.numpy().astype(np.uint8)),  # Convert data to the uint8 type
        transforms.ToPILImage(),  # Convert data to PIL image format
    ])

    # If the image is a batch, take the first image
    if len(image.shape) == 4:
        image = image[0, :, :, :]
    return reverse_transforms(image)
```

We can run `python ddpm/dataloader.py` to check that the data loads correctly.

#### 2. Model Definition

The DDPM model takes a noisy image $x_t$ and a time step $t$ as input. It outputs the predicted noise $\epsilon _\theta(x_t,t)$.

First, we define a time embedding layer. This layer injects time information into the features. It maps the time step $t$ to a high-dimensional vector. We follow the positional encoding method from Transformers and use sine and cosine functions to map the time step into a high-dimensional space. The formulas are:

$$PE(t, 2i) = \sin(t / 10000^{2i/d})$$
$$PE(t, 2i+1) = \cos(t / 10000^{2i/d})$$

Here $d$ is the embedding dimension and $i$ is the dimension index.
```python
class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        # Split the dimension in half, one half for sin and one half for cos
        half_dim = self.dim // 2
        # Compute the exponential decay for different frequencies
        embeddings = math.log(10000) / (half_dim - 1)
        # Generate the frequency sequence
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        # Multiply the time step by the frequency sequence
        embeddings = time[:, None] * embeddings[None, :]
        # Concatenate sin and cos to get the final embedding vector
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings
```

Next, we define a basic U-Net module, Block. It includes time embedding and up/down sampling. The first convolution expands the channel count. Then we add the time embedding. The second convolution follows and fuses the feature information. Finally we apply up/down sampling. Here we use a simplified U-Net. It does not use the attention mechanism of the original paper.
```python
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, time_emb_dim, up=False):
        super().__init__()
        self.time_mlp = nn.Linear(time_emb_dim, out_channels)
        if up:
            self.conv1 = nn.Conv2d(2 * in_channels, out_channels, kernel_size=3, padding=1)  # Because of the U-Net residual connection, upsampling concatenates the earlier features, so the input channel count must double
            self.transform = nn.ConvTranspose2d(out_channels, out_channels, kernel_size=4, stride=2, padding=1)
        else:
            self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
            self.transform = nn.Conv2d(out_channels, out_channels, kernel_size=4, stride=2, padding=1)

        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bnorm1 = nn.BatchNorm2d(out_channels)
        self.bnorm2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()

    def forward(self, x, t):
        # First convolution
        h = self.bnorm1(self.relu(self.conv1(x)))
        # Time embedding
        time_emb = self.relu(self.time_mlp(t))
        # Inject the time information into the feature map
        h = h + time_emb[..., None, None]
        # Second convolution
        h = self.bnorm2(self.relu(self.conv2(h)))
        # Upsample or downsample
        return self.transform(h)
```

Finally, we combine several Blocks into a U-Net model. The model first downsamples with the channel sequence 3->64->128->256->512->1024. Here the channel count grows and the feature map size shrinks. Then it upsamples with the channel sequence 1024->512->256->128->64->3. The values here are the output channel counts. The input channel counts double because of the residual connections. Here the channel count shrinks and the feature map size grows. Every layer receives time step information. The final output is predicted noise with the same size as the input image.
```python
class SimpleUnet(nn.Module):
    def __init__(self):
        super().__init__()
        image_channels = 3
        down_channels = (64, 128, 256, 512, 1024)
        up_channels = (1024, 512, 256, 128, 64)
        out_dim = 3
        time_emb_dim = 32

        # Time embedding layer
        self.time_embed = nn.Sequential(
            SinusoidalPositionEmbeddings(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),
        )

        # Input layer, downsampling layers, upsampling layers and output layer
        self.input = nn.Conv2d(image_channels, down_channels[0], kernel_size=3, padding=1)
        self.downs = nn.ModuleList([Block(down_channels[i], down_channels[i + 1], time_emb_dim) for i in range(len(down_channels) - 1)])
        self.ups = nn.ModuleList([Block(up_channels[i], up_channels[i + 1], time_emb_dim, up=True) for i in range(len(up_channels) - 1)])
        self.output = nn.Conv2d(up_channels[-1], out_dim, kernel_size=3, padding=1)

    def forward(self, x, time_step):
        # Time step embedding
        t = self.time_embed(time_step)
        # Initial convolution
        x = self.input(x)
        # UNet forward pass: first downsample to collect features, then upsample to restore resolution
        residual_stack = []
        for down in self.downs:
            x = down(x, t)
            residual_stack.append(x)
        for up in self.ups:
            residual_x = residual_stack.pop()
            x = torch.cat((x, residual_x), dim=1)
            x = up(x, t)
        return self.output(x)
```

Run `python ddpm/unet.py` to print the input and output shapes of every U-Net layer. Use this to check that the model structure is correct:
```
Input shape: torch.Size([1, 3, 32, 32])
Time embedding shape: torch.Size([1, 32])
After input conv shape: torch.Size([1, 64, 32, 32])

Downsampling process:
Down block 1 output shape: torch.Size([1, 128, 16, 16])
Down block 2 output shape: torch.Size([1, 256, 8, 8])
Down block 3 output shape: torch.Size([1, 512, 4, 4])
Down block 4 output shape: torch.Size([1, 1024, 2, 2])

Upsampling process:
Concatenated input shape before up block 1: torch.Size([1, 2048, 2, 2])
Up block 1 output shape: torch.Size([1, 512, 4, 4])
Concatenated input shape before up block 2: torch.Size([1, 1024, 4, 4])
Up block 2 output shape: torch.Size([1, 256, 8, 8])
Concatenated input shape before up block 3: torch.Size([1, 512, 8, 8])
Up block 3 output shape: torch.Size([1, 128, 16, 16])
Concatenated input shape before up block 4: torch.Size([1, 256, 16, 16])
Up block 4 output shape: torch.Size([1, 64, 32, 32])

Final output shape: torch.Size([1, 3, 32, 32])
```

#### 3. Training

First we need a noise scheduler. It controls the noising process and generates noisy images for each time step. From the formulas above, we can implement it in code. In the forward process, we need the variables $\beta_t$, $\alpha_t$, $\bar{\alpha}_t$, $\sqrt{\bar{\alpha}_t}$ and $\sqrt{1-\bar{\alpha}_t}$. Here we use `register_buffer` to define these variables. Then they are saved and loaded automatically together with the model parameters.
```python
class NoiseScheduler(nn.Module):
    def __init__(self, beta_start=0.0001, beta_end=0.02, num_steps=1000):
        super().__init__()
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.num_steps = num_steps

        # β_t: linear noise schedule
        self.register_buffer('betas', torch.linspace(beta_start, beta_end, num_steps))
        # α_t = 1 - β_t 
        self.register_buffer('alphas', 1.0 - self.betas)
        # α_bar_t = ∏(1-β_i) from i=1 to t
        self.register_buffer('alpha_bar', torch.cumprod(self.alphas, dim=0))
        # sqrt(α_bar_t)
        self.register_buffer('sqrt_alpha_bar', torch.sqrt(self.alpha_bar))
        # sqrt(1-α_bar_t)
        self.register_buffer('sqrt_one_minus_alpha_bar', torch.sqrt(1.0 - self.alpha_bar))
```

We train on a batch of images. We also need to apply these variables to image tensors. The variables we defined are currently 1D tensors. So we must reshape the formula variables to fit the different tensor shapes. In the `NoiseScheduler` class, we define a `get` method. It fetches the variable value for a given time step and reshapes it. Here `var` is the variable tensor, `t` is the time step and `x_shape` is the target shape.
```python
def get(self, var, t, x_shape):
    # Gather the values for the specified time steps from the variable tensor
    out = var[t]
    # Reshape to [batch_size, 1, 1, 1] for broadcasting
    return out.view([t.shape[0]] + [1] * (len(x_shape) - 1))
```

Then we can implement the noising process with the formula: $x_t = \sqrt{\bar{\alpha}_t}x_0 + \sqrt{1-\bar{\alpha}_t}\epsilon, \epsilon \sim \mathcal{N}(0,I)$. Here $\sqrt{\bar{\alpha}_t}$ and $\sqrt{1-\bar{\alpha}_t}$ come from the `get` method.
```python
def add_noise(self, x, t):
    # Get sqrt(α_bar_t) for time step t
    sqrt_alpha_bar = self.get(self.sqrt_alpha_bar, t, x.shape)
    # Get sqrt(1-α_bar_t) for time step t
    sqrt_one_minus_alpha_bar = self.get(self.sqrt_one_minus_alpha_bar, t, x.shape)
    # Sample noise from the standard normal distribution ε ~ N(0,I)
    noise = torch.randn_like(x)
    # Implement the forward diffusion process: x_t = sqrt(α_bar_t) * x_0 + sqrt(1-α_bar_t) * ε
    return sqrt_alpha_bar * x + sqrt_one_minus_alpha_bar * noise, noise
```

Run `python ddpm/diffusion.py` to plot the step-by-step noising of an image.
<img src="/images/tinydiffusion/fig/fig2.webp" alt="Noising process" width="1500" height="300" />

Finally, we can implement the complete training pipeline. The steps are:
1. Randomly sample a time step `t`
2. Add noise to the image. Get the noisy image and the noise
3. Use the model to predict the noise
4. Compute the MSE loss between the predicted noise and the true noise
5. Backpropagate and optimize

Run `python ddpm/train.py` to train the model and save the model parameters. Training for 200 epochs on an RTX-4090 takes about 2 hours.

#### 4. Sampling

The sampling idea is: sample initial noise from the standard normal distribution, then denoise step by step from $t=T$ to $t=0$, and finally clamp the result to the range $[-1,1]$.
In the denoising process, we need the coefficients for sampling: $\sqrt{\frac{1}{\bar{\alpha}_t}}$, $\sqrt{\frac{1}{\bar{\alpha} _t}-1}$, $\mu _\theta(x_t,t)$ and $\log(\sigma_t^2)$.
We define these coefficients in the `NoiseScheduler` class:
```python
# α_bar_(t-1)
self.register_buffer('alpha_bar_prev', torch.cat([torch.tensor([1.0]), self.alpha_bar[:-1]], dim=0))
# 1/sqrt(α_t)
self.register_buffer('sqrt_recip_alphas', torch.sqrt(1.0 / self.alphas))

# 1/sqrt(α_bar_t)
self.register_buffer('sqrt_recip_alphas_bar', torch.sqrt(1.0 / self.alpha_bar))
# sqrt(1/α_bar_t - 1)
self.register_buffer('sqrt_recipm1_alphas_bar', torch.sqrt(1.0 / self.alpha_bar - 1))
# Posterior distribution variance σ_t^2
self.register_buffer('posterior_var', self.betas * (1.0 - self.alpha_bar_prev) / (1.0 - self.alpha_bar))
# Posterior distribution mean coefficient 1: β_t * sqrt(α_bar_(t-1))/(1-α_bar_t)
self.register_buffer('posterior_mean_coef1', self.betas * torch.sqrt(self.alpha_bar_prev) / (1.0 - self.alpha_bar))
# Posterior distribution mean coefficient 2: (1-α_bar_(t-1)) * sqrt(α_t)/(1-α_bar_t)
self.register_buffer('posterior_mean_coef2', (1.0 - self.alpha_bar_prev) * torch.sqrt(self.alphas) / (1.0 - self.alpha_bar))
```

The sampling process is (following the formulas in the original paper):
1. Sample initial noise from the standard normal distribution $x_T \sim \mathcal{N}(0,I)$
2. Loop from $t=T$ to $t=0$. Run the following steps at each iteration:
3. Use the model to compute the predicted noise $\epsilon_\theta(x_t,t)$ from the current time step $t$ and the current sample image $x_t$
4. Compute the predicted value of $x_0$: $x_0 = \frac{1}{\sqrt{\bar{\alpha}_t}}x_t - \sqrt{\frac{1}{\bar{\alpha}_t}-1}\epsilon _\theta(x_t,t)$
5. Compute the posterior distribution mean: $\mu_\theta(x_t,t) = \frac{\sqrt{\bar{\alpha}_{t-1}}\beta_t}{1-\bar{\alpha}_t}x_0 + \frac{\sqrt{\alpha _t}(1-\bar{\alpha} _{t-1})}{1-\bar{\alpha}_t}x_t$
6. Compute the log of the posterior distribution variance: $\log(\sigma_t^2) = \log(\tilde{\beta}_t) = \log(\frac{\beta_t(1-\bar{\alpha} _{t-1})}{1-\bar{\alpha}_t})$
7. If the current time step is $t>0$, sample from the posterior distribution: $x_{t-1} = \mu_\theta(x_t,t) + \sigma_t\epsilon, \epsilon \sim \mathcal{N}(0,I)$
8. If the current time step is $t=0$, use the mean directly as the generated result: $x_0 = \mu_\theta(x_t,t)$
```python
def sample(model, scheduler, num_samples, size, device="cpu"):
    model.eval()
    with torch.no_grad():
        # Sample initial noise from the standard normal distribution x_T ~ N(0,I)
        x_t = torch.randn(num_samples, *size).to(device)

        # Denoise step by step, from t=T to t=0
        for t in tqdm(reversed(range(scheduler.num_steps)), desc="Sampling"):
            # Build the time step batch
            t_batch = torch.tensor([t] * num_samples).to(device)

            # Get the coefficients for sampling
            sqrt_recip_alpha_bar = scheduler.get(scheduler.sqrt_recip_alphas_bar, t_batch, x_t.shape)
            sqrt_recipm1_alpha_bar = scheduler.get(scheduler.sqrt_recipm1_alphas_bar, t_batch, x_t.shape)
            posterior_mean_coef1 = scheduler.get(scheduler.posterior_mean_coef1, t_batch, x_t.shape)
            posterior_mean_coef2 = scheduler.get(scheduler.posterior_mean_coef2, t_batch, x_t.shape)

            # Predict the noise ε_θ(x_t,t)
            predicted_noise = model(x_t, t_batch)

            # Compute the predicted value of x_0: x_0 = 1/sqrt(α_bar_t) * x_t - sqrt(1/α_bar_t-1) * ε_θ(x_t,t)
            _x_0 = sqrt_recip_alpha_bar * x_t - sqrt_recipm1_alpha_bar * predicted_noise
            # Compute the posterior distribution mean μ_θ(x_t,t)
            model_mean = posterior_mean_coef1 * _x_0 + posterior_mean_coef2 * x_t
            # Compute the log of the posterior distribution variance log(σ_t^2)
            model_log_var = scheduler.get(torch.log(torch.cat([scheduler.posterior_var[1:2], scheduler.betas[1:]])), t_batch, x_t.shape)

            if t > 0:
                # When t>0, sample from the posterior distribution: x_t-1 = μ_θ(x_t,t) + σ_t * z, z~N(0,I)
                noise = torch.randn_like(x_t).to(device)
                x_t = model_mean + torch.exp(0.5 * model_log_var) * noise
            else:
                # When t=0, use the mean directly as the generated result
                x_t = model_mean
        # Clamp the final result to the [-1,1] range
        x_0 = torch.clamp(x_t, -1.0, 1.0)
    return x_0
```

Run `python ddpm/sample.py` to load the trained model, generate images and save them as pictures.
<img src="/images/tinydiffusion/fig/fig3.webp" alt="Sampling results" width="1172" height="477" />

#### 5. Evaluation

Inception Score (IS) and Fréchet Inception Distance (FID) are two important metrics for generated image quality. We use the IS score and the FID score to evaluate the quality of the generated images.

First load a pretrained Inception model and get features for the real images and the generated images.
```python
class InceptionStatistics:
    def __init__(self, device='cuda'):
        self.device = device
        # Load the pretrained Inception v3 model
        self.model = models.inception_v3(weights=models.Inception_V3_Weights.IMAGENET1K_V1, transform_input=False)
        self.model.fc = nn.Identity()  # Remove the final fully connected layer
        self.model = self.model.to(device)
        self.model.eval()
        
        # Set up image preprocessing
        self.preprocess = transforms.Compose([
            transforms.Resize(299),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
    
    @torch.no_grad()
    def get_features(self, images):
        """Get Inception features"""
        features = []
        probs = []
        
        # Process the images to 299x299 size
        images = self.preprocess(images)
        
        # Process the images in batches
        dataset = TensorDataset(images)
        dataloader = DataLoader(dataset, batch_size=32)
        
        for (batch,) in tqdm(dataloader):
            batch = batch.to(self.device)
            
            # Get features and logits
            feature = self.model(batch)
            prob = F.softmax(feature, dim=1)
            
            features.append(feature.cpu().numpy())
            probs.append(prob.cpu().numpy())
            
        features = np.concatenate(features, axis=0)
        probs = np.concatenate(probs, axis=0)
        
        return features, probs
```

##### Inception Score (IS)
The IS score uses a pretrained Inception v3 network to evaluate the quality and diversity of generated images. The formula is:

$$IS = \exp(\mathbb{E}_{x\sim p_g}[KL(p(y|x) || p(y))])$$

Here:
- $p_g$ is the generator distribution
- $p(y|x)$ is the class prediction probability of the Inception model for image x
- $p(y)$ is the average class distribution over all generated images
- KL is the KL divergence. It measures the gap between two probability distributions. The formula is $KL(p|q) = \sum_{i=1}^{n} p(i) \log \frac{p(i)}{q(i)}$

A higher IS score means:
1. The class prediction for each generated image is sharper (better quality)
2. The class distributions of different images are more spread out (higher diversity)

The steps are:
1. Split all images into batches
2. For each group compute:
    - The marginal distribution $p(y)$. This is the average of $p(y|x)$ over the current batch
    - The KL divergence
    - The exponential
3. Return the mean and standard deviation of the scores over all groups

```python
def calculate_inception_score(probs, splits=10):
    # Store the IS score of each split
    scores = []
    # Compute the size of each split
    split_size = probs.shape[0] // splits
    
    # Compute for each split
    for i in tqdm(range(splits)):
        # Get the probability distribution of the current split
        part = probs[i * split_size:(i + 1) * split_size]
        # Compute the KL divergence: KL(p(y|x) || p(y))
        kl = part * (np.log(part) - np.log(np.expand_dims(np.mean(part, axis=0), 0)))
        # Average the KL divergence over each sample
        kl = np.mean(np.sum(kl, axis=1))
        # Compute exp(KL) and append to the scores list
        scores.append(np.exp(kl))
        
    # Return the mean and standard deviation of the IS scores over all splits
    return np.mean(scores), np.std(scores)
```

##### Fréchet Inception Distance (FID)
The FID score evaluates generation quality by comparing the distributions of real images and generated images in Inception feature space. The formula is:

$$FID = ||\mu_r - \mu_g||^2 + Tr(\Sigma_r + \Sigma_g - 2(\Sigma_r\Sigma_g)^{1/2})$$

Here:
- $\mu_r, \mu_g$ are the feature means of the real images and the generated images
- $\Sigma_r, \Sigma_g$ are the feature covariance matrices of the real images and the generated images
- $Tr$ is the matrix trace

A lower FID score means the feature distribution of the generated images is closer to the real image distribution. So the generation quality is better.

The steps are:
1. For the real images and the generated images:
    - Extract features with the Inception model
    - Compute the feature mean vector and covariance matrix
2. Compute the Euclidean distance between the mean vectors
3. Compute the square root term of the covariance matrices
4. Compute the final FID score

```python
def calculate_fid(real_features, fake_features):
    # Compute the feature mean vectors and covariance matrices of the real images and generated images
    mu1, sigma1 = real_features.mean(axis=0), np.cov(real_features, rowvar=False)
    mu2, sigma2 = fake_features.mean(axis=0), np.cov(fake_features, rowvar=False)
    
    # Compute the square of the Euclidean distance between the mean vectors
    ssdiff = np.sum((mu1 - mu2) ** 2)
    # Compute the square root term of the covariance matrices: (Σ_r Σ_f)^(1/2)
    covmean = linalg.sqrtm(sigma1.dot(sigma2))  # Takes a long time
    # If the result contains complex numbers, take the real part
    if np.iscomplexobj(covmean):
        covmean = covmean.real

    # Compute the final FID score
    fid = ssdiff + np.trace(sigma1 + sigma2 - 2 * covmean)
    return fid
```

Run `python ddpm/metrics.py` to compute the IS score and the FID score. We use the trained diffusion model to generate 10000 images. We use the CIFAR-10 dataset as the real image dataset. Then we compute the IS score and the FID score.

We cannot compute IS and FID from a single image. But we can look directly at the images from two models with different IS and FID scores.
Below are the images from the simplified U-Net model used in this project (epochs=2000, IS=1.12, FID=41.63) and from the U-Net model with the attention structure from the original DDPM paper (epochs=2000, IS=1.17, FID=14.10). Both were trained in this project's training framework, for 200 and 2000 epochs respectively.

<center>
    <img style="border-radius: 0.3125em;
    box-shadow: 0 2px 4px 0 rgba(34,36,38,.12),0 2px 10px 0 rgba(34,36,38,.08);" 
    src="/images/tinydiffusion/fig/unet-200.webp" alt="Sample images from SimpleUnet after 200 epochs" width="1200" height="800">
    <br>
    <div style="color:orange; border-bottom: 1px solid #d9d9d9;
    display: inline-block;
    color: #999;
    padding: 2px;">SimpleUnet 200 epochs</div>
</center>

<center>
    <img style="border-radius: 0.3125em;
    box-shadow: 0 2px 4px 0 rgba(34,36,38,.12),0 2px 10px 0 rgba(34,36,38,.08);" 
    src="/images/tinydiffusion/fig/attn-200.webp" alt="Sample images from AttentionUnet after 200 epochs" width="1200" height="800">
    <br>
    <div style="color:orange; border-bottom: 1px solid #d9d9d9;
    display: inline-block;
    color: #999;
    padding: 2px;">AttentionUnet 200 epochs</div>
</center>

<center>
    <img style="border-radius: 0.3125em;
    box-shadow: 0 2px 4px 0 rgba(34,36,38,.12),0 2px 10px 0 rgba(34,36,38,.08);" 
    src="/images/tinydiffusion/fig/unet.webp" alt="Sample images from SimpleUnet after 2000 epochs" width="1200" height="800">
    <br>
    <div style="color:orange; border-bottom: 1px solid #d9d9d9;
    display: inline-block;
    color: #999;
    padding: 2px;">SimpleUnet 2000 epochs</div>
</center>

<center>
    <img style="border-radius: 0.3125em;
    box-shadow: 0 2px 4px 0 rgba(34,36,38,.12),0 2px 10px 0 rgba(34,36,38,.08);" 
    src="/images/tinydiffusion/fig/attn.webp" alt="Sample images from AttentionUnet after 2000 epochs" width="1200" height="800">
    <br>
    <div style="color:orange; border-bottom: 1px solid #d9d9d9;
    display: inline-block;
    color: #999;
    padding: 2px;">AttentionUnet 2000 epochs</div>
</center>

The images show that as training progresses and model performance improves, models with a higher IS score and a lower FID score produce images with clearer distinguishable classes. Their details are also closer to the images in the real CIFAR-10 dataset.
