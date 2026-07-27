import torch
import torch.nn as nn
import torch.nn.functional as F


def get_2d_sines_cosines(
    channels: int, height: int, width: int, device: torch.device
) -> torch.Tensor:
    """
    Generates a 2D sinusoidal positional encoding of shape (1, height * width, channels).

    Half the channels encode the Y dimension, and half encode the X dimension.
    """
    assert (
        channels % 4 == 0
    ), "Channels must be divisible by 4 for 2D sinusoidal encodings (X/Y * sin/cos)."

    # 1. Allocate channels: C_half for Y, C_half for X
    c_half = channels // 2

    # Frequency scaling factor following standard Transformer formula
    omega = torch.arange(c_half // 2, dtype=torch.float32, device=device)
    omega = 1.0 / (10000 ** (omega / (c_half // 2)))

    # 2. Grid coordinates for Y and X
    pos_y = torch.arange(height, dtype=torch.float32, device=device)
    pos_x = torch.arange(width, dtype=torch.float32, device=device)

    # 3. Outer products: position * frequencies
    out_y = torch.einsum("m,d->md", pos_y, omega)  # (H, c_half//2)
    out_x = torch.einsum("n,d->nd", pos_x, omega)  # (W, c_half//2)

    # 4. Compute sine and cosine terms
    emb_y = torch.cat([torch.sin(out_y), torch.cos(out_y)], dim=-1)  # (H, c_half)
    emb_x = torch.cat([torch.sin(out_x), torch.cos(out_x)], dim=-1)  # (W, c_half)

    # 5. Expand grid to (H, W, C)
    emb_y = emb_y.unsqueeze(1).repeat(1, width, 1)  # (H, W, c_half)
    emb_x = emb_x.unsqueeze(0).repeat(height, 1, 1)  # (H, W, c_half)

    # Combine Y and X channels -> (H, W, C)
    pos_emb = torch.cat([emb_y, emb_x], dim=-1)

    # Flatten spatial grid -> (1, H*W, C)
    pos_emb = pos_emb.view(1, height * width, channels)
    return pos_emb


class ResidualBlock(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        activation=None,
        reduction=4,
        dropout=0.0,
        kernel_size=3,
        padding=1,
    ):
        super(ResidualBlock, self).__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.activation = activation
        self.reduction = reduction
        self.dropout = dropout
        self.kernel_size = kernel_size
        self.padding = padding

        self.bottleneck_channels = in_channels // reduction

        if activation is None:
            self.bottleneck_activation = nn.ReLU(inplace=True)
            self.final_activation = nn.ReLU(inplace=True)
        else:
            self.bottleneck_activation = activation
            self.final_activation = activation

        self.conv1 = nn.Conv2d(
            in_channels, self.bottleneck_channels, kernel_size=1, stride=1, padding=0
        )

        self.gn1 = nn.GroupNorm(num_groups=1, num_channels=self.bottleneck_channels)

        self.conv2 = nn.Conv2d(
            self.bottleneck_channels,
            self.bottleneck_channels,
            kernel_size=kernel_size,
            stride=1,
            padding=self.padding,
        )

        self.gn2 = nn.GroupNorm(num_groups=1, num_channels=self.bottleneck_channels)

        self.conv3 = nn.Conv2d(
            self.bottleneck_channels,
            out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
        )

        self.gn3 = nn.GroupNorm(num_groups=1, num_channels=out_channels)

        if self.in_channels != self.out_channels:
            self.projection = nn.Conv2d(
                in_channels, out_channels, kernel_size=1, stride=1, padding=0
            )
        else:
            self.projection = None

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        residual = x

        x = self.conv1(x)
        x = self.gn1(x)

        x = self.conv2(x)
        x = self.gn2(x)

        x = self.bottleneck_activation(x)

        x = self.conv3(x)
        x = self.gn3(x)

        if self.projection is not None:
            residual = self.projection(residual)

        x += residual
        x = self.final_activation(x)

        if self.dropout.p > 0:
            x = self.dropout(x)

        return x


class ResidualLayer(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        num_blocks,
        *args,
        **kwargs,
    ):
        super(ResidualLayer, self).__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_blocks = num_blocks

        self.residual_blocks = nn.ModuleList()

        for i in range(num_blocks):
            self.residual_blocks.append(
                ResidualBlock(
                    in_channels=self.in_channels,
                    out_channels=self.in_channels,
                    *args,
                    **kwargs,
                )
            )

        if self.in_channels != self.out_channels:
            self.projection = nn.Conv2d(
                in_channels, out_channels, kernel_size=1, stride=1, padding=0
            )
        else:
            self.projection = None

    def forward(self, x):
        for block in self.residual_blocks:
            x = block(x)

        if self.projection is not None:
            x = self.projection(x)

        return x


class SpatialAttentionPooling(nn.Module):
    def __init__(self, channels):
        super(SpatialAttentionPooling, self).__init__()
        self.channels = channels

        # initialize our query vector
        self.query = nn.Parameter(torch.zeros(1, channels), requires_grad=True)
        nn.init.normal_(self.query, std=(1.0 / (channels**0.5)))

        self.k_proj = nn.Linear(channels, channels)
        self.v_proj = nn.Linear(channels, channels)

        self.out_proj = nn.Linear(channels, channels)

        self._cached_shape = None
        self._cached_pos_enc = None

    def _get_pos_enc(self, H: int, W: int, device: torch.device) -> torch.Tensor:
        # Recompute ONLY if H, W, or device changed
        if self._cached_shape != (H, W) or self._cached_pos_enc.device != device:
            self._cached_shape = (H, W)
            self._cached_pos_enc = get_2d_sines_cosines(
                channels=self.channels, height=H, width=W, device=device
            )
        return self._cached_pos_enc

    def forward(self, x):

        B, C, H, W = x.shape

        N = H * W

        flat_x = x.view(B, C, N).permute(0, 2, 1)  # (B, N, C)

        pos_emb = self._get_pos_enc(H, W, x.device)  # (1, N, C)

        flat_x = flat_x + pos_emb  # (B, N, C)

        k = self.k_proj(flat_x)  # (B, N, C)
        v = self.v_proj(flat_x)  # (B, N, C)

        q = self.query.expand(B, -1, -1)  # (B, 1, C)

        attn_weights = torch.bmm(q, k.transpose(1, 2)) / (C**0.5)  # (B, 1, N)
        attn_weights = F.softmax(attn_weights, dim=-1)  # (B, 1, N)

        pooled = torch.bmm(attn_weights, v)  # (B, 1, C)
        pooled = self.out_proj(pooled)  # (B, 1, C)

        return pooled


class SpatialMHAPooling(nn.Module):
    def __init__(
        self,
        channels,
        actions,
        out_channels=None,
        num_heads=4,
    ):
        super(SpatialMHAPooling, self).__init__()
        self.channels = channels
        if out_channels is not None:
            self.out_channels = out_channels
        else:
            self.out_channels = 1
        self.num_heads = num_heads

        self.actions = actions

        # initialize our query vector
        self.query = nn.Parameter(
            torch.zeros(self.actions, self.channels), requires_grad=True
        )
        nn.init.normal_(self.query, std=(1.0 / (self.channels**0.5)))

        self.mha = nn.MultiheadAttention(
            embed_dim=self.channels,
            num_heads=num_heads,
            batch_first=True,
        )

        self.out_proj = nn.Linear(self.channels, self.out_channels)

        self._cached_shape = None
        self._cached_pos_enc = None

    def _get_pos_enc(self, H: int, W: int, device: torch.device) -> torch.Tensor:
        # Recompute ONLY if H, W, or device changed
        if self._cached_shape != (H, W) or self._cached_pos_enc.device != device:
            self._cached_shape = (H, W)
            self._cached_pos_enc = get_2d_sines_cosines(
                channels=self.channels, height=H, width=W, device=device
            )
        return self._cached_pos_enc

    def forward(self, x):

        B, C, H, W = x.shape

        N = H * W

        flat_x = x.view(B, C, N).permute(0, 2, 1)  # (B, N, C)

        pos_emb = self._get_pos_enc(H, W, x.device)  # (1, N, C)

        flat_x = flat_x + pos_emb  # (B, N, C)

        q = self.query.expand(B, -1, -1)  # (B, actions, C)

        attn_output, _ = self.mha(query=q, key=flat_x, value=flat_x)

        pooled = attn_output.squeeze(1)  # (B, classes, C)

        pooled = self.out_proj(pooled)  # (B, classes, out_channels)

        return pooled


class Downsample(nn.Module):
    def __init__(
        self, in_channels, out_channels, downsample_factor, *args, **kwargs
    ) -> None:
        """Downsampling block.

        Args:
            in_channels (int): Number of input channels.
            out_channels (int): Number of output channels.
            downsample_factor (int): Downsampling factor.
        """
        super().__init__(*args, **kwargs)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.downsample_factor = downsample_factor

        self.conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=downsample_factor,
            stride=downsample_factor,
            padding=0,
        )

    def forward(self, x):
        x = self.conv(x)

        return x


class RandomShiftsAug(nn.Module):
    def __init__(self, pad):
        super().__init__()
        self.pad = pad

    def forward(self, x):

        if x.dtype == torch.uint8:
            x = x.to(dtype=torch.float32) / 255.0

        n, c, h, w = x.size()
        assert h == w
        padding = tuple([self.pad] * 4)
        x = F.pad(x, padding, "replicate")
        eps = 1.0 / (h + 2 * self.pad)
        arange = torch.linspace(
            -1.0 + eps, 1.0 - eps, h + 2 * self.pad, device=x.device, dtype=x.dtype
        )[:h]
        arange = arange.unsqueeze(0).repeat(h, 1).unsqueeze(2)
        base_grid = torch.cat([arange, arange.transpose(1, 0)], dim=2)
        base_grid = base_grid.unsqueeze(0).repeat(n, 1, 1, 1)

        shift = torch.randint(
            0, 2 * self.pad + 1, size=(n, 1, 1, 2), device=x.device, dtype=x.dtype
        )
        shift *= 2.0 / (h + 2 * self.pad)

        grid = base_grid + shift
        return F.grid_sample(x, grid, padding_mode="zeros", align_corners=False)
