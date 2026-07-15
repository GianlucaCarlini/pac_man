import torch
import torch.nn as nn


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


class Downsample(nn.Module):
    def __init__(
        self, in_channels, out_channels, downsample_factor, *args, **kwargs
    ) -> None:
        """Downsampling block. PixelUnshuffle followed by a 1x1 convolution.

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
            in_channels=in_channels * downsample_factor**2,
            out_channels=out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
        )
        self.downsample = nn.PixelUnshuffle(downscale_factor=downsample_factor)

    def forward(self, x):
        x = self.downsample(x)
        x = self.conv(x)

        return x
