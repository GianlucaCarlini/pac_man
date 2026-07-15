import torch
import torch.nn as nn
import torch.nn.functional as F
from modules.blocks import ResidualBlock, ResidualLayer, Downsample


class DQN(nn.Module):
    def __init__(
        self,
        input_shape,
        num_actions,
        embed_dim=32,
        channel_multipliers=[1, 2, 4, 8],
        kernel_size=3,
    ):
        super(DQN, self).__init__()
        self.input_shape = input_shape
        self.num_actions = num_actions
        self.embed_dim = embed_dim
        self.channel_multipliers = channel_multipliers

        # Define the convolutional layers
        self.conv_layers = nn.ModuleList()
        in_channels = input_shape[0]
        for multiplier in channel_multipliers:
            out_channels = embed_dim * multiplier
            self.conv_layers.append(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=kernel_size,
                    stride=1,
                    padding=1,
                )
            )
            self.conv_layers.append(nn.Dropout(p=0.2))
            self.conv_layers.append(nn.ReLU())
            # self.conv_layers.append(nn.BatchNorm2d(out_channels))
            self.conv_layers.append(
                nn.Conv2d(
                    in_channels=out_channels,
                    out_channels=out_channels,
                    kernel_size=2,
                    stride=2,
                    padding=0,
                )
            )
            in_channels = out_channels

        final_shape_w = input_shape[1] // (2 ** len(channel_multipliers))
        final_shape_h = input_shape[2] // (2 ** len(channel_multipliers))

        self.fc = nn.Linear(final_shape_w * final_shape_h * in_channels, num_actions)

    def forward(self, x):
        for layer in self.conv_layers:
            x = layer(x)
        # x = torch.mean(x, dim=[2, 3])  # Global average pooling
        x = x.view(x.size(0), -1)  # Flatten
        return self.fc(x)


class ResidualDQN(nn.Module):
    def __init__(
        self,
        input_channels,
        num_actions,
        embed_dim=32,
        channel_multipliers=[1, 2, 4, 8],
        kernel_size=3,
        blocks=[2, 2, 2, 2],
        final_activation=nn.Identity(),
        dropout=0.1,
        *args,
        **kwargs,
    ):
        super(ResidualDQN, self).__init__()
        self.input_channels = input_channels
        self.num_actions = num_actions
        self.embed_dim = embed_dim
        self.channel_multipliers = channel_multipliers
        self.kernel_size = kernel_size
        self.blocks = blocks
        self.final_activation = final_activation
        self.dropout = dropout

        self.stem_conv = nn.Conv2d(
            in_channels=input_channels,
            out_channels=embed_dim,
            kernel_size=2,
            stride=2,
            padding=0,
        )

        self.residual_layers = nn.ModuleList()

        for i, blocks in enumerate(self.blocks):
            in_channels = self.embed_dim * self.channel_multipliers[i]
            out_channels = (
                self.embed_dim * self.channel_multipliers[i + 1]
                if i < len(self.channel_multipliers) - 1
                else self.embed_dim * self.channel_multipliers[i]
            )

            self.residual_layers.append(
                nn.ModuleList(
                    [
                        ResidualLayer(
                            in_channels=in_channels,
                            out_channels=in_channels,
                            num_blocks=blocks,
                            kernel_size=self.kernel_size,
                            dropout=self.dropout,
                            *args,
                            **kwargs,
                        ),
                        Downsample(
                            in_channels=in_channels,
                            out_channels=out_channels,
                            downsample_factor=2,
                        ),
                    ]
                )
            )

        self.head = nn.Linear(
            self.embed_dim * self.channel_multipliers[-1], self.num_actions
        )

    def forward(self, x):
        x = self.stem_conv(x)

        for residual_layer, downsample in self.residual_layers:
            x = residual_layer(x)
            x = downsample(x)

        x = torch.mean(x, dim=[2, 3])  # Global average pooling
        x = x.view(x.size(0), -1)  # Flatten
        x = self.head(x)
        x = self.final_activation(x)
        return x
