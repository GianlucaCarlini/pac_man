import torch
import torch.nn as nn
import torch.nn.functional as F
from modules.blocks import ResidualLayer, Downsample, SpatialMHAPooling, RandomShiftsAug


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
        input_shape,
        num_actions,
        classes=None,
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
        self.input_shape = input_shape
        self.input_channels = self.input_shape[0]
        self.num_actions = num_actions
        self.classes = classes
        self.embed_dim = embed_dim
        self.channel_multipliers = channel_multipliers
        self.kernel_size = kernel_size
        self.blocks = blocks
        self.final_activation = final_activation
        self.dropout = dropout

        self.initial_conv = nn.Conv2d(
            in_channels=self.input_channels,
            out_channels=embed_dim,
            kernel_size=2,
            stride=2,
            padding=0,
        )

        self.residual_layers = nn.ModuleList()

        for i, num_blocks in enumerate(self.blocks):
            in_channels = self.embed_dim * self.channel_multipliers[i]
            is_last_layer = i == len(self.blocks) - 1
            out_channels = (
                self.embed_dim * self.channel_multipliers[i + 1]
                if i < len(self.channel_multipliers) - 1
                else self.embed_dim * self.channel_multipliers[i]
            )

            downsample_layer = (
                nn.Identity()
                if is_last_layer
                else Downsample(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    downsample_factor=2,
                )
            )

            self.residual_layers.append(
                nn.ModuleList(
                    [
                        ResidualLayer(
                            in_channels=in_channels,
                            out_channels=in_channels,
                            num_blocks=num_blocks,
                            kernel_size=self.kernel_size,
                            dropout=self.dropout,
                            *args,
                            **kwargs,
                        ),
                        downsample_layer,
                    ]
                )
            )

        self.out_channels = out_channels

        final_shape_w = input_shape[1] // (2 ** len(channel_multipliers))
        final_shape_h = input_shape[2] // (2 ** len(channel_multipliers))

        # self.attention_pool = SpatialMHAPooling(channels=out_channels, num_heads=8)

        if self.classes is not None:
            self.out_neurons = self.classes * self.num_actions
        else:
            self.out_neurons = self.num_actions

        self.pre_head = nn.Linear(out_channels * final_shape_w * final_shape_h, 512)

        self.head = nn.Linear(512, self.out_neurons)

    def forward(self, x):
        x = self.initial_conv(x)
        x = F.relu(x)

        for residual_layer, downsample in self.residual_layers:
            x = residual_layer(x)
            x = downsample(x)

        # x = self.attention_pool(x)

        x = x.view(x.size(0), -1)  # Flatten

        x = self.pre_head(x)
        x = F.relu(x)
        x = self.head(x)

        if self.classes is not None:
            # Reshape to (batch_size, num_actions, classes)
            x = x.view(x.size(0), self.num_actions, self.classes)

        x = self.final_activation(x)
        return x


class PoolDQN(ResidualDQN):
    def __init__(
        self,
        input_shape,
        num_actions,
        classes=None,
        embed_dim=32,
        num_heads=8,
        channel_multipliers=[1, 2, 4, 8],
        kernel_size=3,
        blocks=[2, 2, 2, 2],
        final_activation=nn.Identity(),
        dropout=0.1,
        *args,
        **kwargs,
    ):
        super(PoolDQN, self).__init__(
            input_shape=input_shape,
            num_actions=num_actions,
            classes=classes,
            embed_dim=embed_dim,
            channel_multipliers=channel_multipliers,
            kernel_size=kernel_size,
            blocks=blocks,
            final_activation=final_activation,
            dropout=dropout,
            *args,
            **kwargs,
        )

        self.num_heads = num_heads

        self.attention_pool = SpatialMHAPooling(
            channels=self.out_channels,
            actions=self.num_actions,
            num_heads=self.num_heads,
            out_channels=self.classes,
        )  # returns (B, num_actions, classes)

    def forward(self, x):

        # Expects uint8 [0-255] or float32 [0.0-1.0]
        if x.dtype == torch.uint8:
            x = x.to(dtype=torch.float32) / 255.0

        x = self.initial_conv(x)
        x = F.relu(x)

        for residual_layer, downsample in self.residual_layers:
            x = residual_layer(x)
            x = downsample(x)

        x = self.attention_pool(x)  # (B, num_actions, classes)

        # if self.classes is None, we can flatten the output to (B, num_actions)
        if self.classes is None:
            x = x.view(x.size(0), -1)  # Flatten to (B, num_actions)

        x = self.final_activation(x)
        return x
