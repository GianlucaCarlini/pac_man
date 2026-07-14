import torch
import torch.nn as nn
import torch.nn.functional as F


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
            self.conv_layers.append(nn.BatchNorm2d(out_channels))
            self.conv_layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            in_channels = out_channels

        # we will do a global average pooling to reduce the spatial dimensions to 1x1
        # so the output of the conv layers will be (batch_size, out_channels)
        # the final fully connected layer will thus have input size equal to the last out_channels
        self.fc = nn.Linear(out_channels, num_actions)

    def forward(self, x):
        for layer in self.conv_layers:
            x = layer(x)
        x = torch.mean(x, dim=[2, 3])  # Global average pooling
        x = x.view(x.size(0), -1)  # Flatten
        return self.fc(x)
