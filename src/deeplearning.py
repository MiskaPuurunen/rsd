#CNN

import torch
from torch import nn



def conv_block(in_ch, out_ch, dropout):

    return nn.Sequential(
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
        nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
    )


class TrafficSignCNN(nn.Module):

    def __init__(self, num_classes=43, dropout_conv=0.2, dropout_fc=0.5):
        super().__init__()

        self.features = nn.Sequential(

            conv_block(3, 32, dropout_conv),
        )

        self.classifier = nn.Sequential(
            nn.ReLU(),
            nn.Dropout(dropout_fc),
            nn.Linear(256, num_classes)
        )



    def forward(self, x):
        return self.classifier(self.features(x))

def count_paras(deeplearning):
    return sum(p.numel() for p in deeplearning.parameters() if p.requires_grad)



if __name__ == "__main__":

    m = TrafficSignCNN()

    out = m(torch.randn(8, 3, 32, 32))

    print(m)

    print(tuple(out.shape))

    print(count_paras(m))