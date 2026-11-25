import torch
from redcnn import RED_CNN


def test_output_shape():
    model = RED_CNN()
    x = torch.rand(1, 1, 55, 55)

    with torch.no_grad():
        y = model(x)

    assert y.shape == x.shape