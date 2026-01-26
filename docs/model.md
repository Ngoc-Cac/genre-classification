# Specification Of Model Architecture

The `model.yml` file allows you to specify in details the architecture
of your network.

The file is divided into two main sections: the `backbone` specification and
the `head` specification.

## Backbone specification

The backbone network is intended for feature extraction purposes, rather than
producing the prediction logits. 

Schema:
- `type`: The network type, choose between `cnn` and `resnet`. Like the values
    suggest, `cnn` will use basic convolutional operations to extract the features.
    On the other hand, `resnet` will use the Bottlneck blocks to perform feature extraction. 
- `inner_channels`: A list of positive integers specifying the channel dimension
    at each layer of the network.
- `is_downsampled`: A list containing `0` (False) or `1` (True), specifying whether to
    use perform a 2x2 pooling at the corresponding layer.
- `kernel_size`: This specifies the dimension of the kernel at the corresponding layer.
    - If an integer is given, this is used for every layer. 
    - If a list of integers is given, this is used for each corresponding layer.
    - In the case of 2D convolutions, a list of two integers, or a list of these lists can be
    given. The list of two integers will be interpreted as the width and height of the kernel. 
- `stride`: (Only for `cnn`) This specifies the stride used at the corresponding layer.
    This is used in the same way as the `kernel_size` parameter.
- `padding`: (Only for `cnn`) This specifies the padding used at the corresponding layer.
    This is used similar to the parameter above.
- `activation`: The activation function used. Choose from: `relu`, `elu`, `sigmoid` or `tanh`. 
- `pooling`: The type of pooling to perform (if used). Choose from: `max` or `average`.

## Head Specification

As mentioned, this network uses the features extracted from the backbone network and perform
classification on them.

Internally, the implemented `torch.nn.Module` will first apply a Global Average Pooling layer
to the extracted feature maps and then feed the pooled feature maps to this network. 

This network is a Multi-Layer Perceptron. No other networks supported for now.

**Note**: This section is an optional specification. You can leave the section empty, in which
case, the pooled feature map will be fed into a linear layer to output the predictions. 
 

Schema:
- `hidden_dims`: A list of positive integers, indicating the dimension of each layers.
- `dropout_probs`: A list of dropout probabilities at the corresponding layer. If you do not
    want to apply Dropout, specify as 0.
- `activation`: The activation function used. Choose from: `relu`, `elu`, `sigmoid` or `tanh`. 
