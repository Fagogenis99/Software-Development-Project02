"""
A unified module to parse data from various libraries with no manual parsing needed

"""
import numpy as np
from pathlib import Path

# MNIST loading with torchvision
#this function loads mnist dataset from torchvision library and returns array shape : (60000, 784)

def load_mnist(root, normalize = False):
    import torchvision
    from torchvision import transforms

    root = Path(root)
    root.mkdir(exist_ok=True, parents=True)

    dataset = torchvision.datasets.MNIST(
        root = str(root),
        train = True,
        download = True, 
        transform = transforms.ToTensor() # Convert PIL image to tensor
    )
    
    x = [] #empty list 

    for i in range(len(dataset)):
        image, _ = dataset[i] #get image and label
        i.append(image.view(-1).numpy()) #flatten image and convert to numpy array

    x = np.array(x, dtype=np.float32) #convert list to numpy array

    if not normalize:
        x = x * 255.0 #scale to [0, 255]
    
    return x

# SIFT DATASET loading #todo