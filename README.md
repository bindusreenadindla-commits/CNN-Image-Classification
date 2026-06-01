"COMPANY*: CODTECH IT SOLUTIONS

*NAME*: NADINDLA BINDU SREE 

"INTERN ID*: CTIS8695

"DOMAIN*: MACHINE LEARNING 

*DURATION: 8 WEEEKS

MENTOR*: NEELA SANTOSH

# CNN-Image-Classification
This project focuses on developing an image classification system using a Convolutional Neural Network (CNN) implemented with TensorFlow and Keras. Image classification is a fundamental task in computer vision where a model is trained to identify and categorize images into predefined classes. CNNs are among the most effective deep learning architectures for image-related tasks because they automatically learn visual features from raw image data without requiring manual feature extraction.
The project uses the CIFAR-10 dataset, a widely used benchmark dataset for image classification. The dataset contains 60,000 color images of size 32×32 pixels divided into ten categories: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, and truck. Out of these images, 50,000 are used for training and 10,000 for testing. The variety of image categories makes the dataset suitable for evaluating the performance of deep learning models.
The first step in the project involves loading the CIFAR-10 dataset using TensorFlow's built-in utilities. Before training the model, the images are preprocessed by normalizing pixel values from the range 0–255 to a range of 0–1. This normalization process helps the neural network train more efficiently by ensuring that all input features are on a similar scale. Proper preprocessing improves convergence speed and contributes to better model performance.
The CNN architecture consists of multiple layers designed to extract and learn image features. The first convolutional layer applies filters to detect low-level features such as edges, corners, and textures. This is followed by a max-pooling layer, which reduces the spatial dimensions of the feature maps while preserving important information. Pooling helps decrease computational requirements and reduces the risk of overfitting.
A second convolutional layer is used to capture more complex patterns and object structures from the images. Another max-pooling layer follows to further reduce dimensionality and improve efficiency. The extracted feature maps are then flattened into a one-dimensional vector, allowing them to be processed by fully connected layers. A dense layer with ReLU activation learns relationships between the extracted features, while the final output layer uses the softmax activation function to classify images into one of the ten categories.
The model is compiled using the Adam optimizer and sparse categorical cross-entropy loss function. Adam is a popular optimization algorithm because it combines the advantages of adaptive learning rates and momentum-based updates, enabling faster and more stable training. Sparse categorical cross-entropy is suitable for multi-class classification problems where class labels are represented as integers.
During training, the model learns patterns from the training dataset by adjusting its weights through backpropagation. The training process is performed over multiple epochs, allowing the network to gradually improve its predictions. Validation data is used to monitor the model's performance on unseen samples during training and to detect potential overfitting.
