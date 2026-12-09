# Deep Learning Classifier (DP Toolbox)

DP Toolbox is a desktop application for comparing image classifiers with TensorFlow and Keras. Use it to train on labelled image folders, inspect learning curves and see which classes the model confuses. The repository includes an example with four labelled MRI image folders and a saved MobileNet run.

## Installation status

The current NumPy pin requires Python 3.12 or later. Dependency resolution succeeds on Windows with Python 3.12, but the resolved Keras 3.16.0 package omits the `RegNetX004` and `ResNetRS50` exports that the application imports at startup. The existing Python 3.10/3.11 CI jobs also fail to install the pinned dependencies. The committed [MobileNet example output](Output/fig) can be explored while the compatibility issue is open.

## Application entry point

From a clone of this repository, create and activate a Python virtual environment with Tk support. Run these commands from the repository root in a graphical desktop session.

```sh
python -m pip install -r requirements.txt
python DP-Toolbox.py
```

The [requirements file](requirements.txt) lists the pinned packages. The model constructors request ImageNet weights, so the first run for a given model may download weights.

## Try one comparison

1. Inspect [Data](Data). Each immediate subfolder is a class, and the folder name supplies the label. For your own data, prepare the same layout in a separate working copy. Keep images from a single patient together when preparing an independent evaluation set.
2. Select one architecture to start, such as MobileNet. Choose an image size, batch size and validation fraction. The program builds its training and validation subsets from the same directory using the selected fraction and a fixed seed.
3. Choose the training options and outputs, then run the selection. Enable the confusion matrix alongside the classification report because both use the same validation predictions.
4. Compare the saved learning curves and confusion matrix in [Output/fig](Output/fig). Rows in the matrix are true classes and columns are predicted classes. Inspect [Output/model](Output/model) for the example exported model files. Use a fresh working copy to preserve a previous run with the same model name.

The reported metrics describe the validation subset of this image collection. Clinical evaluation requires an independently held-out patient cohort.

## Model catalogue

The interface includes the following architecture variants.

- Xception
- VGG16
- VGG19
- ResNet50
- ResNet50 V2
- ResNetRS50
- ResNet101
- ResNet101 V2
- ResNetRS101
- ResNet152
- ResNet152 V2
- ResNetRS152
- ResNetRS200
- ResNetRS270
- ResNetRS350
- ResNetRS420
- InceptionV3
- InceptionResNet V2
- MobileNet
- MobileNet V2
- MobileNet V3 Small
- MobileNet V3 Large
- DenseNet 121
- DenseNet 169
- DenseNet 201
- NASNetMobile
- NASNetLarge
- EfficientNet B0
- EfficientNet B0 V2
- EfficientNet B1
- EfficientNet B1 V2
- EfficientNet B2
- EfficientNet B2 V2
- EfficientNet B3
- EfficientNet B3 V2
- EfficientNet B4
- EfficientNet B5
- EfficientNet B6
- EfficientNet B7
- EfficientNet V2 Small
- EfficientNet V2 Medium
- EfficientNet V2 Large
- ConvNeXtTiny
- ConvNeXtSmall
- ConvNeXtBase
- ConvNeXtLarge
- ConvNeXtXLarge
- RegNetX002
- RegNetY002
- RegNetX004
- RegNetY004
- RegNetX006
- RegNetY006
- RegNetX008
- RegNetY008
- RegNetX016
- RegNetY016
- RegNetX032
- RegNetY032
- RegNetX040
- RegNetY040
- RegNetX064
- RegNetY064
- RegNetX080
- RegNetY080
- RegNetX120
- RegNetY120
- RegNetX160
- RegNetY160
- RegNetX320
- RegNetY320

## Development notes

The original roadmap lists data processing improvements, data augmentation, Keras tuning and model explainability as areas for further work.

## License

The project's code is licensed under the [Apache License 2.0](LICENSE). Check the source and applicable terms of images and pretrained weights before redistributing them.
