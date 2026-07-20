clc; clear; close all;

%% Prepares the images
image_path = fullfile(pwd, "17flowers");
image_dataset = imageDatastore(image_path, ...
    "IncludeSubfolders", true, ...
    "LabelSource", "foldernames", ...
    "ReadFcn", @(filename) imresize(imread(filename), [256, 256]));

% Split into training (80%) and validation (20%) data
[training_set, validation_set] = splitEachLabel(image_dataset, 0.8, "randomized");

augmenter = imageDataAugmenter( ...
    "RandRotation", [-15, 15], ...  % Random rotation between -15° and 15°
    "RandXReflection", true, ...    % Random horizontal flipping
    "RandXTranslation", [-10, 10], ... % Random horizontal shift
    "RandYTranslation", [-10, 10]); % Random vertical shift

augmented_training_set = augmentedImageDatastore([256 256 3], training_set, "DataAugmentation", augmenter);


%% CNN Settings
image_size = [256 256 3];
filter_size = 3; % 3 = 3x3
pooling_size = 2; % 2 = 2x2


%% Building CNN Layers
function layer_block = convolution_layer(filter_size, feature_map)
    layer_block = [
        convolution2dLayer(filter_size, feature_map)
        batchNormalizationLayer
        reluLayer
        ];
end

layer64 = convolution_layer(filter_size, 64);
layer128 = convolution_layer(filter_size, 128);
layer256 = convolution_layer(filter_size, 256);
layer512 = convolution_layer(filter_size, 512);

layers = [
    imageInputLayer(image_size)
    
    layer64
    maxPooling2dLayer(pooling_size, "Stride", pooling_size)

    layer64
    maxPooling2dLayer(pooling_size, "Stride", pooling_size)

    layer64
    maxPooling2dLayer(pooling_size, "Stride", pooling_size)

    layer128
    maxPooling2dLayer(pooling_size, "Stride", pooling_size)

    layer256
    maxPooling2dLayer(pooling_size, "Stride", pooling_size)

    layer512
    maxPooling2dLayer(pooling_size, "Stride", pooling_size)
    
    fullyConnectedLayer(numel(unique(image_dataset.Labels))) % Calculates the number of labels which is  17
    softmaxLayer
    classificationLayer
    ];


%% Training Settings
options = trainingOptions("sgdm", ...
    "InitialLearnRate", 0.01, ...
    "MaxEpochs", 30, ...
    "ValidationData", validation_set, ...
    "ValidationFrequency", 15, ...
    "Verbose", false, ...
    "L2Regularization", 0.0005, ...
    "Plots", "training-progress");

%% Training the Network
net = trainNetwork(augmented_training_set, layers, options);

y_pred = classify(net, validation_set);
y_validation = validation_set.Labels;
accuracy = mean(y_pred == y_validation)

save("trainedClassifier.mat", "net")