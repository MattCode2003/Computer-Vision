clc; clear; close all;

%% Load Data
% Gets all the data locations
data_directory = fullfile("daffodilSeg/");
image_directory = fullfile(data_directory, "ImagesRsz256");
ground_truth_directory = fullfile(data_directory, "LabelsRsz256");

% Stores the images in an imageDataStore
image_dataset = imageDatastore(image_directory);

% Sets up the groundtruth labels
class_names = ["flower", "background"];
pixel_label_ID = [1, 3];


% Creates a groundtruth label datastore and combines it with the image
% datastore
ground_truth_dataset = pixelLabelDatastore(ground_truth_directory, class_names, pixel_label_ID);
datastore = combine(image_dataset, ground_truth_dataset);

% C = readimage(ground_truth_dataset, 1);
% C(5, 5)
% 
% % I = readimage(image_dataset, 1);
% % B = labeloverlay(I, C);
% % imshow(B)

image_size = [256 256 3];
number_of_classes = numel(class_names);

%% Sets up the CNN
% lgraph = unetLayers(image_size, number_of_classes);
% lgraph = segnetLayers(image_size, number_of_classes, 'vgg16');
lgraph = deeplabv3plusLayers(image_size, number_of_classes, 'resnet18');  

options = trainingOptions('adam', ...
    'InitialLearnRate', 0.0001, ...
    'MaxEpochs', 20, ...
    'MiniBatchSize', 8, ...
    'ValidationFrequency', 5, ...
    'Verbose', true);

trainedNet = trainNetwork(datastore, lgraph, options);


testImage = readimage(image_dataset, 1);  % Load the first test image
segmentedImage = semanticseg(image_dataset, trainedNet);

% Create an overlay to visualize the segmentation result
% B = labeloverlay(testImage, segmentedImage);
% 
% % Display the overlayed image
% imshow(B);
% title('Segmentation Result');

%% Calculates Results
metrics = evaluateSemanticSegmentation(segmentedImage, ground_truth_dataset)

figure
cm = confusionchart(metrics.ConfusionMatrix.Variables, ...
    class_names, Normalization="row-normalized");
cm.Title = "Normalized Confusion Matrix (%)";

save("trainedSeg.mat", "trainedNet")