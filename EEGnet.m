function [layers, options] = EEGnet(inputSize,nrClasses,srate)
%EEGNET defines the neural networks structure for EEGnet classifier
% Source: https://github.com/vlawhern/arl-eegmodels/blob/master/EEGModels.py
% Inputs:
%  - inputSize  [nrChannels, nrSamples, 1 ...]
%  - nrClasses 
%  - srate - sample rate
% Output:
%  - layers - NN layer defintion
%  - options - default options
%
% Author: Peter Rogelj, University of Primorska, Slovenia, peter.rogelj@upr.si

nrChannels = inputSize(1); 
nrSamples =  inputSize(2); 
% nrClasses = numel(eventTypes);

F1=8;
D=2;
F2= F1*D; %16
KernelLength=64*srate/128; % 64 samples for 128hz srate, else scale

layers = [
    imageInputLayer([nrChannels nrSamples 1],"Name","imageinput","Normalization","none")
    convolution2dLayer([1 KernelLength],F1,"Name","L1-Time-conv")
    batchNormalizationLayer("Name","batchnormL1")
    groupedConvolution2dLayer([nrChannels 1],D,"channel-wise","Name","groupedconv")
    batchNormalizationLayer("Name","batchnormL1a")
    eluLayer(1,"Name","L1-elu")
    averagePooling2dLayer([1 4],"Name","L1-avgpool2d","Stride",[1 4])
    dropoutLayer(0.5,"Name","dropoutL1")
    %convolution2dLayer([1 16],F2,"Name","B2-conv","Padding","same")
    groupedConvolution2dLayer([1, 16], 1, 'channel-wise', 'Padding', 'same', 'Name', 'SeparableConv2D');
    convolution2dLayer(1, F2, 'Name', 'SeparableConv2D-2');
    batchNormalizationLayer("Name","batchnormB2")
    eluLayer(1,"Name","B2-elu")
    averagePooling2dLayer([1 8],"Name","avgpool2d","Stride",[1 8])
    dropoutLayer(0.5,"Name","dropoutB2")
    flattenLayer("Name","flatten")
    fullyConnectedLayer(nrClasses,"Name","fc")
    softmaxLayer("Name","softmax")
    classificationLayer("Name","classoutput")];

options = trainingOptions(...
    'adam', ... % stochastic gradient descent 'sgdm', 'adam'
    'Shuffle','every-epoch', ...  % Shuffle the training data before each training epoch, and shuffle the validation data before each network validation.
    ...%'InitialLearnRate',0.01, ... % The default value is 0.01 for the 'sgdm' solver and 0.001 for the 'rmsprop' and 'adam' solvers.
    'MaxEpochs',10, ...
    ... %'ValidationData',{testEpochs,testClasses}, ... % define later when used.
    'miniBatchSize', 50,... 
    'Verbose',true, ... % false
    'Plots', 'training-progress'...% 'training-progress', 'none'
    );

end
