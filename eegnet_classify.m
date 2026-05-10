% eegnet_classify.m
% Full pipeline for T1/T2 classification using EEGNet
%
% Steps:
%   1. Split subjects 70/30 into train and test 
%   2. Load preprocessed data, extract T1 and T2 epochs
%      - only runs 3, 7, 11 (real left/right fist)
%      - skip recordings with wrong sampling frequency
%   3. Stack epochs into arrays and label T1/T2
%   4. Train EEGNet on train subjects (or load saved model if it exists)
%   5. Test on test subjects
%   6. Report accuracy, save model only if accuracy is above threshold

addpath('C:\Users\saras\MATLAB\Projects\MASTER\toolboxes\eeglab2025.1.0');
[ALLEEG, EEG, CURRENTSET, ALLCOM] = eeglab('nogui');
clear all; close all;

preprocDir      = 'C:\Users\saras\MATLAB\Projects\MASTER\EEGnet\full_preprocessed';
splitFile       = 'C:\Users\saras\MATLAB\Projects\MASTER\EEGnet\subject_split.mat';
modelFile       = 'C:\Users\saras\MATLAB\Projects\MASTER\EEGnet\trained_eegnet.mat';
rec_numbers     = [3, 7, 11];    % real left/right fist only
nrSubjects      = 109;
epochSec        = [0 4];
FS              = 160;           % expected sampling rate
nrClasses       = 2;
saveThreshold   = 60;
expectedSamples = round(diff(epochSec) * FS);   % = 640
expectedCh      = 19;

%% 1. TRAIN/TEST SPLIT BY SUBJECT
if exist(splitFile, 'file')
    fprintf('Loading existing subject split...\n');
    load(splitFile);
else
    fprintf('Creating new subject split (70/30)...\n');
    [trainInd, testInd, ~] = dividerand(nrSubjects, 0.7, 0.3, 0);
    save(splitFile, 'trainInd', 'testInd');
end
fprintf('  Train subjects: %d  |  Test subjects: %d\n', ...
    numel(trainInd), numel(testInd));

%% 2. LOAD EPOCHS AND LABELS
fprintf('\nLoading epochs...\n');

trainX = [];
trainY = [];
testX  = [];
testY  = [];

for si = 1:nrSubjects
    isTrain = ismember(si, trainInd);
    isTest  = ismember(si, testInd);
    if ~isTrain && ~isTest, continue; end

    subX = [];
    subY = [];

    for rec_nr = rec_numbers
        fname = fullfile(preprocDir, sprintf('S%03dR%02d.mat', si, rec_nr));
        if ~exist(fname, 'file'), continue; end

        d = load(fname);

        % skip if sampling frequency is not 160Hz
        if d.EEG.srate ~= FS
            fprintf('  Skipping S%03d R%02d: wrong srate %d Hz\n', ...
                si, rec_nr, d.EEG.srate);
            continue;
        end

        % extract T1 epochs
        EEG_T1 = pop_epoch(d.EEG, {'T1'}, epochSec);
        if EEG_T1.trials > 0
            [nCh, nTp, nTr] = size(EEG_T1.data);
            if nTp == expectedSamples && nCh == expectedCh
                ep   = reshape(EEG_T1.data, nCh, nTp, 1, nTr);
                subX = cat(4, subX, ep);
                subY = [subY, ones(1, nTr)];
            else
                fprintf('  Skipping T1 S%03d R%02d: %d ch, %d samples\n', ...
                    si, rec_nr, nCh, nTp);
            end
        end

        % extract T2 epochs
        EEG_T2 = pop_epoch(d.EEG, {'T2'}, epochSec);
        if EEG_T2.trials > 0
            [nCh, nTp, nTr] = size(EEG_T2.data);
            if nTp == expectedSamples && nCh == expectedCh
                ep   = reshape(EEG_T2.data, nCh, nTp, 1, nTr);
                subX = cat(4, subX, ep);
                subY = [subY, 2*ones(1, nTr)];
            else
                fprintf('  Skipping T2 S%03d R%02d: %d ch, %d samples\n', ...
                    si, rec_nr, nCh, nTp);
            end
        end
    end

    if isempty(subX), continue; end

    if isTrain
        trainX = cat(4, trainX, subX);
        trainY = [trainY, subY];
    else
        testX = cat(4, testX, subX);
        testY = [testY, subY];
    end

    fprintf('  S%03d - %d epochs  (%s)\n', si, size(subX,4), ...
        ternary(isTrain, 'train', 'test'));
end

fprintf('\nTotal train epochs: %d  |  test epochs: %d\n', ...
    size(trainX,4), size(testX,4));

%% 3. PREPARE FOR EEGNET
trainY_cat = categorical(trainY', [1 2], {'T1','T2'});
testY_cat  = categorical(testY',  [1 2], {'T1','T2'});
inputSize  = [size(trainX,1), size(trainX,2), 1];

fprintf('\nInput size to EEGNet: [%d x %d x %d]\n', ...
    inputSize(1), inputSize(2), inputSize(3));
fprintf('Classes: T1 (left fist) vs T2 (right fist)\n');

%% 4. TRAIN OR LOAD MODEL
if exist(modelFile, 'file')
    fprintf('\nLoading existing trained model...\n');
    load(modelFile, 'net');
else
    fprintf('\nBuilding and training EEGNet...\n');
    [layers, options] = EEGnet(inputSize, nrClasses, FS);

    options = trainingOptions('adam', ...
        'Shuffle',             'every-epoch', ...
        'MaxEpochs',           10, ...
        'miniBatchSize',       50, ...
        'ValidationData',      {testX, testY_cat}, ...
        'ValidationFrequency', 10, ...
        'Verbose',             true, ...
        'Plots',               'training-progress');

    net = trainNetwork(trainX, trainY_cat, layers, options);
    fprintf('Training complete.\n');
end

%% 5. TEST AND REPORT ACCURACY
fprintf('\nTesting on held-out subjects...\n');
predY    = classify(net, testX);
correct  = sum(predY == testY_cat);
total    = numel(testY_cat);
accuracy = correct / total * 100;

fprintf('\n══════════════════════════════\n');
fprintf('  Test accuracy:  %.2f%%  (%d / %d correct)\n', accuracy, correct, total);
fprintf('══════════════════════════════\n');

%% 6. SAVE MODEL ONLY IF ACCURACY IS GOOD ENOUGH
if ~exist(modelFile, 'file')
    if accuracy >= saveThreshold
        save(modelFile, 'net');
        fprintf('\nModel saved (accuracy %.2f%% >= threshold %.0f%%)\n', ...
            accuracy, saveThreshold);
    else
        fprintf('\nModel NOT saved (accuracy %.2f%% < threshold %.0f%%)\n', ...
            accuracy, saveThreshold);
        fprintf('Consider retraining with more epochs or different settings.\n');
    end
end

%% 7. CONFUSION MATRIX
figure('Name','Confusion Matrix','Color','w','Position',[200 200 500 420]);
cm       = confusionchart(testY_cat, predY);
cm.Title = sprintf('EEGNet T1/T2 Classification  —  Accuracy: %.2f%%', accuracy);

%% helper function
function out = ternary(cond, a, b)
    if cond, out = a; else, out = b; end
end