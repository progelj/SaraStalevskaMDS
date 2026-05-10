% eegnet_classify_AR.m
% T1/T2 classification using AR prediction error as features
%
% Instead of raw EEG, feed AR model errors into EEGNet:
%   - for each epoch, fit AR(p) on each electrode separately
%   - use the prediction error as the feature
%
% Steps:
%   1. Split subjects 70/30 (reuse saved split for consistency)
%   2. Load preprocessed data, extract T1 and T2 epochs
%   3. For each epoch, compute AR error per electrode
%   4. Train EEGNet on AR errors from train subjects
%   5. Test on test subjects
%   6. Accuracy, compare to raw EEG result (76.18%)

addpath('C:\Users\saras\MATLAB\Projects\MASTER\toolboxes\eeglab2025.1.0');
addpath('C:\Users\saras\MATLAB\Projects\MASTER\AR');
[ALLEEG, EEG, CURRENTSET, ALLCOM] = eeglab('nogui');
clear all; close all;

preprocDir      = 'C:\Users\saras\MATLAB\Projects\MASTER\EEGnet\full_preprocessed';
splitFile       = 'C:\Users\saras\MATLAB\Projects\MASTER\EEGnet\subject_split.mat';
modelFile       = 'C:\Users\saras\MATLAB\Projects\MASTER\EEGnet\trained_eegnet_AR.mat';
rec_numbers     = [3, 7, 11];
nrSubjects      = 109;
epochSec        = [0 4];
FS              = 160;
p               = 20;            % AR order 
nrClasses       = 2;
saveThreshold   = 60;
expectedSamples = round(diff(epochSec) * FS);   % = 640
expectedCh      = 19;
arSamples       = expectedSamples - p;           % = 620 after AR fitting

%% 1. TRAIN/TEST SPLIT 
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

%% 2 & 3. LOAD EPOCHS AND COMPUTE AR ERRORS
fprintf('\nLoading epochs and computing AR errors (p=%d)...\n', p);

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

        % skip wrong sampling frequency
        if d.EEG.srate ~= FS
            fprintf('  Skipping S%03d R%02d: wrong srate %d Hz\n', ...
                si, rec_nr, d.EEG.srate);
            continue;
        end

        % process T1 and T2 epochs
        for ev = 1:2
            if ev == 1
                evname = 'T1';
                label  = 1;
            else
                evname = 'T2';
                label  = 2;
            end

            EEG_ep = pop_epoch(d.EEG, {evname}, epochSec);
            if EEG_ep.trials == 0, continue; end

            [nCh, nTp, nTr] = size(EEG_ep.data);
            if nTp ~= expectedSamples || nCh ~= expectedCh
                fprintf('  Skipping %s S%03d R%02d: %d ch, %d samples\n', ...
                    evname, si, rec_nr, nCh, nTp);
                continue;
            end

            % compute AR error for each epoch and each electrode
            % error shape: [19 x arSamples x 1 x nTrials]
            epErrors = zeros(expectedCh, arSamples, 1, nTr);

            for tr = 1:nTr
                for ch = 1:expectedCh
                    sig           = EEG_ep.data(ch, :, tr)';  % [640 x 1]
                    beta          = fitAR(sig, p);
                    err           = predictAR(sig, beta, p);   % [620 x 1]
                    epErrors(ch, :, 1, tr) = err';
                end
            end

            subX = cat(4, subX, epErrors);
            subY = [subY, label * ones(1, nTr)];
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

%% 4. PREPARE FOR EEGNET
trainY_cat = categorical(trainY', [1 2], {'T1','T2'});
testY_cat  = categorical(testY',  [1 2], {'T1','T2'});
inputSize  = [size(trainX,1), size(trainX,2), 1];

fprintf('\nInput size to EEGNet: [%d x %d x %d]\n', ...
    inputSize(1), inputSize(2), inputSize(3));
fprintf('Features: AR(p=%d) prediction error per electrode\n', p);

%% 5. TRAIN OR LOAD MODEL
if exist(modelFile, 'file')
    fprintf('\nLoading existing trained model...\n');
    load(modelFile, 'net');
else
    fprintf('\nBuilding and training EEGNet on AR errors...\n');
    [layers, options] = EEGnet(inputSize, nrClasses, FS);

    options = trainingOptions('adam', ...
        'Shuffle',             'every-epoch', ...
        'MaxEpochs',           10, ...
        'miniBatchSize',       50, ...
        'ValidationData',      {testX, testY_cat}, ...
        'ValidationFrequency', 10, ...
       ...% 'ValidationPatience',  3, ...
        'Verbose',             true, ...
        'Plots',               'training-progress');

    net = trainNetwork(trainX, trainY_cat, layers, options);
    fprintf('Training complete.\n');
end

%% 6. TEST AND REPORT ACCURACY
fprintf('\nTesting on held-out subjects...\n');
predY    = classify(net, testX);
correct  = sum(predY == testY_cat);
total    = numel(testY_cat);
accuracy = correct / total * 100;

fprintf('\n══════════════════════════════════════════\n');
fprintf('  AR error features accuracy: %.2f%%\n', accuracy);
fprintf('  Raw EEG accuracy:           76.18%%\n');
fprintf('══════════════════════════════════════════\n');

if accuracy > 76.18
    fprintf('  AR errors IMPROVED classification over raw EEG\n');
elseif accuracy < 76.18
    fprintf('  AR errors did not improve over raw EEG\n');
else
    fprintf('  AR errors matched raw EEG performance\n');
end

%% 7. SAVE MODEL
if ~exist(modelFile, 'file')
    if accuracy >= saveThreshold
        save(modelFile, 'net');
        fprintf('\nModel saved.\n');
    else
        fprintf('\nModel NOT saved (accuracy too low).\n');
    end
end

%% 8. CONFUSION MATRIX
figure('Name','Confusion Matrix - AR features','Color','w','Position',[200 200 500 420]);
cm       = confusionchart(testY_cat, predY);
cm.Title = sprintf('EEGNet AR Error Features  —  Accuracy: %.2f%%', accuracy);

%% helper function
function out = ternary(cond, a, b)
    if cond, out = a; else, out = b; end
end