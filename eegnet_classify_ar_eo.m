% eegnet_classify_AR_EO.m
% T1/T2 classification using AR error computed from Eyes Open model
%
% For each subject:
%   1. Load R01 (eyes open) recording
%   2. Fit AR(p) on each of 19 electrodes, 19 AR models per subject
%   3. Apply those models to T1/T2 epochs from R03, R07, R11
%   4. Compute error for each epoch 
%   5. Feed errors into EEGNet for classification
%


addpath('C:\Users\saras\MATLAB\Projects\MASTER\toolboxes\eeglab2025.1.0');
addpath('C:\Users\saras\MATLAB\Projects\MASTER\AR');
addpath('C:\Users\saras\MATLAB\Projects\MASTER\toolboxes\eeglab2025.1.0');
[ALLEEG, EEG, CURRENTSET, ALLCOM] = eeglab('nogui');
clear all; close all;

preprocDir      = 'C:\Users\saras\MATLAB\Projects\MASTER\EEGnet\full_preprocessed';
splitFile       = 'C:\Users\saras\MATLAB\Projects\MASTER\EEGnet\subject_split.mat';
modelFile       = 'C:\Users\saras\MATLAB\Projects\MASTER\EEGnet\trained_eegnet_AR_EO.mat';
rec_numbers     = [3, 7, 11];    % task runs — left/right fist
nrSubjects      = 109;
epochSec        = [0 4];
FS              = 160;
p               = 20;
nrClasses       = 2;
saveThreshold   = 60;
expectedSamples = round(diff(epochSec) * FS);   % 640
expectedCh      = 19;
arSamples       = expectedSamples - p;           % 620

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

%% 2. LOAD EO MODEL + COMPUTE ERRORS ON TASK EPOCHS
fprintf('\nComputing AR errors using Eyes Open model (p=%d)...\n', p);

trainX = [];
trainY = [];
testX  = [];
testY  = [];

for si = 1:nrSubjects
    isTrain = ismember(si, trainInd);
    isTest  = ismember(si, testInd);
    if ~isTrain && ~isTest, continue; end

    % ── load eyes open recording and fit AR per electrode ──────────
    eoFile = fullfile(preprocDir, sprintf('S%03dR01.mat', si));
    if ~exist(eoFile, 'file')
        fprintf('  Missing EO for S%03d - skipping subject\n', si);
        continue;
    end

    dEO = load(eoFile);

    % skip if wrong sampling rate
    if dEO.EEG.srate ~= FS
        fprintf('  Skipping S%03d R01: wrong srate %d Hz\n', si, dEO.EEG.srate);
        continue;
    end

    % fit one AR model per electrode on the full EO recording
    % betas_EO: [expectedCh x p] — 19 models, each p weights
    betas_EO = zeros(expectedCh, p);
    for ch = 1:expectedCh
        sig            = dEO.EEG.data(ch, :)';   % full EO signal, column vector
        betas_EO(ch,:) = fitAR(sig, p)';
    end

    % ── apply EO models to task epochs ─────────────────────────────
    subX = [];
    subY = [];

    for rec_nr = rec_numbers
        fname = fullfile(preprocDir, sprintf('S%03dR%02d.mat', si, rec_nr));
        if ~exist(fname, 'file'), continue; end

        d = load(fname);

        if d.EEG.srate ~= FS
            fprintf('  Skipping S%03d R%02d: wrong srate %d Hz\n', si, rec_nr);
            continue;
        end

        for ev = 1:2
            if ev == 1, evname = 'T1'; label = 1;
            else,        evname = 'T2'; label = 2; end

            EEG_ep = pop_epoch(d.EEG, {evname}, epochSec);
            if EEG_ep.trials == 0, continue; end

            [nCh, nTp, nTr] = size(EEG_ep.data);
            if nTp ~= expectedSamples || nCh ~= expectedCh
                fprintf('  Skipping %s S%03d R%02d: %d ch, %d samples\n', ...
                    evname, si, rec_nr, nCh, nTp);
                continue;
            end

            % for each trial, apply EO AR model to get error
            epErrors = zeros(expectedCh, arSamples, 1, nTr);
            for tr = 1:nTr
                for ch = 1:expectedCh
                    sig  = EEG_ep.data(ch, :, tr)';        % [640 x 1]
                    beta = betas_EO(ch, :)';               % EO model weights
                    err  = predictAR(sig, beta, p);        % [620 x 1]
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

%% 3. PREPARE FOR EEGNET
trainY_cat = categorical(trainY', [1 2], {'T1','T2'});
testY_cat  = categorical(testY',  [1 2], {'T1','T2'});
inputSize  = [size(trainX,1), size(trainX,2), 1];

fprintf('\nInput size to EEGNet: [%d x %d x %d]\n', ...
    inputSize(1), inputSize(2), inputSize(3));
fprintf('Features: AR error using Eyes Open model applied to task epochs\n');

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
        ...%'ValidationPatience',  3, ...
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

fprintf('\n══════════════════════════════════════════\n');
fprintf('  EO model AR error accuracy:  %.2f%%\n', accuracy);
fprintf('  Per-epoch AR error accuracy: 75.97%%\n');
fprintf('  Raw EEG accuracy:            76.18%%\n');
fprintf('══════════════════════════════════════════\n');

if accuracy > 76.18
    fprintf('  EO AR model improved over raw EEG\n');
elseif accuracy > 75.97
    fprintf('  EO AR model improved over per-epoch AR\n');
else
    fprintf('  EO AR model did not improve over previous approaches\n');
end

%% 6. SAVE MODEL
if ~exist(modelFile, 'file')
    if accuracy >= saveThreshold
        save(modelFile, 'net');
        fprintf('\nModel saved.\n');
    else
        fprintf('\nModel NOT saved (accuracy too low).\n');
    end
end

%% 7. CONFUSION MATRIX
figure('Name','Confusion Matrix - EO AR model','Color','w','Position',[200 200 500 420]);
cm       = confusionchart(testY_cat, predY);
cm.Title = sprintf('EEGNet EO AR Error Features  —  Accuracy: %.2f%%', accuracy);

%% helper function
function out = ternary(cond, a, b)
    if cond, out = a; else, out = b; end
end