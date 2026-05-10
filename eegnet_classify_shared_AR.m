% eegnet_classify_shared_AR.m
% T1/T2 classification using a single shared AR model across all subjects
%
% Instead of fitting one AR model per subject (19 models per subject),
% fit one set of 19 models shared across all 109 subjects.
%
% Steps:
%   1. Load EO recordings from all subjects, concatenate per electrode
%   2. Fit one AR model per electrode on the combined signal (19 models total)
%   3. Apply shared models to T1/T2 epochs from R03, R07, R11
%   4. Use errors as features for EEGNet T1/T2 classification
%   5. Compare to per-subject EO model accuracy (75.62%)
%
% Does a universal AR model generalise well enough
% to still carry useful classification information?

addpath('C:\Users\saras\MATLAB\Projects\MASTER\toolboxes\eeglab2025.1.0');
addpath('C:\Users\saras\MATLAB\Projects\MASTER\AR');
[ALLEEG, EEG, CURRENTSET, ALLCOM] = eeglab('nogui');
clear all; close all;

preprocDir      = 'C:\Users\saras\MATLAB\Projects\MASTER\EEGnet\full_preprocessed';
splitFile       = 'C:\Users\saras\MATLAB\Projects\MASTER\EEGnet\subject_split.mat';
sharedARFile    = 'C:\Users\saras\MATLAB\Projects\MASTER\EEGnet\shared_AR_models.mat';
modelFile       = 'C:\Users\saras\MATLAB\Projects\MASTER\EEGnet\trained_eegnet_sharedAR.mat';
rec_numbers     = [3, 7, 11];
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

%% 2. FIT SHARED AR MODELS FROM ALL SUBJECTS EO DATA
% one model per electrode, trained on all subjects concatenated
% saved so we don't refit every run

if exist(sharedARFile, 'file')
    fprintf('\nLoading existing shared AR models...\n');
    load(sharedARFile, 'betas_shared');
else
    fprintf('\nBuilding shared AR models from all subjects EO data...\n');

    % collect EO signal per electrode across all subjects
    eoData = cell(expectedCh, 1);   % one long vector per electrode
    for ch = 1:expectedCh
        eoData{ch} = [];
    end

    for si = 1:nrSubjects
        eoFile = fullfile(preprocDir, sprintf('S%03dR01.mat', si));
        if ~exist(eoFile, 'file'), continue; end

        d = load(eoFile);
        if d.EEG.srate ~= FS, continue; end
        if size(d.EEG.data, 1) ~= expectedCh, continue; end

        for ch = 1:expectedCh
            eoData{ch} = [eoData{ch}; d.EEG.data(ch,:)'];
        end
    end

    % fit one AR model per electrode on the combined signal
    betas_shared = zeros(expectedCh, p);
    for ch = 1:expectedCh
        fprintf('  Fitting AR for electrode %d/%d...\n', ch, expectedCh);
        betas_shared(ch,:) = fitAR(eoData{ch}, p)';
    end

    save(sharedARFile, 'betas_shared');
    fprintf('  Shared AR models saved.\n');
end

fprintf('  Shared AR models ready — %d electrodes x p=%d weights\n', expectedCh, p);

%% 3. APPLY SHARED MODELS TO T1/T2 EPOCHS
fprintf('\nApplying shared AR models to task epochs...\n');

trainX = [];  trainY = [];
testX  = [];  testY  = [];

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
        if d.EEG.srate ~= FS, continue; end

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

            % apply shared AR model to each trial and electrode
            epErrors = zeros(expectedCh, arSamples, 1, nTr);
            for tr = 1:nTr
                for ch = 1:expectedCh
                    sig  = EEG_ep.data(ch, :, tr)';
                    beta = betas_shared(ch,:)';     % shared model weights
                    err  = predictAR(sig, beta, p);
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
inputSize  = [expectedCh, arSamples, 1];

fprintf('\nInput size to EEGNet: [%d x %d x %d]\n', ...
    inputSize(1), inputSize(2), inputSize(3));
fprintf('Features: AR error using shared model (all subjects EO combined)\n');

%% 5. TRAIN OR LOAD MODEL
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
        'ValidationPatience',  3, ...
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

fprintf('\n══════════════════════════════════════════════\n');
fprintf('  Shared AR model accuracy:         %.2f%%\n', accuracy);
fprintf('  Per-subject EO AR accuracy:        75.62%%\n');
fprintf('  Per-epoch AR accuracy:             75.97%%\n');
fprintf('  Raw EEG accuracy:                  76.18%%\n');
fprintf('══════════════════════════════════════════════\n');

if accuracy > 75.62
    fprintf('  Shared model IMPROVED over per-subject EO model\n');
else
    fprintf('  Shared model did not improve over per-subject EO model\n');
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
figure('Name','Confusion Matrix - Shared AR','Color','w','Position',[200 200 500 420]);
cm       = confusionchart(testY_cat, predY);
cm.Title = sprintf('T1/T2 — Shared AR Model — Accuracy: %.2f%%', accuracy);

%% helper function
function out = ternary(cond, a, b)
    if cond, out = a; else, out = b; end
end