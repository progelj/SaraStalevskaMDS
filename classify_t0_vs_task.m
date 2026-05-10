% eegnet_classify_T0_vs_Task.m
% Classify T0 (rest) vs Task (T1 or T2) using EEGNet
%
% Three approaches compared:
%   A) Raw EEG epochs
%   B) Per-epoch AR error (fit AR on each epoch itself)
%   C) EO model AR error (fit AR on eyes open, apply to task epochs)
%
% Labels:
%   1 = T0  (rest between trials)
%   2 = Task (T1 or T2 grouped together)
%
% Recordings used: R03, R07, R11 (real left/right fist)
% T0, T1, T2 epochs all come from these recordings.

addpath('C:\Users\saras\MATLAB\Projects\MASTER\toolboxes\eeglab2025.1.0');
addpath('C:\Users\saras\MATLAB\Projects\MASTER\AR');
[ALLEEG, EEG, CURRENTSET, ALLCOM] = eeglab('nogui');
clear all; close all;

preprocDir      = 'C:\Users\saras\MATLAB\Projects\MASTER\EEGnet\full_preprocessed';
splitFile       = 'C:\Users\saras\MATLAB\Projects\MASTER\EEGnet\subject_split.mat';
modelFileRaw    = 'C:\Users\saras\MATLAB\Projects\MASTER\EEGnet\trained_eegnet_T0Task_raw.mat';
modelFileAR     = 'C:\Users\saras\MATLAB\Projects\MASTER\EEGnet\trained_eegnet_T0Task_AR.mat';
modelFileAR_EO  = 'C:\Users\saras\MATLAB\Projects\MASTER\EEGnet\trained_eegnet_T0Task_AR_EO.mat';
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

%% 2. LOAD EPOCHS — build three datasets simultaneously
fprintf('\nLoading epochs (T0=rest, Task=T1orT2)...\n');

% raw EEG
trainRawX = [];  trainRawY = [];
testRawX  = [];  testRawY  = [];

% per-epoch AR error
trainArX  = [];  trainArY  = [];
testArX   = [];  testArY   = [];

% EO model AR error
trainEoX  = [];  trainEoY  = [];
testEoX   = [];  testEoY   = [];

for si = 1:nrSubjects
    isTrain = ismember(si, trainInd);
    isTest  = ismember(si, testInd);
    if ~isTrain && ~isTest, continue; end

    % ── load EO recording and fit AR per electrode (for approach C) ─
    eoFile   = fullfile(preprocDir, sprintf('S%03dR01.mat', si));
    betas_EO = [];
    if exist(eoFile, 'file')
        dEO = load(eoFile);
        if dEO.EEG.srate == FS && size(dEO.EEG.data,1) == expectedCh
            betas_EO = zeros(expectedCh, p);
            for ch = 1:expectedCh
                sig            = dEO.EEG.data(ch,:)';
                betas_EO(ch,:) = fitAR(sig, p)';
            end
        end
    end

    subRawX = [];  subRawY = [];
    subArX  = [];  subArY  = [];
    subEoX  = [];  subEoY  = [];

    for rec_nr = rec_numbers
        fname = fullfile(preprocDir, sprintf('S%03dR%02d.mat', si, rec_nr));
        if ~exist(fname, 'file'), continue; end

        d = load(fname);
        if d.EEG.srate ~= FS, continue; end

        % extract T0, T1, T2 epochs
        % T0 = rest (label 1), T1 and T2 = task (label 2)
        eventList = {'T0', 1; 'T1', 2; 'T2', 2};

        for ev = 1:3
            evname = eventList{ev,1};
            label  = eventList{ev,2};

            EEG_ep = pop_epoch(d.EEG, {evname}, epochSec);
            if EEG_ep.trials == 0, continue; end

            [nCh, nTp, nTr] = size(EEG_ep.data);
            if nTp ~= expectedSamples || nCh ~= expectedCh
                fprintf('  Skipping %s S%03d R%02d: %d ch, %d samples\n', ...
                    evname, si, rec_nr, nCh, nTp);
                continue;
            end

            % preallocate error arrays
            epAr = zeros(expectedCh, arSamples, 1, nTr);
            epEo = zeros(expectedCh, arSamples, 1, nTr);

            for tr = 1:nTr
                for ch = 1:expectedCh
                    sig = EEG_ep.data(ch, :, tr)';   % [640 x 1]

                    % approach B — fit AR on this epoch
                    beta_ep     = fitAR(sig, p);
                    err_ep      = predictAR(sig, beta_ep, p);
                    epAr(ch,:,1,tr) = err_ep';

                    % approach C — apply EO model
                    if ~isempty(betas_EO)
                        beta_eo     = betas_EO(ch,:)';
                        err_eo      = predictAR(sig, beta_eo, p);
                        epEo(ch,:,1,tr) = err_eo';
                    end
                end
            end

            % raw
            rawEp = reshape(EEG_ep.data, expectedCh, expectedSamples, 1, nTr);
            subRawX = cat(4, subRawX, rawEp);
            subRawY = [subRawY, label * ones(1, nTr)];

            % AR error
            subArX = cat(4, subArX, epAr);
            subArY = [subArY, label * ones(1, nTr)];

            % EO AR error
            if ~isempty(betas_EO)
                subEoX = cat(4, subEoX, epEo);
                subEoY = [subEoY, label * ones(1, nTr)];
            end
        end
    end

    if isempty(subRawX), continue; end

    if isTrain
        trainRawX = cat(4, trainRawX, subRawX);  trainRawY = [trainRawY, subRawY];
        trainArX  = cat(4, trainArX,  subArX);   trainArY  = [trainArY,  subArY];
        if ~isempty(subEoX)
            trainEoX = cat(4, trainEoX, subEoX); trainEoY = [trainEoY, subEoY];
        end
    else
        testRawX  = cat(4, testRawX,  subRawX);  testRawY  = [testRawY,  subRawY];
        testArX   = cat(4, testArX,   subArX);   testArY   = [testArY,   subArY];
        if ~isempty(subEoX)
            testEoX = cat(4, testEoX, subEoX);   testEoY  = [testEoY,  subEoY];
        end
    end

    fprintf('  S%03d - %d epochs  (%s)\n', si, size(subRawX,4), ...
        ternary(isTrain, 'train', 'test'));
end

fprintf('\nTrain epochs: %d  |  Test epochs: %d\n', ...
    size(trainRawX,4), size(testRawX,4));

%% helper: train and evaluate one EEGNet model
function accuracy = trainAndTest(trainX, trainY, testX, testY, ...
        inputSize, nrClasses, FS, modelFile, saveThreshold, label)

    trainY_cat = categorical(trainY', [1 2], {'T0','Task'});
    testY_cat  = categorical(testY',  [1 2], {'T0','Task'});

    if exist(modelFile, 'file')
        fprintf('\nLoading existing model: %s\n', label);
        load(modelFile, 'net');
    else
        fprintf('\nTraining EEGNet — %s...\n', label);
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

        if ~exist(modelFile, 'file')
            predY    = classify(net, testX);
            accuracy = sum(predY == testY_cat) / numel(testY_cat) * 100;
            if accuracy >= saveThreshold
                save(modelFile, 'net');
                fprintf('  Model saved (%.2f%%).\n', accuracy);
            else
                fprintf('  Model NOT saved (%.2f%% < threshold).\n', accuracy);
            end
        end
    end

    predY    = classify(net, testX);
    accuracy = sum(predY == testY_cat) / numel(testY_cat) * 100;

    figure('Color','w','Position',[200 200 500 420]);
    cm = confusionchart(testY_cat, predY);
    cm.Title = sprintf('T0 vs Task — %s — Accuracy: %.2f%%', label, accuracy);
end

%% 3. APPROACH A — RAW EEG
accRaw = trainAndTest(trainRawX, trainRawY, testRawX, testRawY, ...
    [expectedCh, expectedSamples, 1], nrClasses, FS, ...
    modelFileRaw, saveThreshold, 'Raw EEG');

%% 4. APPROACH B — PER-EPOCH AR ERROR
accAR = trainAndTest(trainArX, trainArY, testArX, testArY, ...
    [expectedCh, arSamples, 1], nrClasses, FS, ...
    modelFileAR, saveThreshold, 'Per-epoch AR error');

%% 5. APPROACH C — EO MODEL AR ERROR
if ~isempty(trainEoX)
    accEO = trainAndTest(trainEoX, trainEoY, testEoX, testEoY, ...
        [expectedCh, arSamples, 1], nrClasses, FS, ...
        modelFileAR_EO, saveThreshold, 'EO model AR error');
else
    accEO = NaN;
    fprintf('\nSkipping EO approach — missing R01 files.\n');
end

%% 6. SUMMARY
fprintf('\n══════════════════════════════════════════\n');
fprintf('  T0 vs Task classification results:\n');
fprintf('  Raw EEG accuracy:          %.2f%%\n', accRaw);
fprintf('  Per-epoch AR accuracy:     %.2f%%\n', accAR);
fprintf('  EO model AR accuracy:      %.2f%%\n', accEO);
fprintf('══════════════════════════════════════════\n');

%% helper function
function out = ternary(cond, a, b)
    if cond, out = a; else, out = b; end
end