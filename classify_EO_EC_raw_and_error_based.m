% eegnet_classify_EO_EC.m
% Classify Eyes Open vs Eyes Closed using EEGNet
%
% Two approaches compared:
%   A) Raw EEG segments → EEGNet
%   B) AR error (per electrode model) → EEGNet
%
% EO and EC recordings are continuous 1-minute recordings.
% They are split into 4-second non-overlapping segments.
% Each segment is labelled EO or EC.
% Train/test split is by subject (70/30).

addpath('C:\Users\saras\MATLAB\Projects\MASTER\toolboxes\eeglab2025.1.0');
addpath('C:\Users\saras\MATLAB\Projects\MASTER\AR');
[ALLEEG, EEG, CURRENTSET, ALLCOM] = eeglab('nogui');
clear all; close all;

preprocDir    = 'C:\Users\saras\MATLAB\Projects\MASTER\EEGnet\full_preprocessed';
splitFile     = 'C:\Users\saras\MATLAB\Projects\MASTER\EEGnet\subject_split_EOEC.mat';
modelFileRaw  = 'C:\Users\saras\MATLAB\Projects\MASTER\EEGnet\trained_eegnet_EOEC_raw.mat';
modelFileAR   = 'C:\Users\saras\MATLAB\Projects\MASTER\EEGnet\trained_eegnet_EOEC_AR.mat';
nrSubjects    = 109;
FS            = 160;
segSec        = 4;                        % segment length in seconds
segSamples    = segSec * FS;              % = 640 samples per segment
p             = 20;                       % AR order
arSamples     = segSamples - p;          % = 620
expectedCh    = 19;
nrClasses     = 2;
saveThreshold = 60;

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

%% 2. LOAD AND SEGMENT EO AND EC RECORDINGS
fprintf('\nLoading EO and EC recordings and segmenting into %d sec windows...\n', segSec);

% we build two datasets:
% rawX  — raw EEG segments    [19 x 640 x 1 x N]
% arX   — AR error segments   [19 x 620 x 1 x N]

trainRawX = [];  trainRawY = [];
testRawX  = [];  testRawY  = [];
trainArX  = [];  trainArY  = [];
testArX   = [];  testArY   = [];

for si = 1:nrSubjects
    isTrain = ismember(si, trainInd);
    isTest  = ismember(si, testInd);
    if ~isTrain && ~isTest, continue; end

    subRawX = [];  subRawY = [];
    subArX  = [];  subArY  = [];

    for cond = 1:2   % 1 = EO (R01), 2 = EC (R02)
        rec_nr = cond;   % R01 = EO, R02 = EC
        label  = cond;   % 1 = EO, 2 = EC

        fname = fullfile(preprocDir, sprintf('S%03dR%02d.mat', si, rec_nr));
        if ~exist(fname, 'file')
            fprintf('  Missing S%03d R%02d\n', si, rec_nr);
            continue;
        end

        d = load(fname);

        if d.EEG.srate ~= FS
            fprintf('  Skipping S%03d R%02d: wrong srate %d Hz\n', si, rec_nr, d.EEG.srate);
            continue;
        end

        [nCh, nTp] = size(d.EEG.data);
        if nCh ~= expectedCh
            fprintf('  Skipping S%03d R%02d: wrong channels %d\n', si, rec_nr, nCh);
            continue;
        end

        % split continuous recording into non-overlapping 4-second segments
        nSegs = floor(nTp / segSamples);
        if nSegs == 0, continue; end

        for seg = 1:nSegs
            s   = (seg-1) * segSamples + 1;
            e   = seg * segSamples;
            raw = d.EEG.data(:, s:e);   % [19 x 640]

            % ── raw segment ──────────────────────────────────────────
            subRawX = cat(4, subRawX, reshape(raw, expectedCh, segSamples, 1, 1));
            subRawY = [subRawY, label];

            % ── AR error segment ─────────────────────────────────────
            errSeg = zeros(expectedCh, arSamples);
            for ch = 1:expectedCh
                sig          = raw(ch, :)';        % [640 x 1]
                beta         = fitAR(sig, p);
                err          = predictAR(sig, beta, p);   % [620 x 1]
                errSeg(ch,:) = err';
            end
            subArX = cat(4, subArX, reshape(errSeg, expectedCh, arSamples, 1, 1));
            subArY = [subArY, label];
        end
    end

    if isempty(subRawX), continue; end

    if isTrain
        trainRawX = cat(4, trainRawX, subRawX);
        trainRawY = [trainRawY, subRawY];
        trainArX  = cat(4, trainArX,  subArX);
        trainArY  = [trainArY,  subArY];
    else
        testRawX  = cat(4, testRawX,  subRawX);
        testRawY  = [testRawY,  subRawY];
        testArX   = cat(4, testArX,   subArX);
        testArY   = [testArY,   subArY];
    end

    fprintf('  S%03d - %d segments  (%s)\n', si, size(subRawX,4), ...
        ternary(isTrain, 'train', 'test'));
end

fprintf('\nTrain segments: %d  |  Test segments: %d\n', ...
    size(trainRawX,4), size(testRawX,4));

%% 3. TRAIN AND TEST — RAW EEG
fprintf('\n── Approach A: Raw EEG ──────────────────────────\n');

trainRawY_cat = categorical(trainRawY', [1 2], {'EO','EC'});
testRawY_cat  = categorical(testRawY',  [1 2], {'EO','EC'});
inputSizeRaw  = [expectedCh, segSamples, 1];

if exist(modelFileRaw, 'file')
    fprintf('Loading existing raw EEG model...\n');
    load(modelFileRaw, 'net');
else
    fprintf('Training EEGNet on raw EEG...\n');
    [layers, options] = EEGnet(inputSizeRaw, nrClasses, FS);
    options = trainingOptions('adam', ...
        'Shuffle',             'every-epoch', ...
        'MaxEpochs',           10, ...
        'miniBatchSize',       50, ...
        'ValidationData',      {testRawX, testRawY_cat}, ...
        'ValidationFrequency', 10, ...
        ...%'ValidationPatience',  3, ...
        'Verbose',             true, ...
        'Plots',               'training-progress');
    net = trainNetwork(trainRawX, trainRawY_cat, layers, options);
end

predRaw     = classify(net, testRawX);
accRaw      = sum(predRaw == testRawY_cat) / numel(testRawY_cat) * 100;
fprintf('  Raw EEG accuracy: %.2f%%\n', accRaw);

if ~exist(modelFileRaw, 'file') && accRaw >= saveThreshold
    save(modelFileRaw, 'net');
    fprintf('  Model saved.\n');
end

figure('Name','Confusion Matrix - EO/EC Raw','Color','w','Position',[100 100 500 420]);
cm = confusionchart(testRawY_cat, predRaw);
cm.Title = sprintf('EO vs EC — Raw EEG — Accuracy: %.2f%%', accRaw);

%% 4. TRAIN AND TEST — AR ERROR
fprintf('\n── Approach B: AR Error ─────────────────────────\n');

trainArY_cat = categorical(trainArY', [1 2], {'EO','EC'});
testArY_cat  = categorical(testArY',  [1 2], {'EO','EC'});
inputSizeAR  = [expectedCh, arSamples, 1];

if exist(modelFileAR, 'file')
    fprintf('Loading existing AR error model...\n');
    load(modelFileAR, 'net');
else
    fprintf('Training EEGNet on AR errors...\n');
    [layers, options] = EEGnet(inputSizeAR, nrClasses, FS);
    options = trainingOptions('adam', ...
        'Shuffle',             'every-epoch', ...
        'MaxEpochs',           10, ...
        'miniBatchSize',       50, ...
        'ValidationData',      {testArX, testArY_cat}, ...
        'ValidationFrequency', 10, ...
        ...%'ValidationPatience',  3, ...
        'Verbose',             true, ...
        'Plots',               'training-progress');
    net = trainNetwork(trainArX, trainArY_cat, layers, options);
end

predAR  = classify(net, testArX);
accAR   = sum(predAR == testArY_cat) / numel(testArY_cat) * 100;
fprintf('  AR error accuracy: %.2f%%\n', accAR);

if ~exist(modelFileAR, 'file') && accAR >= saveThreshold
    save(modelFileAR, 'net');
    fprintf('  Model saved.\n');
end

figure('Name','Confusion Matrix - EO/EC AR','Color','w','Position',[650 100 500 420]);
cm = confusionchart(testArY_cat, predAR);
cm.Title = sprintf('EO vs EC — AR Error — Accuracy: %.2f%%', accAR);

%% 5. SUMMARY
fprintf('\n══════════════════════════════════════════\n');
fprintf('  EO vs EC classification results:\n');
fprintf('  Raw EEG accuracy:   %.2f%%\n', accRaw);
fprintf('  AR error accuracy:  %.2f%%\n', accAR);
fprintf('══════════════════════════════════════════\n');

%% helper function
function out = ternary(cond, a, b)
    if cond, out = a; else, out = b; end
end