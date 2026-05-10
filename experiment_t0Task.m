% experiment_T0Task.m
% T0 (rest) vs Task (T1 or T2) — 6 feature methods, N_RUNS repeated experiments
% % Methods:
%   1. Raw EEG
%   2. Per-epoch AR error
%   3. EO recording AR model
%   4. EC recording AR model
%   5. All recordings AR model (EO + EC + R03 R07 R11)
%   6. EO + EC AR model
% Saves after every single run — safe to interrupt and resume.
% Run analyze_results.m separately for statistics and plots.

addpath('C:\Users\saras\MATLAB\Projects\MASTER\toolboxes\eeglab2025.1.0');
addpath('C:\Users\saras\MATLAB\Projects\MASTER\AR');
[ALLEEG, EEG, CURRENTSET, ALLCOM] = eeglab('nogui');
clear all; close all;

preprocDir   = 'C:\Users\saras\MATLAB\Projects\MASTER\EEGnet\full_preprocessed';
resultsFile  = 'C:\Users\saras\MATLAB\Projects\MASTER\EEGnet\results_T0Task.mat';
N_RUNS       = 15;
p            = 20;
FS           = 160;
nrSubjects   = 109;
rec_task     = [3, 7, 11];
epochSec     = [0 4];
nSamples     = round(diff(epochSec) * FS);
nAR          = nSamples - p;
nCh          = 19;
nrClasses    = 2;

method_names = {'Raw','Per-epoch AR','EO model','EC model','All data','EO+EC'};
n_methods    = numel(method_names);

if exist(resultsFile, 'file')
    fprintf('Resuming from saved results...\n');
    load(resultsFile, 'accuracies');
    startRun = find(all(accuracies == 0, 2), 1);
    if isempty(startRun)
        fprintf('All %d runs already complete.\n', N_RUNS);
        return;
    end
    fprintf('Resuming from run %d\n', startRun);
else
    accuracies = zeros(N_RUNS, n_methods);
    startRun   = 1;
end

for run = startRun:N_RUNS
    fprintf('\n=== Run %d / %d ===\n', run, N_RUNS);

    idx       = randperm(nrSubjects);
    nTrain    = round(0.7 * nrSubjects);
    trainSubj = idx(1:nTrain);
    testSubj  = idx(nTrain+1:end);

    trX = initFeat(n_methods, nCh, nSamples, nAR);
    teX = initFeat(n_methods, nCh, nSamples, nAR);
    trY = [];  teY = [];

    for si = 1:nrSubjects
        isTrain = ismember(si, trainSubj);
        isTest  = ismember(si, testSubj);
        if ~isTrain && ~isTest, continue; end

        bEO   = fitARfromRec(preprocDir, si, [1],          nCh, FS, p);
        bEC   = fitARfromRec(preprocDir, si, [2],          nCh, FS, p);
        bEOEC = fitARfromRec(preprocDir, si, [1 2],        nCh, FS, p);
        bAll  = fitARfromRec(preprocDir, si, [1 2 3 7 11], nCh, FS, p);

        subFeat = initFeat(n_methods, nCh, nSamples, nAR);
        subY    = [];

        for rec_nr = rec_task
            fname = fullfile(preprocDir, sprintf('S%03dR%02d.mat', si, rec_nr));
            if ~exist(fname,'file'), continue; end
            d = load(fname);
            if d.EEG.srate ~= FS, continue; end

            % T0=rest label 1, T1 and T2=task label 2
            eventList = {{'T0'},1; {'T1'},2; {'T2'},2};

            for ev = 1:3
                evname = eventList{ev,1};
                label  = eventList{ev,2};

                EEG_ep = pop_epoch(d.EEG, evname, epochSec);
                if EEG_ep.trials == 0, continue; end

                [nChD, nTpD, nTrD] = size(EEG_ep.data);
                if nTpD ~= nSamples || nChD ~= nCh, continue; end

                rawEp  = reshape(EEG_ep.data, nCh, nSamples, 1, nTrD);
                epAR   = zeros(nCh, nAR, 1, nTrD);
                epEO   = zeros(nCh, nAR, 1, nTrD);
                epEC   = zeros(nCh, nAR, 1, nTrD);
                epAll  = zeros(nCh, nAR, 1, nTrD);
                epEOEC = zeros(nCh, nAR, 1, nTrD);

                for tr = 1:nTrD
                    for ch = 1:nCh
                        sig = EEG_ep.data(ch,:,tr)';
                        b   = fitAR(sig, p);
                        epAR(ch,:,1,tr) = predictAR(sig, b, p)';
                        if ~isempty(bEO),   epEO(ch,:,1,tr)   = predictAR(sig, bEO(ch,:)',   p)'; end
                        if ~isempty(bEC),   epEC(ch,:,1,tr)   = predictAR(sig, bEC(ch,:)',   p)'; end
                        if ~isempty(bAll),  epAll(ch,:,1,tr)  = predictAR(sig, bAll(ch,:)',  p)'; end
                        if ~isempty(bEOEC), epEOEC(ch,:,1,tr) = predictAR(sig, bEOEC(ch,:)',p)'; end
                    end
                end

                subFeat{1} = cat(4, subFeat{1}, rawEp);
                subFeat{2} = cat(4, subFeat{2}, epAR);
                subFeat{3} = cat(4, subFeat{3}, epEO);
                subFeat{4} = cat(4, subFeat{4}, epEC);
                subFeat{5} = cat(4, subFeat{5}, epAll);
                subFeat{6} = cat(4, subFeat{6}, epEOEC);
                subY = [subY, label*ones(1,nTrD)];
            end
        end

        if isempty(subY), continue; end
        for m = 1:n_methods
            if isTrain, trX{m} = cat(4, trX{m}, subFeat{m});
            else,        teX{m} = cat(4, teX{m}, subFeat{m}); end
        end
        if isTrain, trY = [trY, subY]; else teY = [teY, subY]; end
    end

    trY_cat = categorical(trY', [1 2], {'T0','Task'});
    teY_cat = categorical(teY', [1 2], {'T0','Task'});

    for m = 1:n_methods
        inputSize  = [nCh, size(trX{m},2), 1];
        [layers, opts] = EEGnet(inputSize, nrClasses, FS);
        opts = trainingOptions('adam','Shuffle','every-epoch', ...
            'MaxEpochs',10,'miniBatchSize',50,'Verbose',false,'Plots','none');
        net  = trainNetwork(trX{m}, trY_cat, layers, opts);
        pred = classify(net, teX{m});
        accuracies(run,m) = sum(pred==teY_cat)/numel(teY_cat)*100;
        fprintf('  %-20s %.2f%%\n', method_names{m}, accuracies(run,m));
    end

    save(resultsFile, 'accuracies', 'method_names', 'N_RUNS');
    fprintf('  Run %d saved.\n', run);
end

fprintf('\nAll runs complete. Run analyze_results.m for statistics.\n');

%% LOCAL FUNCTIONS

function feat = initFeat(n_methods, nCh, nSamples, nAR)
    feat    = cell(n_methods, 1);
    feat{1} = zeros(nCh, nSamples, 1, 0);
    for m = 2:n_methods
        feat{m} = zeros(nCh, nAR, 1, 0);
    end
end

function betas = fitARfromRec(preprocDir, si, rec_list, nCh, FS, p)
    allSig = cell(nCh, 1);
    for ch = 1:nCh, allSig{ch} = []; end
    for rec_nr = rec_list
        fname = fullfile(preprocDir, sprintf('S%03dR%02d.mat', si, rec_nr));
        if ~exist(fname,'file'), continue; end
        d = load(fname);
        if d.EEG.srate ~= FS || size(d.EEG.data,1) ~= nCh, continue; end
        for ch = 1:nCh
            allSig{ch} = [allSig{ch}; d.EEG.data(ch,:)'];
        end
    end
    if all(cellfun(@isempty, allSig)), betas = []; return; end
    betas = zeros(nCh, p);
    for ch = 1:nCh
        if ~isempty(allSig{ch})
            betas(ch,:) = fitAR(allSig{ch}, p)';
        end
    end
end