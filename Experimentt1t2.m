% experiment_T1T2.m
% T1 vs T2 — 8 methods + intra-subject raw
% Evaluation: 5-fold CV repeated 6 times = 30 accuracy values per method
% Subject permutations saved at startup so resume is reproducible.
%
% Methods:
%   1. Raw EEG
%   2. Per-epoch AR error
%   3. EO model
%   4. EC model
%   5. All data model
%   6. EO+EC model
%   7. Task T1/T2 model  (T1+T2 epochs from R03 R07 R11)
%   8. Task all model    (T0+T1+T2 epochs from R03 R07 R11)

addpath('C:\Users\saras\MATLAB\Projects\MASTER\toolboxes\eeglab2025.1.0');
addpath('C:\Users\saras\MATLAB\Projects\MASTER\AR');
[ALLEEG, EEG, CURRENTSET, ALLCOM] = eeglab('nogui');
clear all; close all;

preprocDir  = 'C:\Users\saras\MATLAB\Projects\MASTER\EEGnet\full_preprocessed';
resultsFile = 'C:\Users\saras\MATLAB\Projects\MASTER\EEGnet\results_T1T2.mat';
K_FOLDS     = 5;
N_REPEATS   = 6;
N_RUNS      = K_FOLDS * N_REPEATS;  % 25 od sleden run
MAX_EPOCHS  = 30;
p           = 20;
FS          = 160;
nrSubjects  = 109;
rec_task    = [3, 7, 11];
epochSec    = [0 4];
nSamples    = round(diff(epochSec) * FS);  % 640
nAR         = nSamples - p;               % 620
nCh         = 19;
nrClasses   = 2;

method_names = {'Raw','Per-epoch AR','EO model','EC model', ...
                'All data','EO+EC','Task T1/T2','Task all'};
n_methods = numel(method_names);

% fold boundaries — distributes 109 subjects as evenly as possible
fold_starts = round(linspace(1, nrSubjects + 1, K_FOLDS + 1));

% resume logic
if exist(resultsFile, 'file')
    fprintf('Resuming from saved results...\n');
    load(resultsFile, 'accuracies', 'acc_intra', 'subj_perms');
    if size(accuracies, 1) < N_RUNS
        accuracies = [accuracies; zeros(N_RUNS - size(accuracies,1), size(accuracies,2))];
        acc_intra  = [acc_intra;  zeros(N_RUNS - size(acc_intra,1),  1)];
    end
    if size(accuracies, 2) < n_methods
        accuracies = [accuracies, zeros(N_RUNS, n_methods - size(accuracies,2))];
    end
    startRun = find(all(accuracies == 0, 2), 1);
    if isempty(startRun)
        fprintf('All %d runs already complete.\n', N_RUNS); return;
    end
    fprintf('Resuming from run %d\n', startRun);
else
    accuracies = zeros(N_RUNS, n_methods);
    acc_intra  = zeros(N_RUNS, 1);
    subj_perms = zeros(N_REPEATS, nrSubjects);
    for rep = 1:N_REPEATS
        subj_perms(rep,:) = randperm(nrSubjects);
    end
    startRun = 1;
    save(resultsFile, 'accuracies', 'acc_intra', 'method_names', ...
         'N_RUNS', 'K_FOLDS', 'N_REPEATS', 'subj_perms');
end

for rep = 1:N_REPEATS
    idx = subj_perms(rep, :);

    for fold = 1:K_FOLDS
        run = (rep - 1) * K_FOLDS + fold;
        if run < startRun, continue; end

        fprintf('\n=== Rep %d/%d  Fold %d/%d  (run %d/%d) ===\n', ...
                rep, N_REPEATS, fold, K_FOLDS, run, N_RUNS);

        s = fold_starts(fold);
        e = fold_starts(fold + 1) - 1;
        testSubj  = idx(s:e);
        trainSubj = idx([1:s-1, e+1:end]);

        trX = initFeat(n_methods, nCh, nSamples, nAR);
        teX = initFeat(n_methods, nCh, nSamples, nAR);
        trY = [];  teY = [];
        rawPerSubj = cell(nrSubjects, 1);
        labPerSubj = cell(nrSubjects, 1);

        for si = 1:nrSubjects
            isTrain = ismember(si, trainSubj);
            isTest  = ismember(si, testSubj);
            if ~isTrain && ~isTest, continue; end

            bEO      = fitARfromRec(preprocDir, si, [1],          nCh, FS, p);
            bEC      = fitARfromRec(preprocDir, si, [2],          nCh, FS, p);
            bEOEC    = fitARfromRec(preprocDir, si, [1 2],        nCh, FS, p);
            bAll     = fitARfromRec(preprocDir, si, [1 2 3 7 11], nCh, FS, p);
            bTaskT   = fitARfromEpochs(preprocDir, si, [3 7 11], {'T1','T2'},       epochSec, nCh, FS, p);
            bTaskAll = fitARfromEpochs(preprocDir, si, [3 7 11], {'T0','T1','T2'}, epochSec, nCh, FS, p);

            subFeat = initFeat(n_methods, nCh, nSamples, nAR);
            subY    = [];

            for rec_nr = rec_task
                fname = fullfile(preprocDir, sprintf('S%03dR%02d.mat', si, rec_nr));
                if ~exist(fname,'file'), continue; end
                d = load(fname);
                if d.EEG.srate ~= FS, continue; end

                for ev = 1:2
                    if ev==1, evname='T1'; label=1; else evname='T2'; label=2; end
                    EEG_ep = pop_epoch(d.EEG, {evname}, epochSec);
                    if EEG_ep.trials == 0, continue; end
                    [nChD, nTpD, nTrD] = size(EEG_ep.data);
                    if nTpD ~= nSamples || nChD ~= nCh, continue; end

                    rawEp     = reshape(EEG_ep.data, nCh, nSamples, 1, nTrD);
                    epAR      = zeros(nCh, nAR, 1, nTrD);
                    epEO      = zeros(nCh, nAR, 1, nTrD);
                    epEC      = zeros(nCh, nAR, 1, nTrD);
                    epAll     = zeros(nCh, nAR, 1, nTrD);
                    epEOEC    = zeros(nCh, nAR, 1, nTrD);
                    epTaskT   = zeros(nCh, nAR, 1, nTrD);
                    epTaskAll = zeros(nCh, nAR, 1, nTrD);

                    for tr = 1:nTrD
                        for ch = 1:nCh
                            sig = EEG_ep.data(ch,:,tr)';
                            b   = fitAR(sig, p);
                            epAR(ch,:,1,tr) = predictAR(sig, b, p)';
                            if ~isempty(bEO),      epEO(ch,:,1,tr)      = predictAR(sig, bEO(ch,:)',     p)'; end
                            if ~isempty(bEC),      epEC(ch,:,1,tr)      = predictAR(sig, bEC(ch,:)',     p)'; end
                            if ~isempty(bAll),     epAll(ch,:,1,tr)     = predictAR(sig, bAll(ch,:)',    p)'; end
                            if ~isempty(bEOEC),    epEOEC(ch,:,1,tr)    = predictAR(sig, bEOEC(ch,:)',   p)'; end
                            if ~isempty(bTaskT),   epTaskT(ch,:,1,tr)   = predictAR(sig, bTaskT(ch,:)',  p)'; end
                            if ~isempty(bTaskAll), epTaskAll(ch,:,1,tr) = predictAR(sig, bTaskAll(ch,:)',p)'; end
                        end
                    end

                    subFeat{1} = cat(4, subFeat{1}, rawEp);
                    subFeat{2} = cat(4, subFeat{2}, epAR);
                    subFeat{3} = cat(4, subFeat{3}, epEO);
                    subFeat{4} = cat(4, subFeat{4}, epEC);
                    subFeat{5} = cat(4, subFeat{5}, epAll);
                    subFeat{6} = cat(4, subFeat{6}, epEOEC);
                    subFeat{7} = cat(4, subFeat{7}, epTaskT);
                    subFeat{8} = cat(4, subFeat{8}, epTaskAll);
                    subY = [subY, label * ones(1, nTrD)];
                end
            end

            if isempty(subY), continue; end
            for m = 1:n_methods
                if isTrain, trX{m} = cat(4, trX{m}, subFeat{m});
                else,        teX{m} = cat(4, teX{m}, subFeat{m}); end
            end
            if isTrain, trY = [trY, subY]; else teY = [teY, subY]; end
            rawPerSubj{si} = subFeat{1};
            labPerSubj{si} = subY;
        end

        trY_cat = categorical(trY', [1 2], {'T1','T2'});
        teY_cat = categorical(teY', [1 2], {'T1','T2'});

        for m = 1:n_methods
            plotMode = 'none';
            if run == 1 && m == 1, plotMode = 'training-progress'; end
            inputSize      = [nCh, size(trX{m},2), 1];
            [layers, opts] = EEGnet(inputSize, nrClasses, FS);
            opts = trainingOptions('adam','Shuffle','every-epoch', ...
                'MaxEpochs',MAX_EPOCHS,'miniBatchSize',50,'Verbose',true,'Plots',plotMode);
            net  = trainNetwork(trX{m}, trY_cat, layers, opts);
            pred = classify(net, teX{m});
            accuracies(run,m) = sum(pred==teY_cat) / numel(teY_cat) * 100;
            fprintf('  %-22s %.2f%%\n', method_names{m}, accuracies(run,m));
        end

        % intra-subject: epochs split 70/30 within each subject
        trXi = zeros(nCh, nSamples, 1, 0);
        teXi = zeros(nCh, nSamples, 1, 0);
        trYi = [];  teYi = [];
        for si = 1:nrSubjects
            if isempty(rawPerSubj{si}), continue; end
            nEp  = size(rawPerSubj{si}, 4);
            ii   = randperm(nEp);
            nTr2 = round(0.7 * nEp);
            trXi = cat(4, trXi, rawPerSubj{si}(:,:,:,ii(1:nTr2)));
            teXi = cat(4, teXi, rawPerSubj{si}(:,:,:,ii(nTr2+1:end)));
            trYi = [trYi, labPerSubj{si}(ii(1:nTr2))];
            teYi = [teYi, labPerSubj{si}(ii(nTr2+1:end))];
        end
        trYi_cat = categorical(trYi', [1 2], {'T1','T2'});
        teYi_cat = categorical(teYi', [1 2], {'T1','T2'});
        [layers, opts] = EEGnet([nCh, nSamples, 1], nrClasses, FS);
        opts = trainingOptions('adam','Shuffle','every-epoch', ...
            'MaxEpochs',MAX_EPOCHS,'miniBatchSize',50,'Verbose',true,'Plots','none');
        net  = trainNetwork(trXi, trYi_cat, layers, opts);
        pred = classify(net, teXi);
        acc_intra(run) = sum(pred==teYi_cat) / numel(teYi_cat) * 100;
        fprintf('  %-22s %.2f%%  (intra-subject)\n', 'Raw intra-subj', acc_intra(run));

        save(resultsFile, 'accuracies', 'acc_intra', 'method_names', ...
             'N_RUNS', 'K_FOLDS', 'N_REPEATS', 'subj_perms');
        fprintf('  Run %d saved.\n', run);
    end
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
        for ch = 1:nCh, allSig{ch} = [allSig{ch}; d.EEG.data(ch,:)']; end
    end
    if all(cellfun(@isempty, allSig)), betas = []; return; end
    betas = zeros(nCh, p);
    for ch = 1:nCh
        if ~isempty(allSig{ch}), betas(ch,:) = fitAR(allSig{ch}, p)'; end
    end
end

function betas = fitARfromEpochs(preprocDir, si, rec_list, epoch_types, epochSec, nCh, FS, p)
    allSig   = cell(nCh, 1);
    for ch = 1:nCh, allSig{ch} = []; end
    nSamples = round(diff(epochSec) * FS);
    for rec_nr = rec_list
        fname = fullfile(preprocDir, sprintf('S%03dR%02d.mat', si, rec_nr));
        if ~exist(fname,'file'), continue; end
        d = load(fname);
        if d.EEG.srate ~= FS || size(d.EEG.data,1) ~= nCh, continue; end
        for et = 1:numel(epoch_types)
            EEG_ep = pop_epoch(d.EEG, {epoch_types{et}}, epochSec);
            if EEG_ep.trials == 0, continue; end
            [nChD, nTpD, nTrD] = size(EEG_ep.data);
            if nTpD ~= nSamples || nChD ~= nCh, continue; end
            for tr = 1:nTrD
                for ch = 1:nCh
                    allSig{ch} = [allSig{ch}; EEG_ep.data(ch,:,tr)'];
                end
            end
        end
    end
    if all(cellfun(@isempty, allSig)), betas = []; return; end
    betas = zeros(nCh, p);
    for ch = 1:nCh
        if ~isempty(allSig{ch}), betas(ch,:) = fitAR(allSig{ch}, p)'; end
    end
end