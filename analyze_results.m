% analyze_results.m
% Load saved experiment results and run statistical analysis.
% Run this AFTER experiment scripts finish — no rerunning needed.
% Works with partial results too.

clear all; close all;

resultsDir = 'C:\Users\saras\MATLAB\Projects\MASTER\EEGnet';

experiments = {
    'results_T1T2.mat',   'T1 vs T2',   {'T1','T2'};
    'results_T0Task.mat', 'T0 vs Task', {'T0','Task'};
    'results_EOEC.mat',   'EO vs EC',   {'EO','EC'}
};

for ex = 1:size(experiments, 1)
    fname    = fullfile(resultsDir, experiments{ex,1});
    expLabel = experiments{ex,2};

    if ~exist(fname, 'file')
        fprintf('Missing: %s — run the experiment first.\n\n', fname);
        continue;
    end

    S = load(fname);
    accuracies   = S.accuracies;
    method_names = S.method_names;
    N_RUNS       = S.N_RUNS;
    acc_intra    = S.acc_intra;

    n_methods    = numel(method_names);
    runsComplete = find(~all(accuracies == 0, 2), 1, 'last');
    if isempty(runsComplete), runsComplete = 0; end

    fprintf('\n=== %s (%d/%d runs complete) ===\n', expLabel, runsComplete, N_RUNS);

    if runsComplete == 0
        fprintf('No runs complete yet.\n\n');
        continue;
    end

    acc   = accuracies(1:runsComplete, :);
    intra = acc_intra(1:runsComplete);

    % summary table
    fprintf('%-22s  %8s  %8s  %8s  %8s\n', 'Method', 'Mean%', 'Std%', 'Min%', 'Max%');
    fprintf('%s\n', repmat('-',1,62));
    for m = 1:n_methods
        fprintf('%-22s  %7.2f%%  %7.2f%%  %7.2f%%  %7.2f%%\n', ...
            method_names{m}, mean(acc(:,m)), std(acc(:,m)), ...
            min(acc(:,m)), max(acc(:,m)));
    end
    fprintf('%-22s  %7.2f%%  %7.2f%%  %7.2f%%  %7.2f%%  (intra-subject)\n', ...
        'Raw intra-subj', mean(intra), std(intra), min(intra), max(intra));

    % per-run table
    fprintf('\nPer-run accuracies:\n');
    fprintf('%-6s', 'Run');
    for m = 1:n_methods, fprintf('  %-14s', method_names{m}); end
    fprintf('  %-14s\n', 'Intra-subj');
    for r = 1:runsComplete
        fprintf('%-6d', r);
        for m = 1:n_methods, fprintf('  %-14.2f', acc(r,m)); end
        fprintf('  %-14.2f\n', intra(r));
    end

    if runsComplete < 3
        fprintf('\nNot enough runs for statistical analysis (need at least 3).\n\n');
        continue;
    end

    % statistical analysis on inter-subject methods
    fprintf('\nStatistical analysis (inter-subject methods):\n');
    try
        [p_val, ~, stats] = anova1(acc, [], 'off');
        % alternative: [p_val, ~, stats] = friedman(acc, 1, 'off');
        fprintf('  ANOVA p-value: %.4f\n', p_val);
        if p_val < 0.05
            fprintf('  Significant difference between methods (p < 0.05)\n');
        else
            fprintf('  No significant difference between methods\n');
        end
        figure('Name', sprintf('%s — Multiple Comparison', expLabel), ...
            'Color','w','Position',[100 100 750 420]);
        results = multcompare(stats)

        title(sprintf('%s — Pairwise Method Comparison', expLabel));
        save(fname, '-append', 'p_val', 'results');
    catch ME
        fprintf('  Statistics toolbox error: %s\n', ME.message);
    end

    % boxplot including intra-subject
    allAcc   = [acc, intra];
    allNames = [method_names, {'Intra-subj Raw'}];

    figure('Name', sprintf('%s — Accuracy Distribution', expLabel), ...
        'Color','w','Position',[100 550 1000 420]);
    boxplot(allAcc, 'Labels', allNames);
    ylabel('Accuracy (%)');
    title(sprintf('%s — Accuracy Distribution over %d Runs', expLabel, runsComplete));
    yline(50, 'r--', 'Chance level');
    grid on;
    xtickangle(30);

    fprintf('\n');
end