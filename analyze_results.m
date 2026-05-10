% analyze_results.m
% Load saved experiment results and run statistical analysis.
% Run this after experiment scripts finish.
%

clear all; close all;

resultsDir = 'C:\Users\saras\MATLAB\Projects\MASTER\EEGnet';

experiments = {
    'results_T1T2.mat',   'T1 vs T2';
    'results_T0Task.mat', 'T0 vs Task';
    'results_EOEC.mat',   'EO vs EC'
};

for ex = 1:size(experiments, 1)
    fname      = fullfile(resultsDir, experiments{ex,1});
    expLabel   = experiments{ex,2};

    if ~exist(fname, 'file')
        fprintf('Missing: %s — run the experiment first.\n', fname);
        continue;
    end

    load(fname, 'accuracies', 'method_names', 'N_RUNS');

    n_methods    = numel(method_names);
    runsComplete = find(~all(accuracies == 0, 2), 1, 'last');

    fprintf('\n=== %s (%d/%d runs complete) ===\n', expLabel, runsComplete, N_RUNS);
    fprintf('%-22s  %8s  %8s  %8s  %8s\n', 'Method', 'Mean%', 'Std%', 'Min%', 'Max%');
    fprintf('%s\n', repmat('-', 1, 60));

    acc = accuracies(1:runsComplete, :);

    for m = 1:n_methods
        fprintf('%-22s  %7.2f%%  %7.2f%%  %7.2f%%  %7.2f%%\n', ...
            method_names{m}, mean(acc(:,m)), std(acc(:,m)), ...
            min(acc(:,m)), max(acc(:,m)));
    end

    % print raw accuracy per run
    fprintf('\nPer-run accuracies:\n');
    fprintf('%-6s', 'Run');
    for m = 1:n_methods, fprintf('  %-14s', method_names{m}); end
    fprintf('\n');
    for r = 1:runsComplete
        fprintf('%-6d', r);
        for m = 1:n_methods, fprintf('  %-14.2f', acc(r,m)); end
        fprintf('\n');
    end

    if runsComplete < 3
        fprintf('\nNot enough runs for statistical analysis (need at least 3).\n');
        continue;
    end

    % statistical analysis
    fprintf('\nStatistical analysis:\n');
    try
        [p_val, ~, stats] = anova1(acc, [], 'off');
        fprintf('  ANOVA p-value: %.4f\n', p_val);
        if p_val < 0.05
            fprintf('  Significant difference between methods (p < 0.05)\n');
        else
            fprintf('  No significant difference between methods\n');
        end
        figure('Name', sprintf('%s — Multiple Comparison', expLabel), ...
            'Color','w','Position',[100 100 700 400]);
        results = multcompare(stats);
        title(sprintf('%s — Multiple Comparison of Methods', expLabel));
        save(fname, 'accuracies', 'method_names', 'N_RUNS', 'p_val', 'results', '-append');
    catch ME
        fprintf('  Statistics toolbox not available: %s\n', ME.message);
        fprintf('  Raw results saved, install Statistics and Machine Learning Toolbox to run ANOVA.\n');
    end

    % boxplot
    figure('Name', sprintf('%s — Accuracy Distribution', expLabel), ...
        'Color','w','Position',[100 550 900 400]);
    boxplot(acc, 'Labels', method_names);
    ylabel('Accuracy (%)');
    title(sprintf('%s — Accuracy Distribution over %d Runs', expLabel, runsComplete));
    yline(50, 'r--', 'Chance');
    grid on;
end