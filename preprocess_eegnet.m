% preprocess_eegnet.m
% Preprocesses all subjects and saves cleaned EEG data for T1/T2 classification
% Run once - skips already processed files if interrupted and restarted
%
%   R01        - baseline eyes open
%   R02        - baseline eyes closed
%   R03,R07,R11 - Task 1: real left/right fist       (contain T1, T2)
%   R04,R08,R12 - Task 2: imagined left/right fist   (contain T1, T2)
%   R05,R09,R13 - Task 3: real both fists/feet       (contain T1, T2)
%   R06,R10,R14 - Task 4: imagined both fists/feet   (contain T1, T2)

clear all; close all;
addpath('C:\Users\saras\MATLAB\Projects\MASTER\toolboxes\eeglab2025.1.0');
[ALLEEG, EEG, CURRENTSET, ALLCOM] = eeglab('nogui');

basedir = 'C:\Users\saras\MATLAB\Projects\MASTER\full_data\files';
savedir = 'C:\Users\saras\MATLAB\Projects\MASTER\EEGnet\full_preprocessed';

% create save folder if it doesnt exist
if ~exist(savedir, 'dir'), mkdir(savedir); end

% all task runs across the 3 repetitions of each task
rec_numbers = [1, 2, 3, 4, 7, 8, 11, 12];

for subject = 1:109
    for rec_nr = rec_numbers

        savename = fullfile(savedir, sprintf('S%03dR%02d.mat', subject, rec_nr));

        % skip if already preprocessed
        if exist(savename, 'file')
            fprintf('Skipping S%03d R%02d (already done)\n', subject, rec_nr);
            continue;
        end

        % check edf file exists
        edfpath = fullfile(basedir, ...
            sprintf('S%03d', subject), ...
            sprintf('S%03dR%02d.edf', subject, rec_nr));
        if ~exist(edfpath, 'file')
            fprintf('Missing: %s\n', edfpath);
            continue;
        end

        fprintf('Processing S%03d R%02d...\n', subject, rec_nr);

        % load
        EEG = pop_biosig(edfpath);

        % check sampling frequency
        fprintf('  srate = %d Hz\n', EEG.srate);

        % load electrode positions
        EEG = pop_chanedit(EEG, 'load', ...
            {fullfile(basedir, 'BCI2000.locs') 'filetype' 'autodetect'});

        % fix event naming
        EEG = pop_selectevent(EEG, 'type', 'condition 3', 'renametype', 'T2');

        % filter - remove noise below 1Hz
        EEG = pop_eegfiltnew(EEG, 'locutoff', 1);

        % re-reference to average
        EEG = pop_reref(EEG, []);

        % ICA artefact removal
        % ICA artefact removal
try
    EEG = pop_runica(EEG, 'icatype', 'runica', 'extended', 1, 'interrupt', 'off');
    EEG = pop_iclabel(EEG, 'default');
    EEG = pop_icflag(EEG, [NaN NaN;0.9 1;0.9 1;NaN NaN;NaN NaN;NaN NaN;NaN NaN]);
    EEG = pop_subcomp(EEG, [], 0);
catch ME
    fprintf('  WARNING: ICA failed for S%03d R%02d - saving without ICA\n', subject, rec_nr);
    fprintf('  Error: %s\n', ME.message);
end

        % select 19 channels
        EEG = pop_select(EEG, 'channel', ...
            {'C3','Cz','C4','Fp1','Fp2','F7','F3','Fz','F4','F8', ...
             'T7','T8','P7','P3','Pz','P4','P8','O1','O2'});

        % save
        save(savename, 'EEG');
        fprintf('  Saved: %s\n', savename);
    end
end

fprintf('\nDone.\n');