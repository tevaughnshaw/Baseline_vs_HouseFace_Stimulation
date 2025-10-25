%% Analyzing High-Dimensional ECoG Data Project

load ('mp4_fixation.mat');
%%
% Get participants and sanity check for 19 total
numParticipants = numel(data);
disp(['Number of participants: ', num2str(numParticipants)]);

% Loop through participants and inspect the size of each data matrix
for i = 1:numParticipants
    fprintf('Participant %d: Size of data = %s\n', i, mat2str(size(data{i})));
end

% Create a cell array to store the average activity for each participant
avgActivityAll = cell(numParticipants, 1);
% Sampling rate (Hz)
fs = 1000; % 1000 samples per second
% Cell array to store the power spectral density (PSD) results for each 
% participant
psdAll = cell(numParticipants, 1);

% Frequency vector (for plotting PSD later)
frequencies = linspace(0, fs / 2, 512);

% Loop through all participants
% Get the data for the current participant
% Average across electrodes
% Display progress
for p = 1:numParticipants
    
    participantData = data{p}; % Size: mxn (m = samples, n = electrodes)
    % Average across columns (n electrodes)
    avgActivityAll{p} = mean(participantData, 2);
    avgActivity = avgActivityAll{p};
    % Compute PSD using Welch's method
    [pxx, f] = pwelch(avgActivity, hamming(1024), 512, 1024, fs);
    psdAll{p} = {f, pxx}; % Store the frequencies and PSD values
   % Plot PSD for current participant
    hold on; % Keep previous plots
    plot(f, 10 * log10(pxx)); % Convert power to dB scale
end
% Customize plot for all participants
xlabel('Frequency (Hz)');
ylabel('Power (dB)');
title('Power Spectrum Density for All Participants');
xlim([0 100]); % Focus on the frequency range of interest
legend(arrayfun(@(x) ['Participant ', num2str(x)], 1:numParticipants, 'UniformOutput', false), ...
    'Location', 'northeastoutside', 'Orientation', 'vertical');

hold off;

% Visualize averaged activity for all participants

figure;
for k = 1:numParticipants
    subplot(ceil(numParticipants / 3), 3, k);
    plot((1:length(avgActivityAll{k})) / fs, avgActivityAll{k});
    xlabel('Time (s)');
    ylabel('Amplitude (\muV)');
    title(['Participant ', num2str(k)]);
end
sgtitle('Average Neural Activity for All Participants');

%% Compute Power in Specific Frequency Bands
% Define frequency bands (Hz)
bands = [1 4; 4 8; 8 12; 12 30; 30 100];
bandNames = {'Delta', 'Theta', 'Alpha', 'Beta', 'Gamma'};

% Create a matrix to store band-specific power for all participants
bandPower = zeros(numParticipants, size(bands, 1));

% Loop through participants and compute power in each band
for p = 1:numParticipants
    % Extract PSD and frequency for this participant
    f = psdAll{p}{1};
    pxx = psdAll{p}{2};
    
    % Compute power for each band
    for b = 1:size(bands, 1)
        bandIdx = f >= bands(b, 1) & f <= bands(b, 2); % Indices for the current band
        bandPower(p, b) = sum(pxx(bandIdx)); % Integrate power in the band
    end
end

% Visualize band power across participants
figure;
for b = 1:size(bands, 1)
    subplot(size(bands, 1), 1, b);
    bar(bandPower(:, b));
    xlabel('Participant');
    ylabel('Power');
    title([bandNames{b}, ' Band Power']);
end
sgtitle('Power in Different Frequency Bands Across Participants');

%% Part 2 House/Face Stimulus Task
load('mp4_house_face.mat');

houseParticipants = numel(task_data);

%% Step 1: Load and Preprocess Data

fs = task_data{1}.srate; % Sampling frequency (1000 Hz)
lowCutoff = 1;  % Low-pass cutoff frequency (Hz)
highCutoff = 100; % High-pass cutoff frequency (Hz)

% Bandpass filter design from 1 Hz to 100 Hz to focus on relevent frequency
[b, a] = butter(4, [1 100] / (fs / 2), 'bandpass');

% Event codes
baselineCode = 101;
houseCodes = 1:50;
faceCodes = 51:100;

%% Step 2: Preprocess Data and Compute STFT for All Participants
allSpectrograms = cell(houseParticipants, 1); %14x1

for p = 1:houseParticipants
    fprintf('Processing Participant %d...\n', p);
    
    % Reassign sampling frequency
    fs = task_data{1}.srate;
    % Extract participant data
    participantData = task_data{p}.data; % Neural data (samples x electrodes)
    participantStim = task_data{p}.stim; % Stimulus data (samples x 1)
    
    % Downsample data
    desiredFs = 250; % Desired sampling frequency (e.g., 250 Hz)
    downsampleFactor = fs / desiredFs; % 4 - every 4th sample from original is taken

    if mod(fs, desiredFs) ~= 0
        error('The original sampling rate must be a multiple of the desired sampling rate.');
    end

    participantData = resample(participantData, 1, downsampleFactor); % 1 meaning no scaling to signal values, 67850x58
    participantStim = resample(participantStim, 1, downsampleFactor); % 67850x1 after downsample

    % Bandpass filter
    filteredData = filtfilt(b, a, participantData);

    % STFT parameters
    winSize = 400; % 400 ms window
    overlap = round(0.5*winSize); % 50% overlap -> 200 samples
    nFFT = 512; % FFT points (Fs*2)

    % Compute STFT for each electrode
    spectrograms = cell(size(filteredData, 2), 1); % channelsx1 cell
    % Update sampling frequency
    fs = desiredFs;
    for ch = 1:size(filteredData, 2) % number channels for participant
        [s, f, t] = spectrogram(filteredData(:, ch), winSize, overlap, nFFT, fs); % STFT
        spectrograms{ch} = struct('S', s, 'F', f, 'T', t);
    end

    % Store results
    allSpectrograms{p} = spectrograms;
end

%% Step 3: Compare House/Face Spectrograms with Baseline
% Define frequency bands
freqBands = struct('Delta', [1, 4], 'Theta', [4, 8], 'Alpha', [8, 12], ...
                   'Beta', [12, 30], 'Gamma', [30, 100]);

% Define event codes for house, face, and baseline
eventCodes = struct('House', houseCodes, 'Face', faceCodes, 'Baseline', baselineCode);

% Initialize storage for condition powers
allConditionPowers = cell(houseParticipants, 1);

for p = 1:houseParticipants
    fprintf('Analysing Participant %d...\n', p);

   % Initialize a cell array to store spectrogram data for each channel
    spectrograms = cell(size(allSpectrograms{p}, 1), 1);

    % Extract the spectrograms for each channel from the participant's allSpectrograms
    for ch = 1:size(allSpectrograms{p}, 1)
        % Get the spectrogram data (S, F, T) for the current channel
        spectrogramData = allSpectrograms{p}{ch};
        
        % Store the spectrogram for the channel in spectrograms
        spectrograms{ch} = struct('S', spectrogramData.S, 'F', spectrogramData.F, 'T', spectrogramData.T);
    end
    % Storage for condition powers for this participant
    participantConditionPowers = struct();

    % Loop over event types (House, Face, Baseline)
    for eventName = fieldnames(eventCodes)'
        currentEvent = eventName{1};
        currentEventCodes = eventCodes.(currentEvent);

        % Compute average power for the current condition
        participantConditionPowers.(currentEvent) = computeConditionPower(spectrograms, participantStim, currentEventCodes, freqBands);
    end

    % Store the results
    allConditionPowers{p} = participantConditionPowers;
end

%% Step 4 - Statistical Analysis: T-test Comparison
% Initialize results storage
comparisonResults = cell(houseParticipants, numel(fieldnames(freqBands)));
% Loop over participants to perform statistical analysis
for p=1:houseParticipants
    fprintf('Performing Statistical Analysis for Participant %d...\n', p);
    
    % Get the participant's condition powers
    participantConditionPowers = allConditionPowers{p};

    % Loop over frequency bands
    bandNames = fieldnames(freqBands);
    for g = 1:numel(bandNames)
        bandName = bandNames{g};

        % Extract power values for the current band
        housePowers = participantConditionPowers.House.(bandName);
        facePowers = participantConditionPowers.Face.(bandName);
        baselinePowers = participantConditionPowers.Baseline.(bandName);

        % Check if all values are NaN for the current condition and band
        if all(isnan(housePowers)) || all(isnan(facePowers)) || all(isnan(baselinePowers))
            % warning('Participant %d has NaN values for %s in one or more conditions. Skipping analysis for this band.', p, bandName);
            continue;  % Skip to the next frequency band
        end

        % Perform t-tests for condition comparisons
        % ttest2 different participants, independent data compares two
        % samples
        [hHouseBase, pHouseBase] = ttest2(housePowers, baselinePowers, 'Alpha', 0.05, 'Vartype', 'unequal');
        [hFaceBase, pFaceBase] = ttest2(facePowers, baselinePowers, 'Alpha', 0.05, 'Vartype', 'unequal');

        % Store the results for statistical comparison
        comparisonResults{p, g} = struct('BandName', bandName, ...
                                         'HouseBaselinePValue', pHouseBase, ...
                                         'FaceBaselinePValue', pFaceBase, ...
                                         'HouseMean', mean(housePowers, 'omitnan'), ...
                                         'FaceMean', mean(facePowers, 'omitnan'), ...
                                         'BaselineMean', mean(baselinePowers, 'omitnan'));
    end
end

%% Step 5: Plot results across participants
figure;
for g = 1:numel(bandNames)
    % Filter out empty cells
    validEntries = cellfun(@(x) ~isempty(x) && isfield(x, 'HouseMean') && isfield(x, 'FaceMean') && isfield(x, 'BaselineMean'), comparisonResults(:, g));
    validResults = comparisonResults(validEntries, g);

    if isempty(validResults)
        warning('No valid data for frequency band %s. Skipping plot.', bandNames{g});
        continue; % Skip this band if there are no valid results
    end

    % Gather mean power for all participants
    houseMeans = cellfun(@(x) x.HouseMean, validResults, 'UniformOutput', true);
    faceMeans = cellfun(@(x) x.FaceMean, validResults, 'UniformOutput', true);
    baselineMeans = cellfun(@(x) x.BaselineMean, validResults, 'UniformOutput', true);

    % Compute overall means and standard deviations, excluding NaNs
    houseMean = mean(houseMeans, 'omitnan');
    faceMean = mean(faceMeans, 'omitnan');
    baselineMean = mean(baselineMeans, 'omitnan');
    houseStd = std(houseMeans, 'omitnan');
    faceStd = std(faceMeans, 'omitnan');
    baselineStd = std(baselineMeans, 'omitnan');

    % Plot bar graph with different colors
    subplot(ceil(numel(bandNames) / 2), 2, g);
    barHandles = bar([houseMean, faceMean, baselineMean]);

    % Set different colors for each bar
    barHandles.FaceColor = 'flat';
    barHandles.CData(1, :) = [0.2, 0.6, 0.2];  % Green for House
    barHandles.CData(2, :) = [0.6, 0.2, 0.2];  % Red for Face
    barHandles.CData(3, :) = [0.2, 0.2, 0.6];  % Blue for Baseline

    % Format plot
    set(gca, 'XTick', 1:3, 'XTickLabel', {'House', 'Face', 'Baseline'});
    title([bandNames{g}, ' Band']);
    ylabel('Mean Power (\muV^2/Hz)');
end

sgtitle('Power Comparison Across Frequency Bands');
%% Plot Electrode locations for Participants
% Set the radius for the head circle
headRadius = 1;

% Create a figure for the plot
figure;

% Loop through each participant (14 participants assumed)
for p = 1:length(loc)
    % Create a subplot for each participant
    subplot(4, 4, p);  % Adjust the subplot layout to fit 14 plots (4x4 grid)

    % Extract the electrode coordinates for the current participant
    electrodes = loc{p};  % Each entry is a matrix (n_channels x 3)

    % Extract the x and y coordinates (ignore z-coordinate for the 2D plot)
    electrode2D = electrodes(:, 1:2);

    % Normalize the electrode positions to fit within the unit circle (radius = 1)
    maxDist = max(sqrt(sum(electrode2D.^2, 2)));  % Calculate the max distance from the origin
    electrode2D = electrode2D / maxDist * headRadius;  % Normalize

    % Plot the head as a circle
    theta = linspace(0, 2*pi, 100);
    xHead = headRadius * cos(theta);
    yHead = headRadius * sin(theta);
    plot(xHead, yHead, 'k', 'LineWidth', 2);
    hold on;

    % Plot the electrode locations for the current participant in a unique color
    scatter(electrode2D(:,1), electrode2D(:,2), 20, 'filled', 'MarkerFaceColor', rand(1,3)); % Random color per participant

    % Formatting the plot for each participant
    axis equal;
    xlabel('X');
    ylabel('Y');
    title(['Participant ', num2str(p)]);
    axis([-1.2, 1.2, -1.2, 1.2]);  % Set axis limits for a consistent view
    hold off;
end

sgtitle('Electrode Locations Across Participants');  % Title for the whole figure