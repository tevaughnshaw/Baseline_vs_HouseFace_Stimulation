%% Supporting Function: computeConditionPower
% This function computes the average power in the defined frequency bands 
% for each condition based on the spectrograms and stimulus data.
function conditionPower = computeConditionPower(spectrograms, participantStim, eventCodes, freqBands)
    % Input:
    % spectrogramData - struct containing S (spectrogram matrix), 
    % F (frequency vector), and T (time vector) for one channel
    % participantStim - vector of stimulus codes corresponding to 
    % time points
    % eventCodes      - the codes of interest (e.g., House, Face, 
    % or Baseline)
    % freqBands       - structure defining frequency bands (e.g., Delta, 
    % Theta, Alpha, etc.)
    
    % Output:
    % conditionPower  - structure with power values for each frequency band

    % Initialize output structure
    conditionPower = struct();

    % Initialize container to store per-channel power values
    channelPowers = cell(length(spectrograms), 1);

    % Loop through channels in the spectrograms cell array
    for ch = 1:length(spectrograms)
        % Extract spectrogram data for the channel
        spectrogramData = spectrograms{ch};
        S = spectrogramData.S;  % Spectrogram matrix (frequency x time)
        F = spectrogramData.F;  % Frequency vector
        T = spectrogramData.T;  % Time vector

        % Resample participantStim to match the time vector length
        resampledStim = resample(participantStim, length(T), length(participantStim));
        roundStim = round(resampledStim);  % Round to match integer event codes

        % Get event indices where the stimulus matches the event codes
        eventIndices = ismember(roundStim, eventCodes);

        % Initialize temporary structure to hold power for each frequency band
        channelBandPower = struct();

        % Loop over frequency bands
        for bandName = fieldnames(freqBands)'
            bandName = bandName{1};  % Get the name of the frequency band

            % Define frequency range for this band
            freqRange = freqBands.(bandName);
            freqIdx = F >= freqRange(1) & F <= freqRange(2);

            % Check for valid frequency and event indices
            if ~any(freqIdx) || ~any(eventIndices)
                channelBandPower.(bandName) = NaN;  % Assign NaN if no valid indices
                continue;
            end

            % Compute the average power in the frequency band for this channel
            power = mean(abs(S(freqIdx, eventIndices)).^2, 'all');  % Average power
            channelBandPower.(bandName) = power;
        end

        % Store channel-specific band power
        channelPowers{ch} = channelBandPower;
    end
     % Average power across channels for each frequency band
    bandNames = fieldnames(freqBands);
    for bandName = bandNames'
        bandName = bandName{1};  % Extract band name
        channelMeans = cellfun(@(x) x.(bandName), channelPowers, 'UniformOutput', true);
        conditionPower.(bandName) = mean(channelMeans, 'omitnan');  % Average across channels, ignore NaN
    end
end