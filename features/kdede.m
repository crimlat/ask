% Gaussian KDE differential entropy on the original amplitude scale.
assert(~isempty(getenv('EEG_DATA')), 'Set EEG_DATA first');
inputRootFolder = ...
    fullfile(getenv('EEG_DATA'),'filtered');
outputRootFolder = ...
    fullfile(getenv('EEG_DATA'),'kdede');
fs = 1000;
stimStartPoint = 1001;
postStimLength = 1000;
analysisEndPoint = ...
    stimStartPoint + postStimLength - 1;
windowSettings_ms = [
     200    50
     500    50
     500   125
     300    75
     300    50
    1000  1000
];
conditions = {'consistent', 'inconsistent'};
groupFolders = {'1', '2', '3'};
bandNames = {'Delta', 'Theta', 'Alpha', 'Beta', 'gamma'};
kdeOptions.bandwidthCoefficient = 1.2;
kdeOptions.iqrDivisor = 1.34;
kdeOptions.tailBandwidths = 6;
kdeOptions.minGridPoints = 1024;
kdeOptions.gridPointsPerBandwidth = 8;
kdeOptions.maxGridPoints = 65536;
kdeOptions.blockSize = 128;
kdeOptions.massTolerance = 1e-5;
if ~exist(inputRootFolder, 'dir')
    error('Missing input: %s', inputRootFolder);
end
if ~exist(outputRootFolder, 'dir')
    mkdir(outputRootFolder);
end
windowSettings_samples = ...
    round(windowSettings_ms * fs / 1000);
assert(all(windowSettings_samples(:, 1) >= 3), ...
    'At least three samples per window are required.');
assert(all(windowSettings_samples(:, 1) <= postStimLength), ...
    'Window exceeds the poststimulus interval.');
assert(all(windowSettings_samples(:, 2) >= 1), ...
    'Step must be positive.');
assert(analysisEndPoint <= 2000, ...
    'Analysis interval exceeds epoch length.');
for condIdx = 1:numel(conditions)
    conditionName = conditions{condIdx};
    for groupIdx = 1:numel(groupFolders)
        groupName = groupFolders{groupIdx};
        for bandIdx = 1:numel(bandNames)
            bandName = bandNames{bandIdx};
            inputPath = fullfile( ...
                inputRootFolder, ...
                conditionName, ...
                groupName, ...
                bandName);
            if ~exist(inputPath, 'dir')
                warning('KDEDE:MissingFolder', ...
                    'Missing folder: %s', inputPath);
                error('Incomplete input. Check the file or directory reported above.');
            end
            files = dir(fullfile(inputPath, '*.mat'));
            if isempty(files)
                warning('KDEDE:NoFiles', ...
                    'No MAT files in %s', inputPath);
                error('Incomplete input. Check the file or directory reported above.');
            end
            for fileIdx = 1:numel(files)
                fileName = files(fileIdx).name;
                filePath = fullfile(inputPath, fileName);
                    S = load(filePath, 'Value');
                    assert(isfield(S, 'Value'), ...
                        'Missing Value.');
                    data7 = S.Value;
                    assert( ...
                        isnumeric(data7) && ...
                        isreal(data7) && ...
                        isequal(size(data7), [7 2000]), ...
                        'Expected a real 7 x 2000 matrix.');
                    data7 = double(data7);
                for settingIdx = 1:size(windowSettings_ms, 1)
                    winLength_ms = ...
                        windowSettings_ms(settingIdx, 1);
                    stepLength_ms = ...
                        windowSettings_ms(settingIdx, 2);
                    winLength = ...
                        windowSettings_samples(settingIdx, 1);
                    stepLength = ...
                        windowSettings_samples(settingIdx, 2);
                    settingName = sprintf( ...
                        'win%d_step%d', ...
                        winLength_ms, stepLength_ms);
                        starts = stimStartPoint : stepLength : ...
                            (analysisEndPoint - winLength + 1);
                        nWindows = numel(starts);
                        DE = NaN(7, nWindows);
                        actualBandwidth = NaN(7, nWindows);
                        for netIdx = 1:7
                            for w = 1:nWindows
                                st = starts(w);
                                ed = st + winLength - 1;
                                xWin = data7(netIdx, st:ed);
                                [DE(netIdx, w), ...
                                    actualBandwidth(netIdx, w)] = ...
                                    kde_de_window( ...
                                    xWin, kdeOptions);
                            end
                        end
                        params = struct();
                        params.method = 'KDE-DE';
                        params.kernel = 'Gaussian';
                        params.bandwidthRule = ...
                            ['1.2*min(sampleSD,IQR/1.34)*n^(-1/5); ' ...
                             'zero IQR falls back to sampleSD'];
                        params.actualBandwidth = actualBandwidth;
                        params.kdeOptions = kdeOptions;
                        params.logBase = 'e';
                        params.originalAmplitudeScaleRestored = true;
                        params.fs = fs;
                        params.stimStartPoint = stimStartPoint;
                        params.winLength_ms = winLength_ms;
                        params.stepLength_ms = stepLength_ms;
                        params.windowStartTimes_ms = ...
                            (starts - stimStartPoint) / fs * 1000;
                        params.invalidWindowPolicy = ...
                            'NaN; no sample removal';
                        outputPath = fullfile( ...
                            outputRootFolder, ...
                            settingName, ...
                            conditionName, ...
                            groupName, ...
                            bandName);
                        if ~exist(outputPath, 'dir')
                            mkdir(outputPath);
                        end
                        save(fullfile(outputPath, fileName), ...
                            'DE', 'params');
                        nInvalid = sum(~isfinite(DE(:)));
                        if nInvalid > 0
                            warning('KDEDE:InvalidWindows', ...
                                ['%s / %s: %d invalid windows ' ...
                                 'stored as NaN.'], ...
                                fileName, settingName, nInvalid);
                        end
                end
            end
        end
    end
end
function [H, bandwidth] = kde_de_window(x, options)
    H = NaN;
    bandwidth = NaN;
    x = double(x(:));
    n = numel(x);
    if n < 3 || any(~isfinite(x))
        return;
    end
    s = std(x, 0);
    if ~isfinite(s) || s <= 0
        return;
    end
    z = (x - mean(x)) / s;
    q = interp1( ...
        (0:n-1)' / (n-1), ...
        sort(z), ...
        [0.25 0.75], ...
        'linear');
    iqrValue = q(2) - q(1);
    scale = min( ...
        std(z, 0), ...
        iqrValue / options.iqrDivisor);
    if scale <= 0
        scale = std(z, 0);
    end
    h = options.bandwidthCoefficient ...
        * scale ...
        * n^(-1/5);
    bandwidth = s * h;
    if ~isfinite(h) || h <= 0
        return;
    end
    lo = min(z) - options.tailBandwidths * h;
    hi = max(z) + options.tailBandwidths * h;
    nGrid = max( ...
        options.minGridPoints, ...
        ceil( ...
        (hi - lo) / ...
        (h / options.gridPointsPerBandwidth)) + 1);
    if ~isfinite(nGrid) || nGrid > options.maxGridPoints
        warning('KDEDE:GridLimit', ...
            'Integration grid limit exceeded.');
        return;
    end
    grid = linspace(lo, hi, nGrid)';
    density = zeros(nGrid, 1);
    for first = 1:options.blockSize:n
        last = min( ...
            first + options.blockSize - 1, n);
        u = bsxfun( ...
            @minus, ...
            grid, ...
            z(first:last)') / h;
        density = density ...
            + sum(exp(-0.5 * u.^2), 2);
    end
    density = density / ...
        (n * h * sqrt(2*pi));
    mass = trapz(grid, density);
    if ~isfinite(mass) || ...
            abs(mass - 1) > options.massTolerance
        warning('KDEDE:IntegrationMass', ...
            'Density mass check failed.');
        return;
    end
    integrand = zeros(size(density));
    positive = density > 0;
    integrand(positive) = ...
        density(positive) .* log(density(positive));
    H = -trapz(grid, integrand) + log(s);
end
