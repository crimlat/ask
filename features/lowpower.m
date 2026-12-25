% Log power of each demeaned network signal.
assert(~isempty(getenv('EEG_DATA')), 'Set EEG_DATA first');
inputRootFolder = fullfile(getenv('EEG_DATA'),'filtered');
outputRootFolder = fullfile(getenv('EEG_DATA'),'lowpower');
fs = 1000;
stimStartPoint = 1001;
expectedNets = 7;
expectedPoints = 2000;
powerMethod = 'demeaned_mean_square';
logDefinition = 'natural_log';
winConfigs = {
    struct('winLength', 200,  'stepLengths', [50]);
    struct('winLength', 300,  'stepLengths', [50, 75]);
    struct('winLength', 500,  'stepLengths', [50, 100, 125]);
    struct('winLength', 1000, 'stepLengths', [1000])
};
conditions = {'consistent', 'inconsistent'};
groupFolders = {'1', '2', '3'};
bandNames = {'Delta', 'Theta', 'Alpha', 'Beta', 'gamma'};
if ~exist(outputRootFolder, 'dir')
    mkdir(outputRootFolder);
end
for winCfgIdx = 1:length(winConfigs)
    winLength = winConfigs{winCfgIdx}.winLength;
    stepList  = winConfigs{winCfgIdx}.stepLengths;
    for stepIdx = 1:length(stepList)
        stepLength = stepList(stepIdx);
        for condIdx = 1:length(conditions)
            conditionName = conditions{condIdx};
            for groupIdx = 1:length(groupFolders)
                groupName = groupFolders{groupIdx};
                for bandIdx = 1:length(bandNames)
                    bandName = bandNames{bandIdx};
                    inputPath = fullfile(inputRootFolder, conditionName, groupName, bandName);
                    if ~exist(inputPath, 'dir')
                        error('Incomplete input. Check the file or directory reported above.');
                    end
                    outputPath = fullfile(outputRootFolder, ...
                        sprintf('%dms_%dms', winLength, stepLength), ...
                        conditionName, groupName, bandName);
                    if ~exist(outputPath, 'dir')
                        mkdir(outputPath);
                    end
                    matFiles = dir(fullfile(inputPath, '*.mat'));
                    nFiles = length(matFiles);
                    for fileIdx = 1:nFiles
                        fileName = matFiles(fileIdx).name;
                        filePath = fullfile(inputPath, fileName);
                            S = load(filePath, 'Value');
                            if ~isfield(S, 'Value')
                                error('Missing Value.');
                            end
                            data7 = double(S.Value);
                            [nNets, nPnts] = size(data7);
                            if nNets ~= expectedNets || nPnts ~= expectedPoints
                                error('Incomplete input. Check the file or directory reported above.');
                            end
                            if any(~isfinite(data7(:)))
                                error('Nonfinite data.');
                            end
                            postStimLength = nPnts - stimStartPoint + 1;
                            if postStimLength < winLength
                                error('Incomplete input. Check the file or directory reported above.');
                            end
                            winStarts = stimStartPoint:stepLength:(nPnts - winLength + 1);
                            if winLength == 300 && stepLength == 75
                                winStarts = winStarts(1:min(10, length(winStarts)));
                            end
                            nWindows = length(winStarts);
                            bandPower = zeros(expectedNets, nWindows);
                            logPower  = zeros(expectedNets, nWindows);
                            for w = 1:nWindows
                                st = winStarts(w);
                                ed = st + winLength - 1;
                                winData = data7(:, st:ed);
                                winDataDemeaned = winData - mean(winData, 2);
                                currentPower = mean(winDataDemeaned.^2, 2);
                                currentPower = max(currentPower, 0);
                                bandPower(:, w) = currentPower;
                                logPower(:, w)  = log(currentPower + eps('double'));
                            end
                            windowStartPoints = winStarts;
                            windowEndPoints   = winStarts + winLength - 1;
                            windowStartTimes_ms = (windowStartPoints - stimStartPoint) / fs * 1000;
                            windowEndTimes_ms   = (windowEndPoints   - stimStartPoint) / fs * 1000;
                            sourceFile = fileName;
                            networkDimension = '7_networks_x_nWindows';
                            save(fullfile(outputPath, fileName), ...
                                'logPower', ...
                                'bandPower', ...
                                'bandName', ...
                                'sourceFile', ...
                                'windowStartPoints', ...
                                'windowEndPoints', ...
                                'windowStartTimes_ms', ...
                                'windowEndTimes_ms', ...
                                'winLength', ...
                                'stepLength', ...
                                'stimStartPoint', ...
                                'fs', ...
                                'powerMethod', ...
                                'logDefinition', ...
                                'networkDimension');
                    end
                end
            end
        end
    end
end
