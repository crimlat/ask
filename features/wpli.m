% Weighted phase lag index for each network pair.
assert(~isempty(getenv('EEG_DATA')), 'Set EEG_DATA first');
inputRootFolder = fullfile(getenv('EEG_DATA'),'filtered');
outputRootFolder = fullfile(getenv('EEG_DATA'),'wpli');
fs = 1000;
stimStartPoint = 1001;
winConfigs = {
    struct('winLength', 200, 'stepLengths', [50]);
    struct('winLength', 300, 'stepLengths', [50, 75]);
    struct('winLength', 500, 'stepLengths', [50, 100, 125]);
    struct('winLength', 1000, 'stepLengths', [1000])   % Single window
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
                            data7 = S.Value;
                            [nNets, nPnts] = size(data7);
                            if nNets ~= 7 || nPnts ~= 2000
                                error('Incomplete input. Check the file or directory reported above.');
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
                            wPLI = zeros(7, 7, nWindows);
                            for w = 1:nWindows
                                st = winStarts(w);
                                ed = st + winLength - 1;
                                winData = double(data7(:, st:ed));
                                analytic = hilbert(winData')';
                                for i = 1:7
                                    for j = 1:7
                                        if i == j
                                            wPLI(i,j,w) = 0;
                                            continue;
                                        end
                                        ImC = imag( analytic(i,:) .* conj(analytic(j,:)) );
                                        meanIm = mean(ImC);
                                        meanAbsIm = mean(abs(ImC));
                                        if meanAbsIm == 0
                                            wPLI(i,j,w) = 0;
                                        else
                                            wPLI(i,j,w) = abs(meanIm) / meanAbsIm;
                                        end
                                    end
                                end
                            end
                            windowStartPoints = winStarts;
                            windowEndPoints   = winStarts + winLength - 1;
                            windowStartTimes_ms = (windowStartPoints - stimStartPoint)/fs*1000;
                            windowEndTimes_ms   = (windowEndPoints   - stimStartPoint)/fs*1000;
                            sourceFile = fileName;
                            save(fullfile(outputPath, fileName), ...
                                'wPLI', ...
                                'bandName', ...
                                'sourceFile',  ...
                                'windowStartPoints', ...
                                'windowEndPoints', ...
                                'windowStartTimes_ms', ...
                                'windowEndTimes_ms', ...
                                'winLength', ...
                                'stepLength', ...
                                'stimStartPoint');
                    end
                end
            end
        end
    end
end
