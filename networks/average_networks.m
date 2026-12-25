% Average parcels in seven networks, preserving all 2,000 samples.
assert(~isempty(getenv('EEG_DATA')), 'Set EEG_DATA first');
inputFolder = fullfile(getenv('EEG_DATA'),'parcel_set'); 
outputFolder = fullfile(getenv('EEG_DATA'),'networks'); 
if ~exist(outputFolder, 'dir')
    mkdir(outputFolder);
end
groupFolders = {'1', '2', '3'};
networkRanges = {
    1:13,
    14:37,
    38:52,
    53:57,
    58:69,
    70:83,
    84:100     % Visual
};
networkNames = {'Control', 'Default', 'DorsalAttention', 'Limbic', ...
                'SalVentAttn', 'SomMot', 'Visual'};
conditions = {'consistent', 'inconsistent'};
for condIdx = 1:2
    conditionName = conditions{condIdx};
    conditionInputPath = fullfile(inputFolder, conditionName);
    if ~exist(conditionInputPath, 'dir')
        warning('Missing condition: %s', conditionInputPath);
        error('Incomplete input. Check the file or directory reported above.');
    end
    conditionOutputPath = fullfile(outputFolder, conditionName);
    if ~exist(conditionOutputPath, 'dir')
        mkdir(conditionOutputPath);
    end
    for groupIdx = 1:length(groupFolders)
        groupName = groupFolders{groupIdx};
        groupPath = fullfile(conditionInputPath, groupName);
        if ~exist(groupPath, 'dir')
            warning('    Missing group: %s', groupPath);
            error('Incomplete input. Check the file or directory reported above.');
        end
        outputGroupFolder = fullfile(conditionOutputPath, groupName);
        if ~exist(outputGroupFolder, 'dir')
            mkdir(outputGroupFolder);
        end
        setFiles = dir(fullfile(groupPath, '*.set'));
        if isempty(setFiles)
            warning('    No SET files in group %s', groupName);
            error('Incomplete input. Check the file or directory reported above.');
        end
        for fileIdx = 1:length(setFiles)
            fileName = setFiles(fileIdx).name;
            filePath = fullfile(groupPath, fileName);
                EEG = pop_loadset('filename', fileName, 'filepath', groupPath);
                data = EEG.data;
                [nChans, nPnts] = size(data);
                if nChans ~= 100
                    warning('      Unexpected parcel count in %s: %d', fileName, nChans);
                    error('Incomplete input. Check the file or directory reported above.');
                end
                if nPnts ~= 2000
                    warning('      Unexpected sample count in %s: %d (expected 2000)', fileName, nPnts);
                    error('Incomplete input. Check the file or directory reported above.');
                end
                data7 = zeros(7, nPnts);
                for netIdx = 1:7
                    roiIndices = networkRanges{netIdx};
                    data7(netIdx, :) = mean(data(roiIndices, :), 1);
                end
                [~, baseName, ~] = fileparts(fileName);
                outputFileName = [baseName, '.mat'];
                outputFilePath = fullfile(outputGroupFolder, outputFileName);
                Value = data7;
                save(outputFilePath, 'Value');
        end
    end
end