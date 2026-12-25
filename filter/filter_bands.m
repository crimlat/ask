% Filter the complete 2,000-sample epochs before windowing.
assert(~isempty(getenv('EEG_DATA')), 'Set EEG_DATA first');
inputFolder = fullfile(getenv('EEG_DATA'),'networks');
outputRootFolder = fullfile(getenv('EEG_DATA'),'filtered');
freqBands = {
    'Delta',  1,  4;
    'Theta',  4,  8;
    'Alpha',  8, 13;
    'Beta',  13, 30;
    'gamma', 30, 40
};
if ~exist(outputRootFolder, 'dir')
    mkdir(outputRootFolder);
end
conditions = {'consistent', 'inconsistent'};
groupFolders = {'1', '2', '3'};
for condIdx = 1:2
    conditionName = conditions{condIdx};
    conditionInputPath = fullfile(inputFolder, conditionName);
    if ~exist(conditionInputPath, 'dir')
        warning('Missing condition: %s', conditionInputPath);
        error('Incomplete input. Check the file or directory reported above.');
    end
    for groupIdx = 1:length(groupFolders)
        groupName = groupFolders{groupIdx};
        groupInputPath = fullfile(conditionInputPath, groupName);
        if ~exist(groupInputPath, 'dir')
            warning('    Missing group: %s', groupInputPath);
            error('Incomplete input. Check the file or directory reported above.');
        end
        matFiles = dir(fullfile(groupInputPath, '*.mat'));
        if isempty(matFiles)
            warning('    No MAT files in group %s', groupName);
            error('Incomplete input. Check the file or directory reported above.');
        end
        for fileIdx = 1:length(matFiles)
            fileName = matFiles(fileIdx).name;
            filePath = fullfile(groupInputPath, fileName);
                load(filePath, 'Value');
                data7 = Value;
                [nNets, nPnts] = size(data7);
                if nNets ~= 7 || nPnts ~= 2000
                    warning('      Invalid shape for %s (%d x %d)', fileName, nNets, nPnts);
                    error('Incomplete input. Check the file or directory reported above.');
                end
                baseName = strrep(fileName, '.mat', '');
                for bandIdx = 1:size(freqBands, 1)
                    bandName   = freqBands{bandIdx, 1};
                    lowFreq    = freqBands{bandIdx, 2};
                    highFreq   = freqBands{bandIdx, 3};
                    bandOutputPath = fullfile(outputRootFolder, conditionName, groupName, bandName);
                    if ~exist(bandOutputPath, 'dir')
                        mkdir(bandOutputPath);
                    end
                    dataFiltered = zeros(7, nPnts);
                    for netIdx = 1:7
                        EEG_temp = struct();
                        EEG_temp.data    = data7(netIdx, :);
                        EEG_temp.srate   = 1000;
                        EEG_temp.pnts    = nPnts;
                        EEG_temp.trials  = 1;
                        EEG_temp.nbchan  = 1;
                        EEG_temp.event   = [];
                        EEG_temp.epoch   = [];
                        EEG_temp.icawinv = [];
                        EEG_temp.icaweights = [];
                        EEG_temp.icasphere = [];
                        EEG_temp.xmin    = 0;
                        EEG_temp.xmax    = (nPnts-1)/EEG_temp.srate;
                        EEG_filt = pop_eegfiltnew(EEG_temp, lowFreq, highFreq);
                        dataFiltered(netIdx, :) = EEG_filt.data;
                    end
                    outputFileName = [baseName, '.mat'];
                    outputFilePath = fullfile(bandOutputPath, outputFileName);
                    Value = dataFiltered;
                    save(outputFilePath, 'Value');
                end
        end
    end
end
