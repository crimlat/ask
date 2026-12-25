% Convert 100 parcel time series (2,000 samples at 1 kHz) to EEGLAB datasets.
assert(~isempty(getenv('EEG_DATA')), 'Set EEG_DATA first');
baseInputFolder = fullfile(getenv('EEG_DATA'),'matrices'); 
baseOutputFolder = fullfile(getenv('EEG_DATA'),'parcel_set'); 
channelNamesFile = fullfile(getenv('EEG_DATA'),'labels.mat'); 
if ~exist(baseOutputFolder, 'dir')
    mkdir(baseOutputFolder);
end
if ~isfile(channelNamesFile), channelNames=arrayfun(@(k) sprintf('ROI%03d',k),1:100,'UniformOutput',false)'; save(channelNamesFile,'channelNames'); end
channelData = load(channelNamesFile);
fieldNames = fieldnames(channelData);
channelNames = channelData.(fieldNames{1});
if ~iscell(channelNames) || length(channelNames) ~= 100
    error('Expected 100 channel labels.');
end
srate = 1000;
xmin  = 0;
xmax  = 1.999;
pnts  = 2000;
conditionFolders = {'consistent', 'inconsistent'};
groupFolders = {'1', '2', '3'};
for condIdx = 1:length(conditionFolders)
    conditionName = conditionFolders{condIdx};
    conditionInputPath = fullfile(baseInputFolder, conditionName);
    if ~exist(conditionInputPath, 'dir')
        warning('Missing condition: %s', conditionInputPath);
        error('Incomplete input. Check the file or directory reported above.');
    end
    conditionOutputPath = fullfile(baseOutputFolder, conditionName);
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
        matFiles = dir(fullfile(groupPath, '*.mat'));
        if isempty(matFiles)
            warning('    No MAT files in group %s', groupName);
            error('Incomplete input. Check the file or directory reported above.');
        end
        for fileIdx = 1:length(matFiles)
            fileName = matFiles(fileIdx).name;
            filePath = fullfile(groupPath, fileName);
                loadedData = load(filePath);
                if ~isfield(loadedData, 'Value')
                    warning('      Missing Value: %s', fileName);
                    error('Incomplete input. Check the file or directory reported above.');
                end
                Value = loadedData.Value;
                [nChans, nPnts] = size(Value);
                if nChans ~= 100 || nPnts ~= 2000
                    warning('      Invalid shape for %s (%d x %d)', fileName, nChans, nPnts);
                    error('Incomplete input. Check the file or directory reported above.');
                end
                EEG = eeg_emptyset();
                EEG.setname   = strrep(fileName, '.mat', '');
                EEG.filename  = strrep(fileName, '.mat', '.set');
                EEG.filepath  = outputGroupFolder;
                EEG.subject   = '';
                EEG.group     = groupName;
                EEG.condition = conditionName;
                EEG.session   = [];
                EEG.comments  = sprintf('Converted from %s matrix: %s', conditionName, fileName);
                EEG.nbchan = nChans;
                EEG.trials = 1;
                EEG.pnts   = pnts;
                EEG.srate  = srate;
                EEG.xmin   = xmin;
                EEG.xmax   = xmax;
                EEG.times  = linspace(xmin*1000, xmax*1000, pnts);
                EEG.data = Value;
                for chIdx = 1:nChans
                    EEG.chanlocs(chIdx).labels = channelNames{chIdx};
                    EEG.chanlocs(chIdx).type   = 'EEG';
                    EEG.chanlocs(chIdx).ref    = '';
                    EEG.chanlocs(chIdx).theta  = [];
                    EEG.chanlocs(chIdx).radius = [];
                    EEG.chanlocs(chIdx).X = []; EEG.chanlocs(chIdx).Y = []; EEG.chanlocs(chIdx).Z = [];
                    EEG.chanlocs(chIdx).sph_theta = [];
                    EEG.chanlocs(chIdx).sph_phi   = [];
                    EEG.chanlocs(chIdx).sph_radius = [];
                    EEG.chanlocs(chIdx).urchan = chIdx;
                end
                EEG.ref = 'common';
                EEG.event = [];
                EEG.urevent = [];
                EEG.epoch = [];
                EEG.epochdescription = {};
                EEG.reject = [];
                EEG.stats = [];
                EEG.specdata = [];
                EEG.specicaact = [];
                EEG.splinefile = '';
                EEG.icasplinefile = '';
                EEG.dipfit = [];
                EEG.history = '';
                EEG.saved = 'no';
                EEG.etc = [];
                EEG = eeg_checkset(EEG);
                pop_saveset(EEG, 'filename', EEG.filename, 'filepath', outputGroupFolder);
        end
    end
end