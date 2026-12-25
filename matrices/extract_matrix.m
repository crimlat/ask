function extract_matrix(condition)
% EEG preprocessing was performed in EEGLAB.
% Source reconstruction was performed in Brainstorm using sLORETA.
% Input: Brainstorm scout time series, 100 parcels x 2,000 samples at 1 kHz.
% The first poststimulus sample is 1,001. Parcel order must match average_networks.m.
root = getenv('EEG_DATA');
assert(~isempty(root),'Set EEG_DATA to a separate working directory.');
condition = validatestring(condition,{'consistent','inconsistent'});
src = getenv('EEG_SCOUTS');
if isempty(src), src = fullfile(root,'scouts'); end
legacy = strrep(condition,'ent','ant');
paths = {fullfile(src,condition),fullfile(src,legacy)};
present = cellfun(@isfolder,paths);
assert(nnz(present)==1,'Expected exactly one directory: %s or %s',paths{:});
path = paths{present};
out = fullfile(root,'matrices',condition);
assert(~isfolder(out),'Output folder already exists: %s',out);
manifest = fullfile(root,['trials_' condition '.txt']);
assert(~isfile(manifest),'Trial manifest already exists.');
keys = {}; files = {};
for g = 1:3
    group = num2str(g);
    subs = dir(fullfile(path,group,'subject*'));
    subs = subs([subs.isdir]);
    assert(~isempty(subs),'No subjects for group %s',group);
    seen = {};
    for j = 1:numel(subs)
        folder = fullfile(path,group,subs(j).name);
        trials = dir(fullfile(folder,'*_scout_timeseries.mat'));
        assert(~isempty(trials),'No scout files in %s',folder);
        for k = 1:numel(trials)
            filename = trials(k).name;
            parts = regexp(filename,['^(\d+)_' condition '_trial(\d+)_scout_timeseries\.mat$'],'tokens','once');
            assert(~isempty(parts),'Unexpected file: %s',filename);
            % Directory numbers can be import indices. Read the ID from the filename.
            if k==1
                id=parts{1};
                assert(~ismember(string(id),string(seen)),'Duplicate subject in group %s: %s',group,id);
                seen{end+1}=id;
            end
            assert(strcmp(id,parts{1}),'Multiple subject IDs in %s',folder);
            keys{end+1} = [group '_' parts{1} '_' parts{2}];
            files{end+1} = fullfile(folder,filename);
        end
    end
end
assert(numel(unique(keys))==numel(keys),'Duplicate trial IDs.');
if ~isfolder(root), mkdir(root); end
fid=fopen(manifest,'wt');
assert(fid~=-1,'Cannot create trial manifest.');
guard=onCleanup(@() fclose(fid));
fprintf(fid,'%s\n',keys{:});
clear guard
for g=1:3, mkdir(fullfile(out,num2str(g))); end
for i=1:numel(files)
    data=load(files{i},'Value');
    assert(isfield(data,'Value') && isnumeric(data.Value) && isreal(data.Value) && ...
        ismatrix(data.Value) && size(data.Value,1)==100 && size(data.Value,2)>=2000, ...
        'Expected 100 parcels and at least 2,000 samples in %s',files{i});
    Value=data.Value(:,1:2000);
    assert(all(isfinite(Value(:))),'Nonfinite samples in %s',files{i});
    save(fullfile(out,keys{i}(1),[keys{i} '.mat']),'Value');
end
fprintf('%s: %d trials\n',condition,numel(keys));
end
