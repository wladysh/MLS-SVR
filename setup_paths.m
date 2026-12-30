function root = setup_paths()
    root = fileparts(mfilename('fullpath'));
    for folder = {'common', 'mlssvr', 'laplace', 'brinkman', 'visualization', 'tests'}
        addpath(fullfile(root, folder{1}));
    end
end
