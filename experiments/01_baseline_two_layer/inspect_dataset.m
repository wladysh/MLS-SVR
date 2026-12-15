
%% EXPERIMENT 01: DATASET INSPECTION
% Visual and numerical validation of generated materials.

clear;
clc;

%% 1. Load dataset

scriptPath = mfilename('fullpath');
experimentFolder = fileparts(scriptPath);

projectRoot = fileparts(fileparts(experimentFolder));

cd(projectRoot);
addpath(projectRoot);

D = load(fullfile(experimentFolder, 'dataset.mat'));

X = D.X;
Y = D.Y;
groups = D.groups;
metadata = D.metadata;

gridSize = D.generationConfig.gridSize;

fprintf('\n========== DATASET INSPECTION ==========\n');

fprintf('Samples: %d\n', size(X, 1));
fprintf('Features: %d\n', size(X, 2));
fprintf('Groups: %d\n', length(unique(groups)));

%% 2. Check group structure

profileIDs = unique(groups);

assert(length(profileIDs) == 18, ...
    'Unexpected number of profiles.');

for i = 1:length(profileIDs)

    idx = find(groups == profileIDs(i));

    assert(length(idx) == 2, ...
        'Every profile must have exactly two orientations.');

    horizontalIdx = idx(strcmp( ...
        metadata.orientation(idx), 'horizontal'));

    verticalIdx = idx(strcmp( ...
        metadata.orientation(idx), 'vertical'));

    assert(length(horizontalIdx) == 1);
    assert(length(verticalIdx) == 1);

end

fprintf('\nGroup structure: PASSED\n');

%% 3. Check geometry rotations

maxGeometryError = 0;

for i = 1:length(profileIDs)

    idx = find(groups == profileIDs(i));

    hIdx = idx(strcmp(metadata.orientation(idx), 'horizontal'));
    vIdx = idx(strcmp(metadata.orientation(idx), 'vertical'));

    horizontalGrid = reshape(X(hIdx,:), gridSize, gridSize);

    verticalGrid = reshape(X(vIdx,:), gridSize, gridSize);

    geometryError = norm( ...
        verticalGrid - horizontalGrid', 'fro');

    maxGeometryError = max(maxGeometryError, geometryError);

end

fprintf('Maximum geometry transpose error: %.12f\n', ...
    maxGeometryError);

assert(maxGeometryError < 1e-12, ...
    'Geometry orientation check failed.');

%% 4. Verify analytical targets

expectedY = zeros(size(Y));

for i = 1:size(X, 1)

    k1 = metadata.coeff_1(i);
    k2 = metadata.coeff_2(i);

    f1 = metadata.fraction_1(i);
    f2 = metadata.fraction_2(i);

    kParallel = f1*k1 + f2*k2;

    kPerpendicular = 1 / (f1/k1 + f2/k2);

    if strcmp(metadata.orientation{i}, 'horizontal')

        expectedY(i,:) = [ ...
            kParallel, kPerpendicular, 0];

    else

        expectedY(i,:) = [ ...
            kPerpendicular, kParallel, 0];

    end

end

targetError = max(abs(Y(:) - expectedY(:)));

fprintf('\nMaximum analytical target error: %.12f\n', ...
    targetError);

assert(targetError < 1e-12, ...
    'Analytical target validation failed.');

%% 5. Check numerical properties

fprintf('\n========== NUMERICAL CHECK ==========\n');

fprintf('X contains only finite values: %d\n', ...
    all(isfinite(X(:))));

fprintf('Y contains only finite values: %d\n', ...
    all(isfinite(Y(:))));

fprintf('Minimum coefficient: %.4f\n', min(X(:)));

fprintf('Maximum coefficient: %.4f\n', max(X(:)));

fprintf('Maximum absolute Kxy: %.12f\n', max(abs(Y(:,3))));

assert(all(isfinite(X(:))));
assert(all(isfinite(Y(:))));
assert(all(Y(:,3) == 0));

%% 6. Visualize first two profiles

figure('Color', 'white', ...
    'Name', 'Baseline Dataset Visualization');

selectedProfiles = profileIDs(1:2);

for g = 1:length(selectedProfiles)

    idx = find(groups == selectedProfiles(g));

    for o = 1:2

        sampleIdx = idx(o);

        materialGrid = reshape( ...
            X(sampleIdx,:), gridSize, gridSize);

        subplot(2, 2, (g-1)*2 + o);

        imagesc(materialGrid);

        axis image;
        colorbar;

        title(sprintf('%s | Profile %d', ...
            metadata.orientation{sampleIdx}, ...
            selectedProfiles(g)));

        xlabel('X');
        ylabel('Y');

    end

end

%% 7. Save visualization

figurePath = fullfile(experimentFolder, ...
    'dataset_visualization.png');

print(gcf, figurePath, '-dpng', '-r150');

fprintf('\nVisualization saved:\n%s\n', figurePath);

fprintf('\n====================================\n');
fprintf('DATASET VALIDATION COMPLETED\n');
fprintf('====================================\n');

