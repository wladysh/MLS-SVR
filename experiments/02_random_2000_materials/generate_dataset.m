
%% EXPERIMENT 02: GENERATE 2000 RANDOM MATERIALS
%
% 2000 unique material structures
% 2, 3 or 4 layers
% Coefficients from 1e-10 to 1e3
% Grid: 32 x 32
%
% 1600 Training Pool materials
% 400 fixed Test materials
%
% Each material has one randomly assigned orientation.
%
% Analytical targets: Kxx, Kyy, Kxy

clear;
clc;

%% 1. Project configuration

scriptPath = mfilename('fullpath');

experimentFolder = fileparts(scriptPath);

projectRoot = fileparts(fileparts(experimentFolder));

cd(projectRoot);

addpath(projectRoot);

fprintf('Project root: %s\n', projectRoot);

%% 2. Generation parameters

randomSeed = 20261213;

rng(randomSeed, 'twister');

numberOfMaterials = 2000;

gridSize = 32;

layerOptions = [2, 3, 4];

log10CoefficientMin = -10;
log10CoefficientMax = 3;

testFraction = 0.20;

trainingSizes = [200, 500, 1000, 1400, 1600];

numberOfTestMaterials = round( ...
    numberOfMaterials * testFraction);

%% 3. Balanced number of layers

% Distribute materials approximately equally:
% 667 with 2 layers
% 667 with 3 layers
% 666 with 4 layers

baseCount = floor(numberOfMaterials / 3);

layerCount = [ ...
    2 * ones(baseCount, 1);
    3 * ones(baseCount, 1);
    4 * ones(numberOfMaterials - 2*baseCount, 1)];

% Randomize material order

layerCount = layerCount(randperm(numberOfMaterials));

%% 4. Balanced orientations

% 1 = horizontal
% 2 = vertical

orientationCode = zeros(numberOfMaterials, 1);

for L = layerOptions

    ids = find(layerCount == L);

    ids = ids(randperm(length(ids)));

    numberHorizontal = ceil(length(ids) / 2);

    orientationCode(ids(1:numberHorizontal)) = 1;

    orientationCode(ids(numberHorizontal+1:end)) = 2;

end

%% 5. Preallocate matrices

numberOfFeatures = gridSize * gridSize;

X = zeros(numberOfMaterials, numberOfFeatures);

Y = zeros(numberOfMaterials, 3);

groups = (1:numberOfMaterials)';

metadata.layer_count = layerCount;

metadata.orientation_code = orientationCode;

metadata.orientation = cell(numberOfMaterials, 1);

metadata.layer_coefficients = cell(numberOfMaterials, 1);

metadata.layer_fractions = cell(numberOfMaterials, 1);

metadata.layer_thickness_cells = cell(numberOfMaterials, 1);

%% 6. Generate random materials

fprintf('\nGenerating materials...\n');

for sampleIndex = 1:numberOfMaterials

    L = layerCount(sampleIndex);

    %% Random layer thicknesses

    % Random integer partition of 32 cells.
    % Every layer has at least one cell.

    cutPoints = sort(randperm(gridSize - 1, L - 1));

    thicknesses = diff([0, cutPoints, gridSize]);

    fractions = thicknesses / gridSize;

    %% Random material coefficients

    % Uniform distribution in logarithmic space.

    logCoefficients = ...
        log10CoefficientMin + ...
        (log10CoefficientMax - log10CoefficientMin) ...
        * rand(1, L);

    coefficients = 10.^logCoefficients;

    %% Analytical homogenization

    kParallel = sum(fractions .* coefficients);

    kPerpendicular = 1 / ...
        sum(fractions ./ coefficients);

    %% Build horizontal structure

    horizontalGrid = zeros(gridSize, gridSize);

    rowStart = 1;

    for layerIndex = 1:L

        rowEnd = rowStart + thicknesses(layerIndex) - 1;

        horizontalGrid(rowStart:rowEnd, :) = ...
            coefficients(layerIndex);

        rowStart = rowEnd + 1;

    end

    %% Set orientation

    if orientationCode(sampleIndex) == 1

        materialGrid = horizontalGrid;

        Kxx = kParallel;

        Kyy = kPerpendicular;

        metadata.orientation{sampleIndex} = 'horizontal';

    else

        materialGrid = horizontalGrid';

        Kxx = kPerpendicular;

        Kyy = kParallel;

        metadata.orientation{sampleIndex} = 'vertical';

    end

    %% Save input and targets

    X(sampleIndex, :) = reshape(materialGrid, 1, []);

    Y(sampleIndex, :) = [Kxx, Kyy, 0];

    %% Save metadata

    metadata.layer_coefficients{sampleIndex} = coefficients;

    metadata.layer_fractions{sampleIndex} = fractions;

    metadata.layer_thickness_cells{sampleIndex} = thicknesses;

end

%% 7. Create six balanced strata

% Strata:
% 1 = 2 layers, horizontal
% 2 = 2 layers, vertical
% 3 = 3 layers, horizontal
% 4 = 3 layers, vertical
% 5 = 4 layers, horizontal
% 6 = 4 layers, vertical

stratumID = (layerCount - 2) * 2 + orientationCode;

stratumCounts = zeros(6, 1);

for s = 1:6

    stratumCounts(s) = sum(stratumID == s);

end

%% 8. Allocate exactly 400 test materials

% Proportional stratified allocation using
% the largest remainder method.

rawTestCounts = ...
    stratumCounts * numberOfTestMaterials / numberOfMaterials;

testCounts = floor(rawTestCounts);

remaining = numberOfTestMaterials - sum(testCounts);

[~, remainderOrder] = sort( ...
    rawTestCounts - testCounts, 'descend');

for i = 1:remaining

    testCounts(remainderOrder(i)) = ...
        testCounts(remainderOrder(i)) + 1;

end

%% 9. Split test and training pool

testProfileIDs = [];

trainPoolProfileIDs = [];

for s = 1:6

    stratumProfiles = find(stratumID == s);

    stratumProfiles = stratumProfiles( ...
        randperm(length(stratumProfiles)));

    numberTestInStratum = testCounts(s);

    currentTest = ...
        stratumProfiles(1:numberTestInStratum);

    currentTrainPool = ...
        stratumProfiles(numberTestInStratum+1:end);

    testProfileIDs = ...
        [testProfileIDs; currentTest(:)];

    trainPoolProfileIDs = ...
        [trainPoolProfileIDs; currentTrainPool(:)];

end

%% 10. Create balanced training order

% Interleave six strata so that smaller training
% subsets contain all layer counts and orientations.

poolByStratum = cell(6, 1);

for s = 1:6

    ids = trainPoolProfileIDs( ...
        stratumID(trainPoolProfileIDs) == s);

    poolByStratum{s} = ids(randperm(length(ids)));

end

trainingOrder = [];

position = 1;

while true

    addedSomething = false;

    for s = 1:6

        if position <= length(poolByStratum{s})

            trainingOrder(end+1, 1) = ...
                poolByStratum{s}(position);

            addedSomething = true;

        end

    end

    if ~addedSomething
        break;
    end

    position = position + 1;

end

%% 11. Create masks

testIdx = false(numberOfMaterials, 1);

trainPoolIdx = false(numberOfMaterials, 1);

testIdx(testProfileIDs) = true;

trainPoolIdx(trainPoolProfileIDs) = true;

%% 12. Validation

assert(size(X, 1) == 2000);

assert(size(X, 2) == 1024);

assert(size(Y, 1) == 2000);

assert(length(unique(groups)) == 2000);

assert(length(testProfileIDs) == 400);

assert(length(trainPoolProfileIDs) == 1600);

assert(isempty(intersect(testProfileIDs, trainPoolProfileIDs)));

assert(all(testIdx | trainPoolIdx));

assert(all(isfinite(X(:))));

assert(all(isfinite(Y(:))));

assert(all(X(:) > 0));

assert(all(Y(:, 1:2) > 0));

assert(all(Y(:, 3) == 0));

assert(max(trainingSizes) <= length(trainingOrder));

%% 13. Experiment configuration

generationConfig.name = '02_random_2000_materials';

generationConfig.randomSeed = randomSeed;

generationConfig.numberOfMaterials = numberOfMaterials;

generationConfig.gridSize = gridSize;

generationConfig.layerOptions = layerOptions;

generationConfig.log10CoefficientMin = log10CoefficientMin;

generationConfig.log10CoefficientMax = log10CoefficientMax;

generationConfig.testFraction = testFraction;

generationConfig.testMaterials = numberOfTestMaterials;

generationConfig.trainingPoolMaterials = ...
    length(trainPoolProfileIDs);

generationConfig.trainingSizes = trainingSizes;

generationConfig.stratumCounts = stratumCounts;

generationConfig.testCounts = testCounts;

generationConfig.targetNames = {'Kxx', 'Kyy', 'Kxy'};

generationConfig.method = 'Analytical layered homogenization';

generationConfig.coefficientDistribution = ...
    'Uniform in log10 space';

%% 14. Save dataset

save(fullfile(experimentFolder, 'dataset.mat'), ...
    'X', 'Y', 'groups', ...
    'metadata', 'stratumID', ...
    'testProfileIDs', 'trainPoolProfileIDs', ...
    'testIdx', 'trainPoolIdx', ...
    'trainingOrder', 'trainingSizes', ...
    'generationConfig', '-v7');

%% 15. Display summary

fprintf('\n========================================\n');

fprintf('EXPERIMENT 02: 2000 MATERIALS GENERATED\n');

fprintf('========================================\n');

fprintf('Total materials: %d\n', numberOfMaterials);

fprintf('Grid size: %d x %d\n', gridSize, gridSize);

fprintf('Input dimensions: %d x %d\n', size(X));

fprintf('Output dimensions: %d x %d\n', size(Y));

fprintf('\nLAYER DISTRIBUTION\n');

for L = layerOptions

    fprintf('%d layers: %d\n', L, sum(layerCount == L));

end

fprintf('\nORIENTATION DISTRIBUTION\n');

fprintf('Horizontal: %d\n', sum(orientationCode == 1));

fprintf('Vertical: %d\n', sum(orientationCode == 2));

fprintf('\nCOEFFICIENT RANGE\n');

fprintf('Minimum: %.6e\n', min(X(:)));

fprintf('Maximum: %.6e\n', max(X(:)));

fprintf('\nDATA SPLIT\n');

fprintf('Training pool: %d\n', sum(trainPoolIdx));

fprintf('Fixed test set: %d\n', sum(testIdx));

fprintf('\nTEST DISTRIBUTION BY STRATUM\n');

disp([stratumCounts, testCounts, stratumCounts-testCounts]);

fprintf('\nTRAINING SIZES\n');

fprintf('%d\n', trainingSizes);

fprintf('\nDataset saved successfully:\n');

fprintf('%s\n', fullfile(experimentFolder, 'dataset.mat'));

fprintf('\n========================================\n');

