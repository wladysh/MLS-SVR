
%% EXPERIMENT 01: TWO-LAYER BASELINE DATASET
% Analytical generation of two-layer materials.
%
% Grid: 32 x 32
% Coefficients: 1, 2, 4, 8
% Fractions: 25%, 50%, 75%
% Orientations: Horizontal and Vertical
%
% Outputs: Kxx, Kyy, Kxy
%
% Each material profile has two orientations.
% Both orientations share the same group ID.

clear;
clc;

%% 1. Determine project directories

scriptPath = mfilename('fullpath');

experimentFolder = fileparts(scriptPath);

projectRoot = fileparts(fileparts(experimentFolder));

cd(projectRoot);

addpath(projectRoot);

fprintf('Project root: %s\n', projectRoot);

%% 2. Experiment configuration

gridSize = 32;

coefficients = [1, 2, 4, 8];

fractions = [0.25, 0.50, 0.75];

orientations = {'horizontal', 'vertical'};

randomSeed = 42;

%% 3. Generate coefficient combinations

coefficientPairs = nchoosek(coefficients, 2);

numberOfProfiles = size(coefficientPairs, 1) ...
    * length(fractions);

numberOfSamples = numberOfProfiles ...
    * length(orientations);

numberOfFeatures = gridSize * gridSize;

%% 4. Initialize output matrices

X = zeros(numberOfSamples, numberOfFeatures);

Y = zeros(numberOfSamples, 3);

groups = zeros(numberOfSamples, 1);

metadata.profile_id = zeros(numberOfSamples, 1);

metadata.coeff_1 = zeros(numberOfSamples, 1);
metadata.coeff_2 = zeros(numberOfSamples, 1);

metadata.fraction_1 = zeros(numberOfSamples, 1);
metadata.fraction_2 = zeros(numberOfSamples, 1);

metadata.orientation = cell(numberOfSamples, 1);

metadata.grid_size = gridSize;

%% 5. Generate materials

sampleCounter = 0;
profileCounter = 0;

for pairIndex = 1:size(coefficientPairs, 1)

    k1 = coefficientPairs(pairIndex, 1);

    k2 = coefficientPairs(pairIndex, 2);

    for fractionIndex = 1:length(fractions)

        f1 = fractions(fractionIndex);

        f2 = 1 - f1;

        profileCounter = profileCounter + 1;

        %% 6. Analytical homogenized coefficients

        % Flow parallel to layers:
        % Arithmetic mean

        kParallel = f1 * k1 + f2 * k2;

        % Flow perpendicular to layers:
        % Harmonic mean

        kPerpendicular = 1 / ...
            (f1 / k1 + f2 / k2);

        %% 7. Generate both orientations

        for orientationIndex = 1:length(orientations)

            sampleCounter = sampleCounter + 1;

            materialGrid = zeros(gridSize, gridSize);

            numberOfCells1 = round(f1 * gridSize);

            if orientationIndex == 1

                % Horizontal layers

                materialGrid(1:numberOfCells1, :) = k1;

                materialGrid(numberOfCells1+1:end, :) = k2;

                Kxx = kParallel;

                Kyy = kPerpendicular;

            else

                % Vertical layers

                materialGrid(:, 1:numberOfCells1) = k1;

                materialGrid(:, numberOfCells1+1:end) = k2;

                Kxx = kPerpendicular;

                Kyy = kParallel;

            end

            % Flatten geometry into 1024 features

            X(sampleCounter, :) = reshape( ...
                materialGrid, 1, []);

            % Analytical target tensor

            Y(sampleCounter, :) = [Kxx, Kyy, 0];

            % Group identifier

            groups(sampleCounter) = profileCounter;

            % Save metadata

            metadata.profile_id(sampleCounter) = profileCounter;

            metadata.coeff_1(sampleCounter) = k1;

            metadata.coeff_2(sampleCounter) = k2;

            metadata.fraction_1(sampleCounter) = f1;

            metadata.fraction_2(sampleCounter) = f2;

            metadata.orientation{sampleCounter} = ...
                orientations{orientationIndex};

        end

    end

end

%% 8. Save configuration

generationConfig.name = '01_baseline_two_layer';

generationConfig.gridSize = gridSize;

generationConfig.coefficients = coefficients;

generationConfig.fractions = fractions;

generationConfig.orientations = orientations;

generationConfig.randomSeed = randomSeed;

generationConfig.numberOfProfiles = numberOfProfiles;

generationConfig.numberOfSamples = numberOfSamples;

generationConfig.numberOfFeatures = numberOfFeatures;

generationConfig.targetNames = {'Kxx', 'Kyy', 'Kxy'};

generationConfig.method = 'Analytical homogenization';

%% 9. Save dataset

save(fullfile(experimentFolder, 'dataset.mat'), ...
    'X', 'Y', 'groups', 'metadata', ...
    'generationConfig');

save(fullfile(experimentFolder, 'config.mat'), ...
    'generationConfig');

%% 10. Display information

fprintf('\n====================================\n');

fprintf('EXPERIMENT 01: DATASET GENERATED\n');

fprintf('====================================\n');

fprintf('Grid: %d x %d\n', gridSize, gridSize);

fprintf('Features: %d\n', numberOfFeatures);

fprintf('Profiles: %d\n', numberOfProfiles);

fprintf('Samples: %d\n', numberOfSamples);

fprintf('X dimensions: %d x %d\n', size(X));

fprintf('Y dimensions: %d x %d\n', size(Y));

fprintf('Unique groups: %d\n', length(unique(groups)));

fprintf('\nDataset saved successfully.\n');

fprintf('====================================\n');

