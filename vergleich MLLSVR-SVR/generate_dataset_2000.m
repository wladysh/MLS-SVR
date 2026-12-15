%% 1. PROJECT PATHS

projectRoot = 'C:/dok/Bachelor/Modell/MLSSVR';

experimentDir = fullfile(projectRoot, ...
    'vergleich MLLSVR-SVR');

if exist(projectRoot, 'dir') ~= 7
    error('Project folder not found.');
end

if exist(experimentDir, 'dir') ~= 7
    mkdir(experimentDir);
end

addpath(projectRoot);

%% 2. GENERATION SETTINGS

seed = 20261215;
rng(seed, 'twister');

gridSize = 32;
N = 2000;

coefficientMin = 1e-2;
coefficientMax = 10;

layerValues = [2 3 4];
orientationValues = [1 2];

% Columns: horizontal, vertical.
% Rows: 2 layers, 3 layers, 4 layers.
stratumCounts = [
    334 333
    333 334
    333 333
];

% Fixed test-set counts for the six groups.
testCounts = [
    67 66
    66 67
    67 67
];

trainingSizes = [200 500 1000 1400 1600];
numberOfRepeats = 3;

%% 3. PREALLOCATE DATA

X = zeros(N, gridSize * gridSize);

% Columns: [Kxx, Kxy, Kyy].
Y = zeros(N, 3);

layerCount = zeros(N, 1);
orientation = zeros(N, 1);

% Maximum of four layers.
layerCoefficients = NaN(N, 4);
thicknessCells = NaN(N, 4);
fractions = NaN(N, 4);

stratumIDs = cell(3, 2);

%% 4. GENERATE MATERIALS

sample = 0;

fprintf('\nGenerating 2000 materials...\n');

for li = 1:3

    nLayers = layerValues(li);

    for oi = 1:2

        orientationCode = orientationValues(oi);
        nInGroup = stratumCounts(li, oi);

        for q = 1:nInGroup

            sample = sample + 1;

            %% A. RANDOM LAYER THICKNESSES

            % Random cut positions guarantee that every layer
            % contains at least one grid cell.

            cutPoints = sort(randperm( ...
                gridSize - 1, nLayers - 1));

            boundaries = [0 cutPoints gridSize];

            currentThickness = diff(boundaries);

            %% B. RANDOM LAYER COEFFICIENTS

            % Log-uniform sampling between 0.01 and 10.

            currentCoefficients = 10 .^ ( ...
                log10(coefficientMin) + ...
                rand(1, nLayers) .* ...
                (log10(coefficientMax) - log10(coefficientMin)));

            currentFractions = currentThickness / gridSize;

            %% C. BUILD 32 x 32 MATERIAL

            G = zeros(gridSize, gridSize);

            startCell = 1;

            for layer = 1:nLayers

                endCell = startCell + ...
                    currentThickness(layer) - 1;

                if orientationCode == 1

                    % Horizontal layers: change rows.
                    G(startCell:endCell, :) = ...
                        currentCoefficients(layer);

                else

                    % Vertical layers: change columns.
                    G(:, startCell:endCell) = ...
                        currentCoefficients(layer);

                end

                startCell = endCell + 1;

            end

            %% D. ANALYTICAL EFFECTIVE COEFFICIENTS

            Kparallel = sum( ...
                currentFractions .* currentCoefficients);

            Kperpendicular = 1 / sum( ...
                currentFractions ./ currentCoefficients);

            if orientationCode == 1

                Kxx = Kparallel;
                Kyy = Kperpendicular;

            else

                Kxx = Kperpendicular;
                Kyy = Kparallel;

            end

            Kxy = 0;

            %% E. SAVE INPUT AND TARGETS

            X(sample, :) = G(:)';

            Y(sample, :) = [Kxx Kxy Kyy];

            layerCount(sample) = nLayers;
            orientation(sample) = orientationCode;

            layerCoefficients(sample, 1:nLayers) = ...
                currentCoefficients;

            thicknessCells(sample, 1:nLayers) = ...
                currentThickness;

            fractions(sample, 1:nLayers) = ...
                currentFractions;

            stratumIDs{li, oi}(end + 1) = sample;

        end
    end
end

%% 5. CHECK GENERATED DATA

if sample ~= N
    error('Expected %d samples, generated %d.', N, sample);
end

if any(isnan(X(:))) || any(isinf(X(:)))
    error('Input matrix contains invalid values.');
end

if any(Y(:, 1) <= 0) || any(Y(:, 3) <= 0)
    error('Permeability values must be positive.');
end

if any(Y(:, 2) ~= 0)
    error('Kxy should be zero in this experiment.');
end

fprintf('\nDataset generated successfully.\n');

fprintf('X dimensions: %d x %d\n', size(X, 1), size(X, 2));
fprintf('Y dimensions: %d x %d\n', size(Y, 1), size(Y, 2));

fprintf('\nCoefficient range: %.5f ... %.5f\n', ...
    min(X(:)), max(X(:)));

fprintf('Kxx range: %.5f ... %.5f D\n', ...
    min(Y(:, 1)), max(Y(:, 1)));

fprintf('Kyy range: %.5f ... %.5f D\n', ...
    min(Y(:, 3)), max(Y(:, 3)));

fprintf('Maximum absolute Kxy: %.10g\n', max(abs(Y(:, 2))));

%% 6. PRINT DISTRIBUTION

fprintf('\nMATERIAL DISTRIBUTION\n');
fprintf('----------------------------------------\n');

for li = 1:3

    fprintf('%d layers: Horizontal = %d, Vertical = %d\n', ...
        layerValues(li), ...
        stratumCounts(li, 1), ...
        stratumCounts(li, 2));

end

fprintf('----------------------------------------\n');
fprintf('Total horizontal: %d\n', sum(stratumCounts(:, 1)));
fprintf('Total vertical:   %d\n', sum(stratumCounts(:, 2)));
fprintf('Total:            %d\n', sum(stratumCounts(:)));

%% 7. CREATE FIXED STRATIFIED TRAIN / TEST SPLIT

testIDs = [];
trainingIDsByStratum = cell(3, 2);

for li = 1:3

    for oi = 1:2

        ids = stratumIDs{li, oi};

        % Shuffle samples within each group.
        ids = ids(randperm(numel(ids)));

        nTest = testCounts(li, oi);

        testIDs = [
            testIDs
            ids(1:nTest)'
        ];

        trainingIDsByStratum{li, oi} = ...
            ids(nTest + 1:end);

    end
end

trainingPoolIDs = [];

for li = 1:3
    for oi = 1:2

        trainingPoolIDs = [
            trainingPoolIDs
            trainingIDsByStratum{li, oi}(:)
        ];

    end
end

%% 8. CREATE BALANCED TRAINING ORDERS

% Three independent training orders.
% The test set remains the same for all repeats.

trainingOrder = zeros(1600, numberOfRepeats);

for repeat = 1:numberOfRepeats

    shuffledGroups = cell(3, 2);
    groupPosition = zeros(3, 2);

    for li = 1:3
        for oi = 1:2

            ids = trainingIDsByStratum{li, oi};

            shuffledGroups{li, oi} = ...
                ids(randperm(numel(ids)));

        end
    end

    order = zeros(1600, 1);
    position = 0;

    while position < 1600

        for li = 1:3
            for oi = 1:2

                if groupPosition(li, oi) < ...
                        numel(shuffledGroups{li, oi})

                    groupPosition(li, oi) = ...
                        groupPosition(li, oi) + 1;

                    position = position + 1;

                    order(position) = ...
                        shuffledGroups{li, oi}( ...
                        groupPosition(li, oi));

                end
            end
        end
    end

    trainingOrder(:, repeat) = order;

end

fprintf('\nTRAIN / TEST SPLIT\n');
fprintf('Training pool: %d\n', numel(trainingPoolIDs));
fprintf('Test samples:  %d\n', numel(testIDs));
fprintf('Repeats:       %d\n', numberOfRepeats);

%% 9. SELECT NINE EXAMPLE MATERIALS

% Each row represents one layer count.
% Every row contains horizontal and vertical examples.

exampleOrientations = [
    1 2 1
    2 1 2
    1 2 1
];

exampleIDs = zeros(3, 3);

for li = 1:3

    for j = 1:3

        oi = exampleOrientations(li, j);

        occurrence = sum( ...
            exampleOrientations(li, 1:j) == oi);

        ids = stratumIDs{li, oi};

        exampleIDs(li, j) = ids(occurrence);

    end
end

%% 10. PRINT PARAMETERS OF THE NINE EXAMPLES

fprintf('\nNINE EXAMPLE MATERIALS\n');
fprintf('========================================\n');

for li = 1:3

    for j = 1:3

        idx = exampleIDs(li, j);

        nLayers = layerCount(idx);

        if orientation(idx) == 1
            orientationName = 'Horizontal';
        else
            orientationName = 'Vertical';
        end

        fprintf('\nMaterial ID: %d\n', idx);
        fprintf('Layers: %d\n', nLayers);
        fprintf('Orientation: %s\n', orientationName);

        fprintf('Coefficients: ');
        fprintf('%.5g ', layerCoefficients(idx, 1:nLayers));
        fprintf('\n');

        fprintf('Thickness (cells): ');
        fprintf('%d ', thicknessCells(idx, 1:nLayers));
        fprintf('\n');

        fprintf('Fractions: ');
        fprintf('%.4f ', fractions(idx, 1:nLayers));
        fprintf('\n');

        fprintf('Kxx = %.6f D\n', Y(idx, 1));
        fprintf('Kyy = %.6f D\n', Y(idx, 3));

    end
end

%% 11. DISPLAY NINE MATERIAL STRUCTURES

figure('Name', '2000 Layered Materials', 'Color', 'w');

for li = 1:3

    for j = 1:3

        idx = exampleIDs(li, j);

        G = reshape(X(idx, :), gridSize, gridSize);

        subplot(3, 3, (li - 1) * 3 + j);

        % Logarithmic display makes the coefficient differences visible.
        imagesc(log10(G), [-2 1]);

        axis image;

        set(gca, 'XTick', [], 'YTick', []);

        if orientation(idx) == 1
            orientationName = 'Horizontal';
        else
            orientationName = 'Vertical';
        end

        title(sprintf('%d layers | %s\nKxx=%.3g, Kyy=%.3g D', ...
            layerCount(idx), ...
            orientationName, ...
            Y(idx, 1), ...
            Y(idx, 3)));

    end
end

colormap(jet(256));
colorbar;

imageFile = fullfile(experimentDir, ...
    'dataset_examples.png');

print(gcf, imageFile, '-dpng', '-r150');

%% 12. SAVE DATASET

datasetFile = fullfile(experimentDir, ...
    'dataset_2000.mat');

save(datasetFile, ...
    'X', 'Y', ...
    'layerCount', 'orientation', ...
    'layerCoefficients', ...
    'thicknessCells', 'fractions', ...
    'trainingPoolIDs', 'testIDs', ...
    'trainingOrder', 'trainingSizes', ...
    'numberOfRepeats', ...
    'gridSize', ...
    'coefficientMin', 'coefficientMax', ...
    'stratumCounts', 'testCounts', ...
    'exampleIDs', 'seed', ...
    '-v7');

fprintf('\n========================================\n');
fprintf('DATASET SAVED SUCCESSFULLY\n');
fprintf('========================================\n');

fprintf('Dataset: %s\n', datasetFile);
fprintf('Figure:  %s\n', imageFile);

fprintf('\nEND OF STEP 1\n');
