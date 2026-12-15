
function generate_dataset_raw()

    clc;

    %% 1. BASIC CONFIGURATION

    rng(20261213, 'twister');

    gridSize = 32;
    nSamples = 2000;
    nFeatures = gridSize * gridSize;

    kMinD = 1e-2;
    kMaxD = 1e2;

    % 1 Darcy in square meters
    darcyToM2 = 9.869233e-13;

    % Water at 20 Celsius
    waterTemperatureC = 20;
    dynamicViscosityPaS = 1.0016e-3;

    % Number of layers
    possibleLayerCounts = [2, 3, 4];

    % Orientation:
    % 1 = horizontal
    % 2 = vertical

    trainingSizes = [200, 500, 1000, 1400, 1600];
    numberOfRepeats = 3;

    %% 2. PROJECT DIRECTORY

    scriptPath = mfilename('fullpath');
    outputDir = fileparts(scriptPath);

    if isempty(outputDir)
        error('Could not determine output directory.');
    end

    if ~exist(outputDir, 'dir')
        mkdir(outputDir);
    end

    %% 3. CREATE BALANCED STRATA

    % Columns:
    % Layer count | Orientation
    strataDefinitions = [
        2, 1;
        2, 2;
        3, 1;
        3, 2;
        4, 1;
        4, 2
    ];

    strataCounts = [334, 334, 333, 333, 333, 333];

    layerCountTemp = zeros(nSamples, 1);
    orientationTemp = zeros(nSamples, 1);
    stratumTemp = zeros(nSamples, 1);

    cursor = 1;

    for s = 1:6

        n = strataCounts(s);
        ids = cursor:(cursor + n - 1);

        layerCountTemp(ids) = strataDefinitions(s, 1);
        orientationTemp(ids) = strataDefinitions(s, 2);
        stratumTemp(ids) = s;

        cursor = cursor + n;

    end

    % Randomize sample order
    permutation = randperm(nSamples);

    layerCount = layerCountTemp(permutation);
    orientation = orientationTemp(permutation);
    stratumID = stratumTemp(permutation);

    profileID = (1:nSamples)';

    %% 4. ALLOCATE DATA ARRAYS

    % X: raw permeability fields in Darcy
    % Y: effective permeability tensor components in Darcy

    X = zeros(nSamples, nFeatures);
    Y = zeros(nSamples, 3);

    % Store layer information
    layerThickness = zeros(nSamples, 4);
    layerCoefficientsD = NaN(nSamples, 4);
    layerFractions = zeros(nSamples, 4);

    %% 5. GENERATE MATERIALS

    fprintf('\nGenerating %d materials...\n', nSamples);

    for i = 1:nSamples

        L = layerCount(i);

        %% Random positive layer thicknesses

        cuts = sort(randperm(gridSize - 1, L - 1));

        thickness = diff([0, cuts, gridSize]);

        fractions = thickness / gridSize;

        %% Sample intrinsic permeability

        % Log-uniform sampling distribution.
        % IMPORTANT: stored values remain in ordinary Darcy units.
        % No log10 transformation is applied to X or Y.

        coeffD = 10 .^ ( ...
            log10(kMinD) + ...
            rand(1, L) .* log10(kMaxD / kMinD) ...
        );

        %% Build 32 x 32 material

        material = zeros(gridSize, gridSize);

        position = 1;

        for j = 1:L

            thicknessJ = thickness(j);

            if orientation(i) == 1

                % Horizontal layers
                rows = position:(position + thicknessJ - 1);

                material(rows, :) = coeffD(j);

            else

                % Vertical layers
                cols = position:(position + thicknessJ - 1);

                material(:, cols) = coeffD(j);

            end

            position = position + thicknessJ;

        end

        %% Flatten material into feature vector

        X(i, :) = material(:)';

        %% Store layer metadata

        layerThickness(i, 1:L) = thickness;
        layerCoefficientsD(i, 1:L) = coeffD;
        layerFractions(i, 1:L) = fractions;

        %% Analytical effective permeability

        % Parallel to layers: arithmetic mean
        Kparallel = sum(fractions .* coeffD);

        % Perpendicular to layers: harmonic mean
        Kperpendicular = 1 / sum(fractions ./ coeffD);

        %% Assign tensor components

        if orientation(i) == 1

            % Horizontal layers:
            % X direction is parallel
            % Y direction is perpendicular

            Kxx = Kparallel;
            Kyy = Kperpendicular;

        else

            % Vertical layers:
            % X direction is perpendicular
            % Y direction is parallel

            Kxx = Kperpendicular;
            Kyy = Kparallel;

        end

        Kxy = 0;

        Y(i, :) = [Kxx, Kyy, Kxy];

    end

    %% 6. CONVERT TO SI UNITS

    % The ML dataset X and Y remain in Darcy.
    % SI copies are stored for physical reference.

    X_SI = X * darcyToM2;
    Y_SI = Y * darcyToM2;

    %% 7. CREATE STRATIFIED TRAIN / TEST SPLIT

    testCounts = [67, 67, 67, 67, 66, 66];

    testIDs = [];
    trainingPoolIDs = [];

    for s = 1:6

        ids = find(stratumID == s);

        ids = ids(randperm(length(ids)));

        nTest = testCounts(s);

        testIDs = [testIDs; ids(1:nTest)];

        trainingPoolIDs = [
            trainingPoolIDs;
            ids(nTest+1:end)
        ];

    end

    testIDs = testIDs(randperm(length(testIDs)));

    trainingPoolIDs = ...
        trainingPoolIDs(randperm(length(trainingPoolIDs)));

    %% 8. CREATE BALANCED TRAINING ORDERS

    trainingOrder = zeros( ...
        length(trainingPoolIDs), numberOfRepeats ...
    );

    for repeat = 1:numberOfRepeats

        trainingOrder(:, repeat) = makeBalancedOrder( ...
            trainingPoolIDs, stratumID ...
        );

    end

    %% 9. DATASET METADATA

    datasetInfo = struct();

    datasetInfo.description = ...
        'Raw layered permeability dataset';

    datasetInfo.gridSize = gridSize;
    datasetInfo.numberOfSamples = nSamples;
    datasetInfo.numberOfFeatures = nFeatures;

    datasetInfo.permeabilityUnit = 'Darcy';
    datasetInfo.permeabilityMinD = kMinD;
    datasetInfo.permeabilityMaxD = kMaxD;

    datasetInfo.darcyToM2 = darcyToM2;

    datasetInfo.waterTemperatureC = waterTemperatureC;
    datasetInfo.dynamicViscosityPaS = ...
        dynamicViscosityPaS;

    datasetInfo.dataTransformation = 'none';
    datasetInfo.samplingDistribution = 'log-uniform';

    datasetInfo.layerCountValues = possibleLayerCounts;

    datasetInfo.orientationCodes = ...
        '1 = horizontal, 2 = vertical';

    datasetInfo.targetNames = ...
        {'Kxx', 'Kyy', 'Kxy'};

    datasetInfo.targetMeaning = ...
        'Analytical effective permeability tensor';

    datasetInfo.labelMethod = ...
        'Arithmetic and harmonic layered-medium averages';

    %% 10. VALIDATION

    fprintf('\n========== DATASET VALIDATION ==========\n');

    fprintf('X dimensions: %d x %d\n', ...
        size(X, 1), size(X, 2));

    fprintf('Y dimensions: %d x %d\n', ...
        size(Y, 1), size(Y, 2));

    fprintf('X minimum: %.6e D\n', min(X(:)));
    fprintf('X maximum: %.6e D\n', max(X(:)));

    fprintf('Y Kxx minimum: %.6e D\n', min(Y(:, 1)));
    fprintf('Y Kxx maximum: %.6e D\n', max(Y(:, 1)));

    fprintf('Y Kyy minimum: %.6e D\n', min(Y(:, 2)));
    fprintf('Y Kyy maximum: %.6e D\n', max(Y(:, 2)));

    fprintf('Maximum absolute Kxy: %.6e D\n', ...
        max(abs(Y(:, 3))));

    fprintf('\nLayer count distribution:\n');

    for L = possibleLayerCounts

        fprintf('Layers %d: %d samples\n', ...
            L, sum(layerCount == L));

    end

    fprintf('\nOrientation distribution:\n');

    fprintf('Horizontal: %d\n', ...
        sum(orientation == 1));

    fprintf('Vertical: %d\n', ...
        sum(orientation == 2));

    fprintf('\nTraining pool: %d\n', ...
        length(trainingPoolIDs));

    fprintf('Test set: %d\n', length(testIDs));

    fprintf('Training sizes: ');

    fprintf('%d ', trainingSizes);

    fprintf('\n');

    %% 11. CHECK DATA INTEGRITY

    if size(X, 1) ~= nSamples || size(X, 2) ~= 1024
        error('Unexpected X dimensions.');
    end

    if size(Y, 1) ~= nSamples || size(Y, 2) ~= 3
        error('Unexpected Y dimensions.');
    end

    if any(~isfinite(X(:))) || any(~isfinite(Y(:)))
        error('Dataset contains NaN or Inf values.');
    end

    if any(X(:) < kMinD - 1e-12) || ...
       any(X(:) > kMaxD + 1e-12)

        error('Input permeability outside configured range.');

    end

    if any(Y(:, 1:2) < kMinD - 1e-12, 'all') || ...
       any(Y(:, 1:2) > kMaxD + 1e-12, 'all')

        error('Effective permeability outside configured range.');

    end

    if any(Y(:, 3) ~= 0)
        error('Kxy should be zero in this experiment.');
    end

    if length(intersect(testIDs, trainingPoolIDs)) ~= 0
        error('Training and test sets overlap.');
    end

    if length(testIDs) ~= 400 || ...
       length(trainingPoolIDs) ~= 1600

        error('Unexpected train/test split sizes.');

    end

    fprintf('\nAll dataset checks passed.\n');

    %% 12. SAVE DATASET

    outputFile = fullfile(outputDir, 'dataset_raw.mat');

    save(outputFile, ...
        'X', 'Y', ...
        'X_SI', 'Y_SI', ...
        'layerCount', ...
        'orientation', ...
        'stratumID', ...
        'profileID', ...
        'layerThickness', ...
        'layerCoefficientsD', ...
        'layerFractions', ...
        'testIDs', ...
        'trainingPoolIDs', ...
        'trainingOrder', ...
        'trainingSizes', ...
        'numberOfRepeats', ...
        'datasetInfo');

    fprintf('\nDataset saved to:\n%s\n', outputFile);

    fprintf('\nGeneration completed successfully.\n');

end


function order = makeBalancedOrder(poolIDs, stratumID)

    numberOfStrata = 6;

    stratumLists = cell(numberOfStrata, 1);

    currentPosition = ones(numberOfStrata, 1);

    for s = 1:numberOfStrata

        ids = poolIDs(stratumID(poolIDs) == s);

        ids = ids(randperm(length(ids)));

        stratumLists{s} = ids;

    end

    order = zeros(length(poolIDs), 1);

    writePosition = 1;

    while writePosition <= length(poolIDs)

        for s = 1:numberOfStrata

            if currentPosition(s) <= length(stratumLists{s})

                order(writePosition) = ...
                    stratumLists{s}(currentPosition(s));

                currentPosition(s) = currentPosition(s) + 1;

                writePosition = writePosition + 1;

            end

        end

    end

end

