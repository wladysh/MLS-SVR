
function run_raw_single_output()

    clc;

    fprintf('\n========================================\n');
    fprintf(' RAW SINGLE-OUTPUT LS-SVR\n');
    fprintf(' No log transformation\n');
    fprintf('========================================\n');

    %% 1. PATHS AND DATA

    scriptPath = mfilename('fullpath');
    experimentDir = fileparts(scriptPath);
    repoRoot = fileparts(fileparts(experimentDir));

    addpath(repoRoot);

    D = load(fullfile(experimentDir, 'dataset_raw.mat'));

    M = load(fullfile(experimentDir, 'raw_mlssvr_results.mat'));

    X = D.X;
    Y = D.Y(:, 1:2);

    trainingIDs = D.trainingPoolIDs(:);
    testIDs = D.testIDs(:);

    calibrationIDs = D.trainingOrder(1:300, 1);
    calibrationIDs = calibrationIDs(:);

    %% 2. CHECK MLSSVR RESULTS

    multi = M.results;

    if ~isequal(testIDs, multi.testIDs(:))
        error('MLSSVR and Single-Output test IDs differ.');
    end

    %% 3. HYPERPARAMETER GRID

    gammaGrid = 2.^(-5:5:15);

    squaredNorms = sum(X(calibrationIDs,:).^2, 2);

    distanceMatrix = ...
        bsxfun(@plus, squaredNorms, squaredNorms') ...
        - 2 * (X(calibrationIDs,:) * X(calibrationIDs,:)');

    distanceMatrix(distanceMatrix < 0) = 0;

    upperMask = triu(true(length(calibrationIDs)), 1);

    medianDistance = median(distanceMatrix(upperMask));

    pScale = log(2) / medianDistance;

    pFactors = [
        0.015625, 0.03125, 0.0625, ...
        0.125, 0.25, 0.5, 1, 2, 4
    ];

    pGrid = pScale .* pFactors;

    numberOfFolds = 3;

    foldID = createStratifiedFolds( ...
        calibrationIDs, D.stratumID, ...
        numberOfFolds, 20261214);

    outputNames = {'Kxx', 'Kyy'};

    %% 4. ALLOCATE RESULTS

    singleResults = struct();

    singleResults.gammaGrid = gammaGrid;
    singleResults.pGrid = pGrid;

    singleResults.predictedY = zeros(length(testIDs), 2);
    singleResults.actualY = Y(testIDs, :);

    singleResults.bestGamma = zeros(1, 2);
    singleResults.bestP = zeros(1, 2);
    singleResults.cvRMSE = zeros(1, 2);

    singleResults.trainingTime = zeros(1, 2);

    singleResults.searchResults = cell(1, 2);

    %% 5. TUNE EACH OUTPUT SEPARATELY

    for t = 1:2

        fprintf('\n========================================\n');
        fprintf(' TUNING %s\n', outputNames{t});
        fprintf('========================================\n');

        bestScore = Inf;

        bestGamma = NaN;
        bestP = NaN;

        searchResults = zeros( ...
            length(gammaGrid) * length(pGrid), 3);

        combination = 0;

        for ig = 1:length(gammaGrid)

            gamma = gammaGrid(ig);

            for ip = 1:length(pGrid)

                p = pGrid(ip);

                combination = combination + 1;

                cvPredictions = NaN(length(calibrationIDs), 1);

                validCandidate = true;

                %% Cross-validation

                for f = 1:numberOfFolds

                    trainPos = find(foldID ~= f);
                    validationPos = find(foldID == f);

                    trainIDs = calibrationIDs(trainPos);
                    validationIDs = calibrationIDs(validationPos);

                    Xtr = X(trainIDs, :);
                    Ytr = Y(trainIDs, t);

                    Xval = X(validationIDs, :);

                    try

                        [alpha, b] = trainSingleLS( ...
                            Xtr, Ytr, gamma, p);

                        prediction = predictSingleLS( ...
                            Xval, Xtr, alpha, b, p);

                        if any(~isfinite(prediction))
                            validCandidate = false;
                            break;
                        end

                        cvPredictions(validationPos) = prediction;

                    catch

                        validCandidate = false;
                        break;

                    end

                end

                %% CV score

                if validCandidate && ...
                   all(isfinite(cvPredictions))

                    score = sqrt(mean( ...
                        (cvPredictions - Y(calibrationIDs,t)).^2));

                else

                    score = Inf;

                end

                searchResults(combination,:) = ...
                    [gamma, p, score];

                if score < bestScore

                    bestScore = score;
                    bestGamma = gamma;
                    bestP = p;

                end

            end

        end

        if ~isfinite(bestScore)
            error('No valid parameters found for %s.', ...
                outputNames{t});
        end

        singleResults.bestGamma(t) = bestGamma;
        singleResults.bestP(t) = bestP;
        singleResults.cvRMSE(t) = bestScore;

        singleResults.searchResults{t} = searchResults;

        fprintf('Best gamma: %.10g\n', bestGamma);
        fprintf('Best p: %.10e\n', bestP);
        fprintf('CV RMSE: %.8f D\n', bestScore);

        %% 6. TRAIN FINAL SINGLE-OUTPUT MODEL

        Xtr = X(trainingIDs, :);
        Ytr = Y(trainingIDs, t);

        Xtest = X(testIDs, :);

        tic;

        [alpha, b] = trainSingleLS( ...
            Xtr, Ytr, bestGamma, bestP);

        singleResults.trainingTime(t) = toc;

        prediction = predictSingleLS( ...
            Xtest, Xtr, alpha, b, bestP);

        singleResults.predictedY(:,t) = prediction;

        fprintf('Final training time: %.6f seconds\n', ...
            singleResults.trainingTime(t));

    end

    %% 7. TEST METRICS AND COMPARISON

    fprintf('\n========================================\n');
    fprintf(' SINGLE VS MULTI-OUTPUT COMPARISON\n');
    fprintf('========================================\n');

    for t = 1:2

        actual = Y(testIDs, t);

        singlePrediction = singleResults.predictedY(:,t);

        multiPrediction = multi.predictedY(:,t);

        singleError = singlePrediction - actual;
        multiError = multiPrediction - actual;

        singleRMSE = sqrt(mean(singleError.^2));
        multiRMSE = sqrt(mean(multiError.^2));

        singleMAE = mean(abs(singleError));
        multiMAE = mean(abs(multiError));

        singleR2 = 1 - ...
            sum(singleError.^2) / ...
            sum((actual - mean(actual)).^2);

        multiR2 = 1 - ...
            sum(multiError.^2) / ...
            sum((actual - mean(actual)).^2);

        baselineRMSE = sqrt(mean( ...
            (mean(Y(trainingIDs,t)) - actual).^2));

        fprintf('\n%s\n', outputNames{t});

        fprintf('Single-Output:\n');
        fprintf('  MAE:  %.8f D\n', singleMAE);
        fprintf('  RMSE: %.8f D\n', singleRMSE);
        fprintf('  R2:   %.8f\n', singleR2);

        fprintf('Multi-Output:\n');
        fprintf('  MAE:  %.8f D\n', multiMAE);
        fprintf('  RMSE: %.8f D\n', multiRMSE);
        fprintf('  R2:   %.8f\n', multiR2);

        fprintf('Mean baseline RMSE: %.8f D\n', baselineRMSE);

        fprintf('Single negative predictions: %d\n', ...
            sum(singlePrediction < 0));

        fprintf('Multi negative predictions: %d\n', ...
            sum(multiPrediction < 0));

        if singleRMSE < multiRMSE
            fprintf('Better RMSE: Single-Output\n');
        elseif multiRMSE < singleRMSE
            fprintf('Better RMSE: Multi-Output\n');
        else
            fprintf('Equal RMSE\n');
        end

    end

    %% 8. SAVE RESULTS

    singleResults.method = 'Single-Output LS-SVR';
    singleResults.unit = 'Darcy';
    singleResults.transformation = 'none';
    singleResults.trainingIDs = trainingIDs;
    singleResults.testIDs = testIDs;

    save(fullfile(experimentDir, ...
        'raw_single_output_results.mat'), ...
        'singleResults');

    fprintf('\nResults saved successfully.\n');

end


function [alpha, b] = trainSingleLS(Xtrain, Ytrain, gamma, p)

    n = size(Xtrain, 1);

    K = Kerfun('rbf', Xtrain, Xtrain, p, 0);

    A = [
        0, ones(1, n);
        ones(n, 1), K + eye(n) / gamma
    ];

    rhs = [0; Ytrain(:)];

    solution = A \ rhs;

    b = solution(1);
    alpha = solution(2:end);

    if any(~isfinite(solution))
        error('Invalid LS-SVR solution.');
    end

end


function prediction = predictSingleLS( ...
    Xnew, Xtrain, alpha, b, p)

    Ktest = Kerfun('rbf', Xnew, Xtrain, p, 0);

    prediction = Ktest * alpha + b;

end


function foldID = createStratifiedFolds(ids, stratumID, k, seed)

    rng(seed, 'twister');

    foldID = zeros(length(ids), 1);

    strata = unique(stratumID(ids));

    for s = 1:length(strata)

        positions = find(stratumID(ids) == strata(s));

        positions = positions(randperm(length(positions)));

        for j = 1:length(positions)

            foldID(positions(j)) = mod(j - 1, k) + 1;

        end

    end

end

