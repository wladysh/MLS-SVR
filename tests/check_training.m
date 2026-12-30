function check_training()
    % Small independent check against the original Xu toolbox.
    setup_paths();
    rng(42, 'twister');
    [X, Y] = laplace_dataset(8);
    X = log(X);
    Z = tensor_log(Y);
    assert(max(max(abs(tensor_exp(Z) - Y))) < 1e-10);
    p = 0.0001666191802;
    gamma = 1000 / 3;
    lambda = 1;
    [W, b] = fit_prefixes(X(1:48, :), Z(1:48, :), gamma, lambda, p, 8, [24 48]);
    for i = 1:2
        tr = 1:(24 * i);
        te = 49:64;
        [alpha, bias] = MLSSVRTrain(X(tr, :), Z(tr, :), gamma, lambda, p);
        ref = MLSSVRPredict(X(te, :), Z(te, :), X(tr, :), alpha, bias, lambda, p);
        pred = Kerfun('rbf', X(te, :), X(tr, :), p, 0) * W{i} + b{i};
        assert(max(abs(ref(:) - pred(:))) < 1e-7);
    end
    root = setup_paths();
    [F, features, ~, split, meta] = brinkman_dataset(fullfile(root, 'brinkman', 'cells.csv'));
    assert(isequal(size(features), [64 26]) && size(F, 2) == 1024);
    assert(isempty(intersect(meta(split == 3, 1), meta(split ~= 3, 1))));
    assert(all(features(:, 14) == 0));
    disp('Training checks passed');
end
