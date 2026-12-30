function out = train_laplace(mode, seed)
    root = setup_paths();
    if nargin < 1
        mode = 'quick';
    end
    if nargin < 2
        seed = 20261230;
    end
    switch mode
        case 'quick'
            sizes = [25 50 100];
            holdout = 25;
            block = 200;
        case 'full'
            sizes = [250 500 1000 1500 2000 2500];
            holdout = 500;
            block = 1000;
        otherwise
            error('Expected quick or full');
    end
    out = fullfile(root, 'runs', ['laplace_' mode]);
    if ~exist(out, 'dir')
        mkdir(out);
    end
    rng(seed, 'twister');
    [fields, Y, meta] = laplace_dataset(sizes(end) + holdout);
    n = sizes(end) * 8;
    test = n + 1:size(fields, 1);
    assert(isempty(intersect(meta(1:n, 1), meta(test, 1))));
    save(fullfile(out, 'dataset.mat'), 'fields', 'Y', 'meta', 'n', 'seed', '-v7');
    X = log(fields);
    p = 0.0001666191802;
    gamma = 1000 / 3;
    lambda = 1;
    [W, b] = fit_prefixes(X(1:n, :), tensor_log(Y(1:n, :)), gamma, lambda, p, block, sizes * 8);
    models = cell(size(sizes));
    for j = 1:numel(sizes)
        models{j} = struct('X', X(1:sizes(j) * 8, :), 'W', W{j}, 'b', b{j}, 'p', p);
    end
    P = evaluate_curve(out, models, X(test, :), Y(test, :));
    export_model(out, 'ML3T', models{end}, [fields(test, :) P]);
end
