function out = train_brinkman(source)
    root = setup_paths();
    if nargin < 1
        source = fullfile(root, 'brinkman', 'cells.csv');
    end
    out = fullfile(root, 'runs', 'brinkman');
    if ~exist(out, 'dir')
        mkdir(out);
    end
    [fields, X, Y, split, meta] = brinkman_dataset(source);
    save(fullfile(out, 'dataset.mat'), 'fields', 'X', 'Y', 'split', 'meta', '-v7');
    tr = split == 1;
    va = split == 2;
    te = split == 3;
    Z = tensor_log(Y);
    best = inf;
    for p = [0.1 0.3 1 3 10 30]
        for lambda = [0.0625 1 16]
            for gamma = [1e2 1e4 1e6]
                model = fit_brinkman(X(tr, :), Z(tr, :), [p lambda gamma]);
                cost = mean(relative_error(predict_tensor(model, X(va, :)), Y(va, :)));
                if cost < best
                    best = cost;
                    hp = [p lambda gamma];
                end
            end
        end
    end
    fprintf('p %.8g, lambda %.8g, gamma %.8g, validation mean %.5f%%\n', hp, best);
    save(fullfile(out, 'selection.mat'), 'hp', 'best', '-v7');
    % Add entire widths. Last fit includes the validation groups.
    widths = [unique(meta(tr, 1)); unique(meta(va, 1))];
    models = cell(size(widths));
    for j = 1:numel(widths)
        rows = ismember(meta(:, 1), widths(1:j));
        assert(~any(rows & te));
        models{j} = fit_brinkman(X(rows, :), Z(rows, :), hp);
    end
    P = evaluate_curve(out, models, X(te, :), Y(te, :));
    export_model(out, 'BR3K', models{end}, [fields(te, :) P Y(te, :)]);
end
