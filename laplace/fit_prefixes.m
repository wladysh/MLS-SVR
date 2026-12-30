function [co, bi] = fit_prefixes(X, Z, gamma, lambda, p, bs, counts)
    % Prefix solutions use leading principal Cholesky factors, no test rows.
    N = size(X, 1);
    assert(all(mod(counts, bs) == 0));
    nb = N / bs;
    co = cell(size(counts));
    bi = co;
    C = repmat(mean(Z, 2), 1, 3);
    idx = @(k) (k - 1) * bs + (1:bs);
    low.LT = true;
    up.UT = true;
    % Xu coupling has two eigenspaces: the mean output and deviations.
    % Factor one regularized kernel per space and reuse its leading blocks.
    for pass = 1:2
        if pass == 1
            B = C;
            ridge = 1 / (gamma * (3 + 3 / lambda));
        else
            B = Z - C;
            ridge = lambda / (3 * gamma);
        end
        L = cell(nb, nb);
        R = [ones(N, 1) B];
        W = zeros(size(R));
        for i = 1:nb
            I = idx(i);
            q = R(I, :);
            for k = 1:i
                K = Kerfun('rbf', X(I, :), X(idx(k), :), p, 0);
                if k == i
                    K(1:bs + 1:end) = 1 + ridge;
                end
                for s = 1:k - 1
                    K = K - L{i, s} * L{k, s}';
                end
                if k == i
                    L{i, i} = chol((K + K') / 2, 'lower');
                    W(I, :) = linsolve(L{i, i}, q, low);
                else
                    L{i, k} = linsolve(L{k, k}, K', low)';
                    q = q - L{i, k} * W(idx(k), :);
                end
            end
            j = find(counts == i * bs);
            if ~isempty(j)
                V = W(1:i * bs, :);
                for k = i:-1:1
                    q = V(idx(k), :);
                    for s = k + 1:i
                        q = q - L{s, k}' * V(idx(s), :);
                    end
                    V(idx(k), :) = linsolve(L{k, k}', q, up);
                end
                b = sum(V(:, 2:end), 1) / sum(V(:, 1));
                a = V(:, 2:end) - V(:, 1) * b;
                if pass == 1
                    co{j} = a;
                    bi{j} = b;
                else
                    co{j} = co{j} + a;
                    bi{j} = bi{j} + b;
                end
                fprintf('Pass %d/2, %d training grids\n', pass, i * bs);
            end
        end
        clear L;
    end
end
