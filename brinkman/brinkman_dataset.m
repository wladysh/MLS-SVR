function [fields, X, Y, split, meta] = brinkman_dataset(source)
    D = dlmread(source, ',');
    assert(size(D, 2) == 1031 && all(isfinite(D(:))));
    X = [];
    Y = [];
    split = [];
    fields = [];
    meta = [];
    for i = 1:size(D, 1)
        d = D(i, 1);
        tx = D(i, 2);
        ty = D(i, 3);
        % Direct FEM cross checks at 90 and -45 degrees are kept separate.
        if tx == 0 || ty < 0
            continue
        end
        F = reshape(D(i, 8:end), 32, 32); % rows y increasing from bottom, columns x
        assert(all(F(:) == 0 | F(:) == 1000) && sum(F(:) == 0) == 32 * d);
        c = mean(D(i, 6:7));
        K = [D(i, 4), c; c, D(i, 5)];
        assert(min(eig(K)) > 0 && abs(diff(D(i, 6:7))) < 1e-6 * trace(K));
        % Group entire widths (including all symmetry copies) before fitting.
        group = 1;
        if mod(d, 4) == 2
            group = 3;
        elseif mod(d, 8) == 4
            group = 2;
        end
        for swap = 0:1
            for flip = 0:1
                A = F;
                R = eye(2);
                if swap
                    A = A';
                    R = [0 1; 1 0];
                end
                if flip
                    A = flipud(A);
                    R = diag([1 -1]) * R;
                end
                H = R * K * R';
                x = features(A);
                % Symmetry duplicates (up to periodic translation) have identical descriptors.
                if ~isempty(X) && any(all(bsxfun(@eq, X, x), 2))
                    continue
                end
                X(end + 1, :) = x;
                Y(end + 1, :) = [H(1, 1) H(2, 2) H(1, 2)];
                fields(end + 1, :) = A(:)';
                split(end + 1, 1) = group;
                meta(end + 1, :) = [d tx ty swap flip];
            end
        end
    end
    tr = split == 1;
    va = split == 2;
    te = split == 3;
    assert(any(tr) && any(va) && any(te), 'Need train, validation and test widths');
end

function x = features(A)
    x = mean(A(:) == 0);
    for dx = -2:2
        for dy = -2:2
            x(end + 1) = nnz(A ~= circshift(A, [dy dx])) / 1024;
        end
    end
end
