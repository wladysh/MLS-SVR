function [X, Y, M] = laplace_dataset(N)
    [x, y] = meshgrid(-15.5:15.5, 15.5:-1:-15.5);
    X = zeros(8 * N, 1024);
    Y = zeros(8 * N, 3);
    M = zeros(8 * N, 6);
    % One uniform draw per width keeps the seed stable across Octave versions.
    D = 1 + floor(31 * rand(N, 1));
    K = 10.^(-2 + 3 * rand(N, 2));
    for i = 1:N
        d = D(i);
        a = K(i, 1);
        b = K(i, 2);
        A = (d * a + (32 - d) * b) / 32;
        H = 32 / (d / a + (32 - d) / b);
        angles = 180 * rand(1, 8);
        for j = 1:8
            k = 8 * (i - 1) + j;
            c = cosd(angles(j));
            s = sind(angles(j));
            u = mod(-s * x + c * y + 16, 32);
            row = b * ones(1, 1024);
            row(reshape(u.', 1, []) < d) = a;
            X(k, :) = row;
            Y(k, :) = [A * c^2 + H * s^2 A * s^2 + H * c^2 (A - H) * s * c];
            M(k, :) = [i angles(j) d 32 - d a b];
        end
    end
end
