function Y = tensor_exp(Z)
    h = (Z(:, 1) + Z(:, 2)) / 2;
    v = (Z(:, 1) - Z(:, 2)) / 2;
    r = hypot(v, Z(:, 3));
    a = exp(h + r);
    b = exp(h - r);
    t = (a + b) / 2;
    s = exp(h);
    i = r >= 1e-8;
    s(i) = (a(i) - b(i)) ./ (2 * r(i));
    Y = [t + s .* v t - s .* v s .* Z(:, 3)];
    assert(all(isfinite(Y(:))) && all(Y(:, 1) > 0 & Y(:, 1) .* Y(:, 2) > Y(:, 3).^2));
end
