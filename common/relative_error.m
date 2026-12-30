function e = relative_error(P, Y)
    % Relative Frobenius error in percent, both off-diagonal entries count.
    e = 100 * sqrt(((P - Y).^2 * [1; 1; 2]) ./ (Y.^2 * [1; 1; 2]));
end
