function export_model(out, tag, model, reference)
    % Little-endian v1 binaries. Each input and each weight row is contiguous.
    n = size(model.X, 1);
    d = size(model.X, 2);
    header = [1 n d];
    switch tag
        case 'BR3K'
            name = 'brinkman3';
            assert(d == 26 && size(reference, 2) == 1030);
        case 'ML3T'
            name = 'matrixlog';
            header(end + 1) = 3;
            assert(d == 1024 && size(reference, 2) == 1027);
        otherwise
            error('Unknown model type');
    end
    assert(n > 0 && isequal(size(model.W), [n 3]) && numel(model.b) == 3);
    assert(isfinite(model.p) && model.p > 0 && all(isfinite(model.X(:))));
    assert(all(isfinite(model.W(:))) && all(isfinite(model.b(:))) && all(isfinite(reference(:))));
    file = [name '.bin'];
    if d == 1024
        file = 'matrixlog_model.bin';
    end
    fid = fopen(fullfile(out, file), 'wb', 'ieee-le');
    assert(fid >= 0, 'Cannot open model for writing');
    guard = onCleanup(@() fclose(fid));
    assert(fwrite(fid, tag, 'char') == 4);
    assert(fwrite(fid, header, 'uint32') == numel(header));
    assert(fwrite(fid, model.p, 'double') == 1);
    assert(fwrite(fid, model.X', 'double') == n * d);
    assert(fwrite(fid, model.W', 'double') == n * 3);
    assert(fwrite(fid, model.b, 'double') == 3);
    clear guard;
    dlmwrite(fullfile(out, [name '_test.csv']), reference, 'precision', '%.17g', 'delimiter', ',');
end
