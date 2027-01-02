function result=validate_laplace(path)
  d=model_data('laplace');
  if nargin==0, path=fullfile(d.out,'laplace.bin'); end
  result=validate_model(d,read_model(d,path));
end
