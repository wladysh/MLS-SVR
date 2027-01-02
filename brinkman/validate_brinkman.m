function result=validate_brinkman(path)
  d=model_data('brinkman');
  if nargin==0, path=fullfile(d.out,'brinkman.bin'); end
  result=validate_model(d,read_model(d,path));
end
