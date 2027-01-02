function out=train_export(name)
  d=model_data(name);
  m=train_model(d,1:d.n);
  out=d.out;
  if ~exist(out,'dir'), mkdir(out); end
  path=fullfile(out,[name '.bin']);
  temp=[tempname(out) '.bin'];
  values=[m.mu(:);m.sd(:);m.b(:);reshape(m.X',[],1);reshape(m.W',[],1)];
  export_packed(temp,d.tag,d.n,columns(m.X),m.p,values);
  check=read_model(d,temp);
  assert(isequal(check.X,m.X) && isequal(check.W,m.W) && isequal(check.b,m.b));
  validate_model(d,check);
  assert(movefile(temp,path,'f'));
  disp(path);
end
