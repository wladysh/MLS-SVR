function check_features(name)
  d=model_data(name);
  for j=1:rows(d.F)
    x=feval(['features_' name],d,j);
    assert(max(abs(x-d.F(j,:)))<1e-8);
    if mod(j,100)==0, fprintf('%s %d/%d\n',name,j,rows(d.F)); end
  end
end
