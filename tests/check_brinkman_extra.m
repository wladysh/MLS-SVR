function check_brinkman_extra()
  root=setup_paths();
  d=load(fullfile(root,'tests','brinkman_extra.mat'));
  d.name='brinkman'; m=read_model(model_data(d.name),fullfile(root,'runs','brinkman','brinkman.bin'));
  F=zeros(rows(d.fields),38);
  for j=1:rows(F), F(j,:)=features_brinkman(d,j); end
  d.F=F; P=predict_model(d,m,1:rows(F));
  assert(max(abs(P(:)-d.expected(:)))<1e-7);
  E=tensor_error(P,d.K);
  invK=@(k) k(:,[2 1 3]).*[1 1 -1]./(k(:,1).*k(:,2)-k(:,3).^2);
  R=tensor_error(invK(P),invK(d.K));
  labels={'angles','random','pair'};
  for j=1:3
    i=d.group==j & d.keep;
    fprintf('%s n=%d median K %.5f%% max K %.5f%% median R %.5f%%\n',labels{j},nnz(i),median(E(i)),max(E(i)),median(R(i)));
  end
  assert(max(E(d.group==1))<4 && median(E(d.group==2 & d.keep))<1);
end
