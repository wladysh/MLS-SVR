function metrics=validate_model(d,m)
  if ~exist(d.out,'dir'), mkdir(d.out); end
  idx=d.n+1:rows(d.F);
  P=predict_model(d,m,idx); Y=d.K(idx,:);
  assert(all(isfinite(P(:))) && all(P(:,1)>0 & P(:,1).*P(:,2)>P(:,3).^2));
  e=tensor_error(P,Y);
  invK=@(k) k(:,[2 1 3]).*[1 1 -1]./(k(:,1).*k(:,2)-k(:,3).^2);
  er=tensor_error(invK(P),invK(Y));
  metrics=zeros(numel(d.count),6);
  fid=fopen(fullfile(d.out,'metrics.csv'),'w'); assert(fid>=0);
  guard=onCleanup(@() fclose(fid));
  header='group,n,median_pct,mean_pct,p95_pct,max_pct,p95_inverse_pct,above_5';
  fprintf(fid,'%s\n',header); disp(header);
  offset=0;
  for j=1:numel(d.count)
    ii=offset+(1:d.count(j)); offset=offset+d.count(j);
    g=d.groups{j}; q=e(ii);
    metrics(j,:)=[median(q),mean(q),percent95(q),max(q),percent95(er(ii)),sum(q>5)];
    for stream=[1 fid]
      fprintf(stream,'%s,%d,%.8g,%.8g,%.8g,%.8g,%.8g,%d\n',g,numel(ii),metrics(j,:));
    end
    if strcmp(d.name,'brinkman')
      if j>1, assert(~any(abs(Y(ii,3))>1e-8 & P(ii,3).*Y(ii,3)<=0)); end
      if strcmp(g,'test'), assert(percent95(q)<5); end
      if strcmp(g,'sweep'), assert(max(q)<5); end
      if strcmp(g,'FEM')
        assert(max(q)<2);
        csv=[1000*(1-double(d.fields(d.n+ii,:))),P(ii,:),Y(ii,:)];
        dlmwrite(fullfile(d.out,'brinkman_test.csv'),csv,'delimiter',',','precision','%.17g');
      end
    else
      if strcmp(g,'fresh'), assert(percent95(q)<1.3); end
      if strcmp(g,'fresh_stress'), assert(mean(q)<4.2); end
    end
  end
  if strcmp(d.name,'laplace')
    ii=2451:3360;
    csv=[d.meta(d.n+ii,:),Y(ii,:),P(ii,:),e(ii)];
    path=fullfile(d.out,'laplace_test.csv');
    f=fopen(path,'w');assert(f>=0);
    fprintf(f,'group,n,angle,shift,A,B,w1,w2,w3,w4,w5,w6,w7,w8,Fxx,Fyy,Fxy,Mxx,Myy,Mxy,error_pct\n');
    fclose(f);
    dlmwrite(path,csv,'-append','delimiter',',','precision','%.17g');
  end
  disp('Validation passed');
end
function p=percent95(x)
  x=sort(x); u=1+0.95*(numel(x)-1);
  p=x(floor(u))+(u-floor(u))*(x(ceil(u))-x(floor(u)));
end
