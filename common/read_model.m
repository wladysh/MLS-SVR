function m=read_model(d,path)
  fid=fopen(path,'rb','ieee-le'); assert(fid>=0);
  guard=onCleanup(@() fclose(fid));
  assert(strcmp(char(fread(fid,4,'uint8')'),d.tag));
  n=fread(fid,1,'uint32'); f=fread(fid,1,'uint32');
  assert(n==d.n && f==columns(d.F));
  m.p=fread(fid,1,'double');
  v=fread(fid,Inf,'double');
  assert(numel(v)==2*f+3+n*(f+3) && all(isfinite(v)) && abs(m.p-d.p)<1e-12);
  m.mu=v(1:f)'; m.sd=v(f+1:2*f)'; m.b=v(2*f+1:2*f+3)';
  assert(all(m.sd>0));
  m.X=reshape(v(2*f+4:end-3*n),f,n)';
  m.W=reshape(v(end-3*n+1:end),3,n)';
end
