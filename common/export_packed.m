function export_packed(path, tag, n, d, p, values)
  assert((strcmp(tag,'L2B1') && d==41) || (strcmp(tag,'B3B1') && d==38));
  assert(n>0 && n<=100000 && p>0 && isfinite(p));
  assert(numel(values)==2*d+3+n*(d+3) && all(isfinite(values(:))));
  assert(all(values(d+1:2*d)>0));
  fid=fopen(path,'wb','ieee-le');
  assert(fid>=0);
  guard=onCleanup(@() fclose(fid));
  assert(fwrite(fid,tag,'char')==4);
  assert(fwrite(fid,[n d],'uint32')==2);
  assert(fwrite(fid,p,'double')==1);
  assert(fwrite(fid,values,'double')==numel(values));
  clear guard;
end
