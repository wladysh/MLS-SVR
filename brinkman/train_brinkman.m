function dest = train_brinkman()
  % Direct Xu-type multioutput least-squares SVR in MatrixLog coordinates.
  % Shared output mode and two contrast modes diagonalize the 3n system.
  root=fileparts(mfilename('fullpath'));
  dest=fullfile(fileparts(root),'runs','brinkman');
  load(fullfile(dest,'training.mat'));
  n=rows(X); m=columns(Y);
  printf("Octave %s, n=%d, features=%d\n",version,n,columns(X));fflush(stdout);
  [W,bias,K] = fit_brinkman(X,Y,gamma,lambda,p);
  fid=fopen(fullfile(dest,'brinkman.txt'),'w');assert(fid>=0);
  fprintf(fid,'BKV3 %d %d %.17g\n',n,columns(X),p);
  fprintf(fid,'%.17g\n',[mu(:);sd(:);bias(:);reshape(X',[],1);reshape(W',[],1)]);
  fclose(fid);
  export_packed(fullfile(dest,'brinkman.bin'),'B3B1',n,columns(X),p,[mu(:);sd(:);bias(:);reshape(X',[],1);reshape(W',[],1)]);
  dlmwrite(fullfile(dest,'octave_check.csv'),K(1:10,:)*W+bias,'precision','%.17g');
end
