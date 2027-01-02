function plot_results(name)
  d=model_data(name);
  if ~exist(d.out,'dir'),mkdir(d.out);end
  Y=d.K(d.test,:); curve=[];
  for n=d.sizes
    m=train_model(d,d.order(1:n));
    P=predict_model(d,m,d.test);
    e=tensor_error(P,Y);
    curve=[curve;n median(e) mean(e) max(e)];
  end
  dlmwrite(fullfile(d.out,'learning_curve.csv'),curve,'delimiter',',');
  figure; semilogy(curve(:,1),curve(:,2:4),'-o'); grid on;
  xlabel('Trainingsraster'); ylabel('Tensorfehler (%)'); legend('Median','Mittelwert','Maximum');
  print(fullfile(d.out,'learning_curve.png'),'-dpng','-r160');
  figure; labels={'Kxx','Kyy','Kxy'};
  for j=1:3
    subplot(1,3,j); plot(Y(:,j),P(:,j),'.'); hold on;
    lim=[min(Y(:,j)) max(Y(:,j))]; plot(lim,lim,'k--'); axis equal; grid on;
    title(labels{j}); xlabel('Referenz');ylabel('MLS-SVR');
  end
  print(fullfile(d.out,'parity.png'),'-dpng','-r160');
  if strcmp(name,'laplace')
    meta=d.meta(d.test,:);
    for item={'angle','layers','contrast'}
      switch item{1}
        case 'angle', x=meta(:,3);
        case 'layers', x=meta(:,2);
        case 'contrast', x=d.hi(d.test)./d.lo(d.test);
      end
      figure; semilogy(x,max(e,eps),'.'); grid on; xlabel(item{1});ylabel('Tensorfehler (%)');
      print(fullfile(d.out,[item{1} '.png']),'-dpng','-r160');
    end
  end
end
