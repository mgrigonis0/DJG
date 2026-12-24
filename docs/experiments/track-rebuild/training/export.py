import sys,pickle; m=pickle.load(open(sys.argv[1],'rb')); [x.b.save_model(f'{sys.argv[2]}_{k}.txt') for k,x in enumerate(m,1)]
