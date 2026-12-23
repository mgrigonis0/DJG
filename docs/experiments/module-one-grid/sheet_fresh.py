import sys; K=sys.argv[1:]; sys.argv=['x']; import sheet
for i in range(0,len(K),4): sheet.sheet(K[i:i+4],f'/home/user/work/fr/fs{i//4}.png')
