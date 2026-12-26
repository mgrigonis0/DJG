import urllib.request,tarfile,sys
l=sys.argv[1]; n=int(sys.argv[2]); out='/home/user/w/voc/sp'
r=urllib.request.urlopen(urllib.request.Request(f'https://huggingface.co/datasets/fsicoli/common_voice_22_0/resolve/main/audio/{l}/test/{l}_test_0.tar',headers={'User-Agent':'dataset-download/1.0'}),timeout=60); k=0; T=tarfile.open(fileobj=r,mode='r|')
for m in T:
    if not m.isfile() or not m.name.endswith('.mp3') or m.size>400000: continue
    d=T.extractfile(m).read(); open(f'{out}/{l}_{k:04d}.mp3','wb').write(d); k+=1
    if k>=n: break
print(l,k)
