import urllib.request,urllib.parse
B='https://archive.org/download/tenletters-intothelightstems-reality/'
for n,f in (('mix','Into The Light feat. ESARA - Draft.mp3'),*[(x.split()[0].lower(),f'Ten Letters - Into The Light feat. ESARA - {x} Stem.mp3') for x in ('Bass','Cello','Drums','Female Vocal','Flute','Sax')],('profit','../thebandcalledtenletters_gmail_0771/077_1.mp3')):
    u=B+urllib.parse.quote(f) if n!='profit' else 'https://archive.org/download/thebandcalledtenletters_gmail_0771/077_1.mp3'
    try: d=urllib.request.urlopen(urllib.request.Request(u,headers={'User-Agent':'dataset-download/1.0'}),timeout=90).read(); open(f'/home/user/w/voc/real/{n}.mp3','wb').write(d); print(n,len(d))
    except Exception as e: print(n,e)
