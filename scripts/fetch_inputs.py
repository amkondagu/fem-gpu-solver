#!/usr/bin/env python3
"""Fetch public NIST Matrix Market inputs without overwriting local matrices.

The original 20 real cases plus bcsstk01/02 and four generated Laplacians give
26 distinct inputs. bcsstm27 is an intentionally unsupported CG case.
"""
import argparse,gzip,hashlib,json,pathlib,subprocess,sys,urllib.request
P=argparse.ArgumentParser();P.add_argument('--only',nargs='*');P.add_argument('--generated',action='store_true')
A=P.parse_args();REPO=pathlib.Path(__file__).resolve().parents[1]
groups={}
for n in [1,2,11,12,13]:groups[f'bcsstk{n:02d}']='Harwell-Boeing/bcsstruc1'
for n in range(14,19):groups[f'bcsstk{n:02d}']='Harwell-Boeing/bcsstruc2'
groups['bcsstm27']='Harwell-Boeing/bcsstruc4'
for n in [3,7]:groups[f'nos{n}']='Harwell-Boeing/lanpro'
for name in ['s1rmq4m1','s1rmt3m1','s2rmq4m1','s2rmt3m1','s3rmq4m1','s3rmt3m1','s3rmt3m3','s3dkq4m2','s3dkt3m2']:
    groups[name]='misc/cylshell'
folder=REPO/'matrices/NIST_matrices';folder.mkdir(parents=True,exist_ok=True)
manifest=json.loads((folder/'sources.json').read_text()) if (folder/'sources.json').exists() else {}
for name in A.only or groups:
    url=f'https://math.nist.gov/pub/MatrixMarket2/{groups[name]}/{name}.mtx.gz'
    path=folder/(name+'.mtx')
    if not path.exists():
        print('Download',name,flush=True)
        request=urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0'})
        with urllib.request.urlopen(request,timeout=120) as f:data=gzip.decompress(f.read())
        if not data.startswith(b'%%MatrixMarket'):raise ValueError('Unexpected input format: '+url)
        path.write_bytes(data)
    manifest[name]={'source_url':url,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    print(name,manifest[name]['sha256'],flush=True)
(folder/'sources.json').write_text(json.dumps(manifest,indent=2))
if A.generated:
    out=REPO/'matrices/generated_symmetric_matrices';out.mkdir(exist_ok=True)
    for n in [128,256,512,768]:
        if not (out/f'lap2d_{n}x{n}.mtx').exists():
            subprocess.run([sys.executable,str(REPO/'scripts/generate_symmetric_matrices.py'),
                            '--outdir',str(out),'lap2d',str(n),str(n)],check=True)
    general=REPO/'matrices/generated_nonsymmetric_matrices'
    if len(list(general.glob('*.mtx')))!=10:
        subprocess.run([sys.executable,str(REPO/'scripts/generate_nonsymmetric_matrices.py'),
                        '--outdir',str(general)],check=True)
