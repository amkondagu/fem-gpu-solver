#!/usr/bin/env python3
"""Reproducible CPU/CUDA integration, sanitizer and profiler campaign.

Run on an allocated A100 node after building with scripts/validate_ls6.sh.
Every invocation keeps a separate attempt and records commands and exit codes.
"""
import argparse, csv, datetime, hashlib, json, os, pathlib, shutil, subprocess, time

P=argparse.ArgumentParser()
P.add_argument('--phase',choices=['clean-build','smoke','contracts','sanitize','bench','coverage','kernel-general','cpu-coverage','confirm','profile','profile-hot'],required=True)
P.add_argument('--output',required=True)
A=P.parse_args()
REPO=pathlib.Path(__file__).resolve().parents[1]
ROOT=pathlib.Path(A.output).resolve();ROOT.mkdir(parents=True,exist_ok=True)
STAMP=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S')
WORK=ROOT/'work'/(A.phase+'-'+STAMP);WORK.mkdir(parents=True)
FIX=ROOT/'fixtures';FIX.mkdir(exist_ok=True)
REPORT=ROOT/(A.phase+'-'+STAMP+'.json')
records=[]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def capture(cmd):return subprocess.check_output(cmd,text=True,stderr=subprocess.STDOUT).strip()
meta={'phase':A.phase,'started_utc':STAMP,'hostname':capture(['hostname']),
      'source_sha256':{str(p.relative_to(REPO)):sha(p) for p in
                       [REPO/n for n in ['gpu_cg.cu','solver.cpp','benchmark.cpp','spmv_optimized.cu',
                                         'spmv_optimized.cuh','benchmark_optimized.cu','tests/run_validation.py']]},
      'environment':{k:os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES','OMP_PLACES','OMP_PROC_BIND','LD_LIBRARY_PATH']},
      'records':records,'state':'running'}
meta['inputs']={}
meta['repository_base']=capture(['git','-C',str(REPO),'rev-parse','HEAD'])
meta['hardware']={'cpu':capture(['lscpu']),
                  'gpu':capture(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv,noheader'])}
meta['compiler_versions']={name:capture([name,'--version']) for name in ['g++','nvcc','clang++']}
meta['notes']=['Only CUDA_VISIBLE_DEVICES=0 is used in this campaign.',
               'Sanitizer/profiler timing is diagnostic and is excluded from ordinary benchmark comparisons.',
               'Optimized full-solver configuration is fixed explicitly; kernel sweep tuning cost is separate.',
               'Original/reordered solutions are certified against the original system and requested tolerance.']
def save():REPORT.write_text(json.dumps(meta,indent=2))
def matrix(path,n,m,entries,sym=True):
    path.write_text('%%MatrixMarket matrix coordinate real '+('symmetric' if sym else 'general')+'\n'+
                    f'{n} {m} {len(entries)}\n'+''.join(f'{r+1} {c+1} {v:.17g}\n' for r,c,v in entries))
grid=[]
for r in range(49):
    grid.append((r,r,4.0))
    if r%7:grid.append((r,r-1,-1.0))
    if r>=7:grid.append((r,r-7,-1.0))
matrix(FIX/'grid7.mtx',49,49,grid)
matrix(FIX/'diagonal33.mtx',33,33,[(i,i,2+(i%13)/10) for i in range(33)])
star=[];d=[1.0]*257
for i in range(1,257):
    w=.01*(1+i%5);star.append((i,0,-w));d[0]+=w;d[i]+=w
star += [(i,i,v) for i,v in enumerate(d)]
matrix(FIX/'star257.mtx',257,257,star)
rect=[(r,(r*5+k*11)%53,(-1 if k%2 else 1)*(k+1)/7)
      for r in range(37) if r%7 for k in range(1+r%11)]
matrix(FIX/'rect37x53.mtx',37,53,rect,False)

def run(tag,cmd,expected=(0,),timeout=180,extra_env=None,csv_path=None):
    cmd=[str(c) for c in cmd];print('START',tag,flush=True);start=time.monotonic()
    for item in cmd:
        p=pathlib.Path(item)
        if p.suffix=='.mtx' and p.is_file() and str(p) not in meta['inputs']:
            with p.open() as f:
                dimensions=next(line.strip() for line in f if line.strip() and not line.startswith('%'))
            meta['inputs'][str(p)]={'sha256':sha(p),'dimensions_and_stored_entries':dimensions}
    env=os.environ.copy();env.update(extra_env or {})
    rec={'tag':tag,'command':cmd,'extra_env':extra_env or {}}
    try:
        p=subprocess.run(cmd,cwd=REPO,env=env,text=True,stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT,timeout=timeout)
        log=WORK/(tag+'.log');log.write_text(p.stdout)
        rec.update(exit_code=p.returncode,passed=p.returncode in expected,
                   output=p.stdout[-12000:],log=str(log))
        if csv_path and pathlib.Path(csv_path).exists():
            rec['rows']=list(csv.DictReader(pathlib.Path(csv_path).open()))
    except subprocess.TimeoutExpired as e:
        rec.update(passed=False,error='timeout',output=str(e.stdout or '')[-3000:])
    rec['seconds']=time.monotonic()-start;records.append(rec);save()
    print('DONE',tag,'PASS' if rec['passed'] else 'FAIL',round(rec['seconds'],2),flush=True)
    return rec

def solve(tag,kind,path,method='jacobi_pcg',kernel='warp',budget=50000,repeats=2,warmups=0,
          rhs='known',expect_failure=False,static=False,timeout=180,config=None):
    out=WORK/(tag+'.csv')
    cmd=[REPO/('gpu_cg' if kind=='gpu' else 'build/run_cpu_benchmarks'),path,out,'--solver',method,
         '--max-iterations',budget,'--repeats',repeats,'--warmups',warmups,'--rhs',rhs]
    if kind=='gpu':
        cmd+=['--spmv',kernel]
        if kernel=='optimized':
            c=config or {'lanes':8,'threads':128,'broadcast':1,'max_blocks':2 if path.parent==FIX else 0}
            cmd+=['--lanes',c['lanes'],'--block-threads',c['threads'],'--broadcast',c['broadcast'],'--max-blocks',c['max_blocks']]
    else:cmd+=['--static-only' if static else '--serial-only']
    rec=run(tag,cmd,expected=(0,2) if expect_failure else (0,),timeout=timeout,csv_path=out)
    rows=rec.get('rows',[]);expected_rows=2*repeats*(4 if kind=='cpu' and static else 1)
    rec['passed'] &= len(rows)==expected_rows and all(0<=int(r['iterations'])<=budget for r in rows)
    if not expect_failure:rec['passed'] &= all(r['correct']=='1' and r['status']=='converged' for r in rows)
    if path.stem=='bcsstm27':
        rec['passed'] &= rec.get('exit_code')==2 and all(r['correct']=='0' and r['status']=='nonpositive_curvature' for r in rows)
    if budget==0:rec['passed'] &= all(r['correct']=='0' and int(r['iterations'])==0 for r in rows)
    save();return rec

def collection():
    names=[f'bcsstk{n:02d}' for n in [1,2,11,12,13,14,15,16,17,18]]+[
        'bcsstm27','nos3','nos7','s1rmq4m1','s1rmt3m1','s2rmq4m1','s2rmt3m1',
        's3rmq4m1','s3rmt3m1','s3rmt3m3','s3dkq4m2','s3dkt3m2']
    return ([REPO/'matrices/NIST_matrices'/(n+'.mtx') for n in names]+
            [REPO/'matrices/generated_symmetric_matrices'/f'lap2d_{n}x{n}.mtx' for n in [128,256,512,768]])
HARD={'nos7','s3rmq4m1','s3rmt3m1','s3rmt3m3','s3dkq4m2','s3dkt3m2'}

save()
try:
    if A.phase=='clean-build':
        fresh=WORK/'source';fresh.mkdir()
        for pattern in ['*.cpp','*.cu','*.cuh','Makefile.gpu_cg','Makefile.optimized']:
            for path in REPO.glob(pattern):shutil.copy2(path,fresh/path.name)
        for folder in ['include','src']:shutil.copytree(REPO/folder,fresh/folder)
        (fresh/'tests').mkdir()
        for name in ['test_solver.cpp','test_rcm.cpp']:shutil.copy2(REPO/'tests'/name,fresh/'tests'/name)
        run('fresh-gpu-build',['make','-C',fresh,'-f','Makefile.gpu_cg'],timeout=180)
        run('fresh-kernel-benchmark-build',['make','-C',fresh,'-f','Makefile.optimized'],timeout=180)
        cpu=fresh/'cpu'
        run('fresh-cpu-build',['g++','-O3','-std=c++20','-fopenmp','-I'+str(fresh/'include'),
            *[fresh/n for n in ['run_cpu_benchmarks.cpp','read_mtx.cpp','src/spmv.cpp','src/rcm.cpp']],'-o',cpu],timeout=180)
        for name,sources in [('solver',['tests/test_solver.cpp']),('rcm',['tests/test_rcm.cpp','src/rcm.cpp'])]:
            target=fresh/('test_'+name)
            run('fresh-'+name+'-test-build',['g++','-O2','-std=c++17','-I'+str(fresh/'include'),'-I'+str(fresh),
                *[fresh/n for n in sources],'-o',target],timeout=90)
            run('fresh-'+name+'-test',[target])
        for kernel in ['warp','optimized']:
            out=WORK/('fresh-'+kernel+'.csv')
            run('fresh-gpu-'+kernel,[fresh/'gpu_cg',FIX/'star257.mtx',out,'--spmv',kernel,
                '--rhs','known','--repeats','1','--warmups','0','--max-iterations','2000'],csv_path=out)
        out=WORK/'fresh-cpu.csv'
        run('fresh-cpu-solve',[cpu,FIX/'grid7.mtx',out,'--static-only','--rhs','known',
            '--repeats','1','--warmups','0','--max-iterations','2000'],csv_path=out)
        run('fresh-kernel-sweep',[fresh/'benchmark_optimized',FIX/'star257.mtx'],timeout=180)
    elif A.phase=='smoke':
        run('rcm-unit',[REPO/'build/test_rcm'])
        run('solver-unit',[REPO/'build/test_solver'])
        for name in ['grid7','star257','rect37x53']:
            run('all-configs-'+name,[REPO/'benchmark_optimized',FIX/(name+'.mtx')],timeout=300)
        for name in ['grid7','star257','diagonal33']:
            for method in ['cg','jacobi_pcg','jacobi_pcg_refined']:
                for kernel in ['warp','optimized']:
                    solve(name+'-'+method+'-'+kernel,'gpu',FIX/(name+'.mtx'),method,kernel,budget=2000)
        for method in ['cg','jacobi_pcg_refined']:
            for kernel in ['warp','optimized']:
                for budget in [0,1,7,51]:
                    solve(f'budget-{method}-{kernel}-{budget}','gpu',FIX/'grid7.mtx',method,kernel,budget=budget,expect_failure=True)
        for method in ['cg','jacobi_pcg','jacobi_pcg_refined']:
            solve('cpu-'+method,'cpu',FIX/'grid7.mtx',method,static=True,budget=2000)
        for name in ['nos7','s3rmq4m1','s3rmt3m1','s3rmt3m3','s3dkq4m2','s3dkt3m2']:
            for kernel in ['warp','optimized']:
                solve('real-'+name+'-'+kernel,'gpu',REPO/'matrices/NIST_matrices'/(name+'.mtx'),
                      'jacobi_pcg_refined',kernel,budget=150000,repeats=1,rhs='ones',timeout=240)
        for kernel in ['warp','optimized']:
            rec=solve('indefinite-'+kernel,'gpu',REPO/'matrices/NIST_matrices/bcsstm27.mtx',
                      kernel=kernel,repeats=1,rhs='ones',expect_failure=True)
            rec['passed'] &= all(r['status']=='nonpositive_curvature' and r['correct']=='0' for r in rec.get('rows',[]));save()
        for tag,args in [('bad-lanes',['--spmv','optimized','--lanes','3']),('bad-broadcast',['--broadcast','2'])]:
            run(tag,[REPO/'gpu_cg',FIX/'grid7.mtx',WORK/(tag+'.csv'),*args],expected=(1,))
        run('rectangular-fused-rejected',[REPO/'benchmark_optimized',FIX/'rect37x53.mtx','--kernel','optimized_dot','--once'],expected=(1,))
    elif A.phase=='contracts':
        stub=WORK/'wrapper-failure';stub.mkdir()
        (stub/'build').mkdir();(stub/'matrices/NIST_matrices').mkdir(parents=True)
        (stub/'matrices/NIST_matrices/test.mtx').write_text('fixture for a failing executable\n')
        for name in ['run_gpu_cg_benchmarks.sh','run_benchmarks.sh']:shutil.copy2(REPO/name,stub/name)
        for path in [stub/'gpu_cg',stub/'build/run_cpu_benchmarks']:
            path.write_text('#!/usr/bin/env bash\nexit 2\n');path.chmod(0o755)
        run('gpu-wrapper-propagates-failure',['bash',stub/'run_gpu_cg_benchmarks.sh'],expected=(11,))
        run('cpu-wrapper-propagates-failure',['bash',stub/'run_benchmarks.sh'],expected=(1,),extra_env={'PLOT_RESULTS':'0'})
        rec=run('warp-fixed-launch-label',[REPO/'benchmark_optimized',FIX/'star257.mtx',
                '--kernel','warp_dot','--lanes','8','--threads','128','--once'])
        rec['passed'] &= 'warp_dot,32,256,0,0,,' in rec.get('output','');save()
    elif A.phase=='sanitize':
        run('solver-asan-ubsan',[REPO/'build/test_solver_asan'])
        run('cpu-openmp-tsan',[REPO/'build/run_cpu_benchmarks_tsan',FIX/'grid7.mtx',WORK/'tsan.csv',
                             '--rhs','known','--repeats','1','--warmups','0','--max-iterations','2000'],
            extra_env={'OMP_TOOL':'enabled','OMP_TOOL_LIBRARIES':'/scratch/tacc/apps/llvm/18.1.7/lib/libarcher.so',
                       'ARCHER_OPTIONS':'verbose=1','TSAN_OPTIONS':'ignore_noninstrumented_modules=1:halt_on_error=1:exitcode=66'})
        run('cpu-refined-tsan',[REPO/'build/run_cpu_benchmarks_tsan',FIX/'grid7.mtx',WORK/'tsan-refined.csv',
                             '--solver','jacobi_pcg_refined','--rhs','known','--repeats','1','--warmups','0','--max-iterations','2000'],
            extra_env={'OMP_TOOL':'enabled','OMP_TOOL_LIBRARIES':'/scratch/tacc/apps/llvm/18.1.7/lib/libarcher.so',
                       'ARCHER_OPTIONS':'verbose=1','TSAN_OPTIONS':'ignore_noninstrumented_modules=1:halt_on_error=1:exitcode=66'})
        positive=WORK/'intentional-race.cpp'
        positive.write_text('#include <thread>\nvolatile int value=0;\nint main(){auto f=[](){for(int i=0;i<10000;++i)++value;};std::thread a(f),b(f);a.join();b.join();}\n')
        resource=['-resource-dir',os.environ['FEM_CLANG_RESOURCE_DIR']] if os.environ.get('FEM_CLANG_RESOURCE_DIR') else []
        run('tsan-positive-build',['clang++',*resource,'-O1','-g','-fsanitize=thread','-pthread',positive,'-o',WORK/'intentional-race'])
        control=run('tsan-positive-control',[WORK/'intentional-race'],expected=(66,),
                    extra_env={'TSAN_OPTIONS':'ignore_noninstrumented_modules=1:halt_on_error=1:exitcode=66'})
        control['passed'] &= 'ThreadSanitizer: data race' in control.get('output','');save()
        for tool in ['memcheck','racecheck']:
            for kernel in ['warp_dot','optimized_dot']:
                run(tool+'-'+kernel,['compute-sanitizer','--tool',tool,'--error-exitcode','86',
                    REPO/'benchmark_optimized',FIX/'star257.mtx','--kernel',kernel,'--lanes','8',
                    '--threads','128','--broadcast','1','--max-blocks','2','--once'],timeout=300)
            for lanes,threads,broadcast in [(2,512,0),(32,512,1)]:
                run(tool+f'-boundary-l{lanes}-t{threads}',['compute-sanitizer','--tool',tool,'--error-exitcode','86',
                    REPO/'benchmark_optimized',FIX/'star257.mtx','--kernel','optimized_dot','--lanes',lanes,
                    '--threads',threads,'--broadcast',broadcast,'--max-blocks','1','--once'],timeout=300)
            run(tool+'-warp-full-solver',['compute-sanitizer','--tool',tool,'--error-exitcode','86',REPO/'gpu_cg',
                FIX/'grid7.mtx',WORK/(tool+'-warp-solver.csv'),'--spmv','warp','--rhs','known',
                '--repeats','1','--warmups','0','--max-iterations','2000'],timeout=300)
            run(tool+'-full-solver',['compute-sanitizer','--tool',tool,'--error-exitcode','86',REPO/'gpu_cg',
                FIX/'grid7.mtx',WORK/(tool+'-solver.csv'),'--spmv','optimized','--lanes','8','--block-threads','128',
                '--broadcast','1','--max-blocks','2','--rhs','known','--repeats','1','--warmups','0',
                '--max-iterations','2000'],timeout=300)
    elif A.phase=='bench':
        for name in ['bcsstk13','bcsstk17','bcsstk18','s1rmq4m1',
                     'lap2d_128x128','lap2d_256x256','lap2d_512x512','lap2d_768x768']:
            path=REPO/('matrices/generated_symmetric_matrices' if name.startswith('lap') else 'matrices/NIST_matrices')/(name+'.mtx')
            solve('cpu-'+name,'cpu',path,repeats=5,warmups=1,rhs='ones',static=True,timeout=900)
            sweep=run('kernel-sweep-'+name,[REPO/'benchmark_optimized',path],timeout=300)
            lines=pathlib.Path(sweep['log']).read_text().splitlines()
            header=next(i for i,line in enumerate(lines) if line.startswith('kernel,lanes,'))
            tuning=list(csv.DictReader(lines[header:]))
            selected=next(r for r in tuning if r['kernel']=='selected_dot')
            config={k:int(selected[k]) for k in ['lanes','threads','broadcast','max_blocks']}
            sweep['selected_config']=config;save()
            for kernel in ['warp','optimized']:
                solve('gpu-'+name+'-'+kernel,'gpu',path,kernel=kernel,repeats=5,warmups=2,rhs='ones',config=config)
        for name in ['nos7','s3rmq4m1']:
            path=REPO/'matrices/NIST_matrices'/(name+'.mtx')
            solve('cpu-refined-'+name,'cpu',path,'jacobi_pcg_refined',budget=150000,repeats=5,warmups=1,rhs='ones',static=True,timeout=600)
            for kernel in ['warp','optimized']:
                solve('gpu-refined-'+name+'-'+kernel,'gpu',path,'jacobi_pcg_refined',kernel,budget=150000,repeats=5,warmups=1,rhs='ones')
    elif A.phase=='coverage':
        # Cover the entire supplied collection plus two additional public SPD cases.
        inputs=collection()
        for path in inputs:
            run('kernel-coverage-'+path.stem,[REPO/'benchmark_optimized',path],timeout=300)
            if path.stem not in {'bcsstk01','bcsstk02'}:continue
            solve('cpu-extra-'+path.stem,'cpu',path,repeats=5,warmups=1,rhs='ones',static=True)
        # Kernel and solver coverage are distinct: preserve all failure diagnostics.
        for path in inputs:
            method='jacobi_pcg_refined' if path.stem in HARD else 'jacobi_pcg'
            for kernel in ['warp','optimized']:
                solve('solver-coverage-'+path.stem+'-'+kernel,'gpu',path,method,kernel,
                      budget=150000 if path.stem in HARD else 50000,
                      repeats=5 if path.stem in {'bcsstk01','bcsstk02'} else 1,
                      warmups=1 if path.stem in {'bcsstk01','bcsstk02'} else 0,
                      rhs='ones',expect_failure=path.stem=='bcsstm27',timeout=240)
    elif A.phase=='kernel-general':
        paths=sorted((REPO/'matrices/generated_nonsymmetric_matrices').glob('*.mtx'))
        if len(paths)!=10:raise ValueError('Expected the ten teammate-provided nonsymmetric matrices')
        for path in paths:
            run('kernel-general-'+path.stem,[REPO/'benchmark_optimized',path],timeout=300)
    elif A.phase=='cpu-coverage':
        for path in collection():
            solve('cpu-coverage-'+path.stem,'cpu',path,
                  'jacobi_pcg_refined' if path.stem in HARD else 'jacobi_pcg',
                  budget=150000 if path.stem in HARD else 50000,repeats=1,warmups=0,
                  rhs='ones',expect_failure=path.stem=='bcsstm27',timeout=900)
    elif A.phase in ['confirm','profile','profile-hot']:
        configs={}
        for manifest in sorted(ROOT.glob('bench-*.json'),reverse=True):
            for r in json.loads(manifest.read_text())['records']:
                if r['tag'].startswith('kernel-sweep-') and r.get('selected_config'):
                    configs.setdefault(r['tag'][len('kernel-sweep-'):],r['selected_config'])
        if A.phase=='confirm':
            names=['bcsstk01','bcsstk02','bcsstk13','bcsstk17','bcsstk18','s1rmq4m1',
                   'lap2d_128x128','lap2d_256x256','lap2d_512x512','lap2d_768x768']
            for name in names:
                path=REPO/('matrices/generated_symmetric_matrices' if name.startswith('lap') else 'matrices/NIST_matrices')/(name+'.mtx')
                for block,kernels in enumerate([['warp','optimized'],['optimized','warp']]):
                    for kernel in kernels:
                        rec=solve(f'confirm-{name}-block{block}-{kernel}','gpu',path,kernel=kernel,
                                  repeats=5,warmups=1000 if name in ['bcsstk01','bcsstk02'] else 20,
                                  rhs='ones',config=configs.get(name),timeout=300)
                        rec['run_block']=block;save()
            meta['state']='complete' if all(r['passed'] for r in records) else 'failed';save()
            print('RESULT',meta['state'],len(records),REPORT,flush=True)
            raise SystemExit(0 if meta['state']=='complete' else 2)
        if A.phase=='profile-hot':
            # check() launches once, then time_ms() launches three warmups.
            # Profile the first timed launch without flushing caches between replays.
            for name in ['bcsstk13','bcsstk17','lap2d_768x768']:
                path=REPO/('matrices/generated_symmetric_matrices' if name.startswith('lap') else 'matrices/NIST_matrices')/(name+'.mtx')
                config=configs[name]
                for kernel in ['warp_dot','optimized_dot']:
                    prefix=WORK/('ncu-hot-'+name+'-'+kernel)
                    run(prefix.name,['ncu','--set','full','--launch-skip','4','--launch-count','1',
                        '--cache-control','none','--clock-control','none','--export',prefix,
                        REPO/'benchmark_optimized',path,'--kernel',kernel,'--lanes',config['lanes'],
                        '--threads',config['threads'],'--broadcast',config['broadcast'],
                        '--max-blocks',config['max_blocks'],'--warmups','3','--repeats','1'],timeout=300)
                    if prefix.with_suffix('.ncu-rep').exists():
                        run('csv-'+prefix.name,['ncu','--import',prefix.with_suffix('.ncu-rep'),'--page','raw','--csv'],timeout=90)
            meta['state']='complete' if all(r['passed'] for r in records) else 'failed'
            save()
            print('RESULT',meta['state'],len(records),REPORT,flush=True)
            raise SystemExit(0 if meta['state']=='complete' else 2)
        for name in ['bcsstk17','lap2d_128x128']:
            path=REPO/('matrices/generated_symmetric_matrices' if name.startswith('lap') else 'matrices/NIST_matrices')/(name+'.mtx')
            run('cpu-phases-'+name,[REPO/'build/profile_cpu',path,WORK/('cpu-phases-'+name+'.csv')],timeout=300,csv_path=WORK/('cpu-phases-'+name+'.csv'))
        path=REPO/'matrices/NIST_matrices/bcsstk17.mtx'
        run('cpu-perf-stat',['perf','stat','-x,','-e','cycles,instructions,cache-references,cache-misses',
              REPO/'build/run_cpu_benchmarks',path,WORK/'perf-cpu.csv','--serial-only','--repeats','3','--warmups','1'],timeout=180)
        for name in ['bcsstk13','bcsstk17','lap2d_768x768']:
          path=REPO/('matrices/generated_symmetric_matrices' if name.startswith('lap') else 'matrices/NIST_matrices')/(name+'.mtx')
          config=configs.get(name,{'lanes':8,'threads':128,'broadcast':1,'max_blocks':0})
          for kernel in ['warp_dot','optimized_dot']:
            prefix=WORK/('ncu-'+name+'-'+kernel)
            run('ncu-'+name+'-'+kernel,['ncu','--set','full','--launch-count','1','--clock-control','none',
                '--export',prefix,REPO/'benchmark_optimized',path,'--kernel',kernel,'--lanes',config['lanes'],
                '--threads',config['threads'],'--broadcast',config['broadcast'],'--max-blocks',config['max_blocks'],'--once'],timeout=300)
            if prefix.with_suffix('.ncu-rep').exists():
                run('ncu-csv-'+name+'-'+kernel,['ncu','--import',prefix.with_suffix('.ncu-rep'),'--page','raw','--csv'],timeout=90)
        for name in ['bcsstk13','bcsstk17']:
          path=REPO/'matrices/NIST_matrices'/(name+'.mtx');config=configs[name]
          for kernel in ['warp','optimized']:
            tag=name+'-'+kernel
            run('nsys-'+tag,['nsys','profile','--trace=cuda,nvtx,osrt','--cuda-graph-trace=node','--sample=none','--cpuctxsw=none',
                '--output='+str(WORK/('timeline-'+tag)),REPO/'gpu_cg',path,WORK/('trace-'+tag+'.csv'),
                '--spmv',kernel,'--lanes',config['lanes'],'--block-threads',config['threads'],
                '--broadcast',config['broadcast'],'--max-blocks',config['max_blocks'],
                '--rhs','ones','--repeats','1','--warmups','0'],timeout=240)
            report=WORK/('timeline-'+tag+'.nsys-rep')
            if report.exists():
                run('nsys-stats-'+tag,['nsys','stats','--format','csv','--report',
                    'cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_api_sum,nvtx_sum',report],timeout=120)
    meta['state']='complete' if all(r['passed'] for r in records) else 'failed'
except Exception as e:
    meta['state']='error';meta['error']=repr(e);raise
finally:
    meta['finished_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();save()
print('RESULT',meta['state'],sum(r['passed'] for r in records),'/',len(records),REPORT,flush=True)
raise SystemExit(0 if meta['state']=='complete' else 2)
