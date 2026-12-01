#!/usr/bin/env python3
"""Create report tables and scientific plots from preserved validation manifests."""
import argparse,csv,json,math,pathlib,shlex,sqlite3,statistics,tempfile,zipfile
P=argparse.ArgumentParser();P.add_argument('results');A=P.parse_args()
ROOT=pathlib.Path(A.results).resolve();DATA=ROOT/'data';FIG=ROOT/'figures'
DATA.mkdir(exist_ok=True);FIG.mkdir(exist_ok=True)
INPUT=ROOT
manifest_paths=sorted(INPUT.glob('*-20*.json'))
archive_temp=None
if not manifest_paths and (ROOT/'raw-evidence.zip').is_file():
    archive_temp=tempfile.TemporaryDirectory(prefix='fem-evidence-')
    INPUT=pathlib.Path(archive_temp.name)
    with zipfile.ZipFile(ROOT/'raw-evidence.zip') as archive:
        for name in archive.namelist():
            path=pathlib.PurePosixPath(name)
            if path.is_absolute() or '..' in path.parts:
                raise ValueError('Unsafe evidence archive path: '+name)
        archive.extractall(INPUT)
    manifest_paths=sorted(INPUT.glob('*-20*.json'))
if not manifest_paths:
    raise SystemExit('Expected phase JSON files or raw-evidence.zip in '+str(ROOT))
manifests=[json.loads(p.read_text()) for p in manifest_paths]
latest={m['phase']:m for m in manifests}
def artifact(path):
    p=pathlib.Path(path)
    local=INPUT/'work'/p.parent.name/p.name
    if local.exists():return local
    if p.exists():return p
    raise FileNotFoundError(local)
def write(path,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def med(rows,field):return statistics.median(float(r[field]) for r in rows)
performance=[];kernel_rows=[];checks=[];correctness=[]
for m in latest.values():
    for rec in m['records']:
        checks.append({'phase':m['phase'],'test':rec['tag'],'passed':rec['passed'],
                       'exit_code':rec.get('exit_code',''),'seconds':rec['seconds'],
                       'command':shlex.join(rec['command']),'extra_env':json.dumps(rec.get('extra_env',{}),sort_keys=True)})
        rr=rec.get('rows',[])
        if rec['tag'].startswith('solver-coverage-') or rec['tag'].startswith('cpu-coverage-'):
            correctness += [dict(row,validation_phase=m['phase']) for row in rr]
        if m['phase'] in ['bench','coverage'] and rr and len({r.get('repeat') for r in rr})==5:
            assert rec['passed'] and all(r['correct']=='1' for r in rr),rec['tag']
            performance+=rr
        if m['phase']=='bench' and rec['tag'].startswith('kernel-sweep-'):
            lines=artifact(rec['log']).read_text().splitlines()
            start=next(i for i,line in enumerate(lines) if line.startswith('kernel,lanes,'))
            for row in csv.DictReader(lines[start:]):
                row['matrix']=rec['tag'][len('kernel-sweep-'):];kernel_rows.append(row)
write(DATA/'checks.csv',checks)
write(DATA/'correctness.csv',correctness)
confirmed=latest.get('confirm',{})
if confirmed.get('state')=='complete':
    replacements=[]
    for rec in confirmed['records']:
        assert rec['passed'] and len(rec['rows'])==10,rec['tag']
        for row in rec['rows']:
            replacements.append(dict(row,run_block=rec['run_block'],measurement_phase='confirm'))
    replaced={(r['matrix'],r['solver']) for r in replacements}
    performance=[r for r in performance if not (r['backend'].startswith('gpu') and (r['matrix'],r['solver']) in replaced)]
    performance+=replacements
write(DATA/'cpu.csv',[r for r in performance if not r['backend'].startswith('gpu')])
write(DATA/'gpu.csv',[r for r in performance if r['backend'].startswith('gpu')])
blocks=[]
for name,backend,ordering,block in sorted({(r['matrix'],r['backend'],r['ordering'],r['run_block']) for r in performance if 'run_block' in r}):
    rows=[r for r in performance if (r['matrix'],r['backend'],r['ordering'],r.get('run_block'))==(name,backend,ordering,block)]
    blocks.append({'matrix':name,'backend':backend,'ordering':ordering,'run_block':block,
                   'median_ms':med(rows,'verified_solve_ms'),'min_ms':min(float(r['verified_solve_ms']) for r in rows),
                   'max_ms':max(float(r['verified_solve_ms']) for r in rows)})
write(DATA/'gpu_blocks.csv',blocks)
write(DATA/'kernel_parameters.csv',kernel_rows)
def select(name,kind,ordering='original',method='jacobi_pcg',threads=None):
    return [r for r in performance if r['matrix']==name and r['solver']==method and r['ordering']==ordering
            and ((kind=='serial' and r['backend']=='serial') or
                 (kind=='openmp' and r['backend']=='openmp') or
                 (kind=='warp' and r['backend']=='gpu_warp_'+method) or
                 (kind=='optimized' and r['backend'].startswith('gpu_optimized')))
            and (threads is None or int(r.get('threads','1'))==threads)]
def best_omp(name,method='jacobi_pcg'):
    groups={}
    for r in select(name,'openmp',method=method):groups.setdefault(int(r['threads']),[]).append(r)
    return min(groups.items(),key=lambda pair:med(pair[1],'verified_solve_ms'))
summary=[]
for name in sorted({r['matrix'] for r in performance if r['solver']=='jacobi_pcg'}):
    if not select(name,'optimized') or not select(name,'warp'):continue
    threads,cpu=best_omp(name);old=select(name,'warp');new=select(name,'optimized')
    reordered=select(name,'optimized','reordered')
    original_ms=med(new,'verified_solve_ms');reordered_ms=med(reordered,'verified_solve_ms')
    overhead=med(reordered,'reordering_ms')+med(reordered,'rhs_permutation_ms')
    summary.append({'matrix':name,'n':int(new[0]['n']),'nnz':int(new[0]['nnz']),
                    'serial_ms':med(select(name,'serial'),'verified_solve_ms'),
                    'openmp_threads':threads,'openmp_ms':med(cpu,'verified_solve_ms'),
                    'warp_ms':med(old,'verified_solve_ms'),'optimized_ms':med(new,'verified_solve_ms'),
                    'optimized_vs_warp':med(old,'verified_solve_ms')/med(new,'verified_solve_ms'),
                    'optimized_vs_openmp':med(cpu,'verified_solve_ms')/med(new,'verified_solve_ms'),
                    'warp_iterations':med(old,'iterations'),'optimized_iterations':med(new,'iterations'),
                    'warp_min_ms':min(float(r['verified_solve_ms']) for r in old),
                    'warp_max_ms':max(float(r['verified_solve_ms']) for r in old),
                    'optimized_min_ms':min(float(r['verified_solve_ms']) for r in new),
                    'optimized_max_ms':max(float(r['verified_solve_ms']) for r in new),
                    'optimized_reordered_ms':reordered_ms,'optimized_reordered_iterations':med(reordered,'iterations'),
                    'rcm_ms':med(reordered,'reordering_ms'),
                    'rcm_and_rhs_ms':overhead,
                    'rcm_break_even_reuses':math.ceil(overhead/(original_ms-reordered_ms)) if original_ms>reordered_ms else ''})
write(DATA/'performance_summary.csv',summary)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
measurement=latest.get('bench',next(iter(latest.values())))
cpu_name=next(line.split(':',1)[1].strip() for line in measurement['hardware']['cpu'].splitlines() if line.startswith('Model name:')).replace(' 64-Core Processor','')
gpu_name=next(csv.reader(measurement['hardware']['gpu'].splitlines()))[0].replace('NVIDIA ','')
machine=f"LS6 {measurement['hostname'].split('.')[0]} | {cpu_name} + one {gpu_name}"
caption=('Jacobi-PCG, rtol=1e-8, RHS=ones; CPU 5 runs, GPU 10 runs; verified solve time; setup excluded.'
         if confirmed.get('state')=='complete' else
         'Jacobi-PCG, rtol=1e-8, RHS=ones; medians of 5 runs; verified solve time, one-time setup excluded.')
fig,ax=plt.subplots(figsize=(9,5))
counts=[1,4,16,32];ax.plot(counts,counts,'k--',label='Ideal speedup')
for name in ['bcsstk17','lap2d_512x512']:
    base=med(select(name,'serial'),'verified_solve_ms')
    values=[1]+[base/med(select(name,'openmp',threads=n),'verified_solve_ms') for n in counts[1:]]
    ax.plot(counts,values,'o-',label=name)
ax.set(xscale='log',yscale='log',xlabel='CPU threads',ylabel='Speedup vs serial',title=machine+'\nCPU scaling')
ax.set_xticks(counts);ax.set_xticklabels([str(n) for n in counts])
ax.set_yticks([1,2,4,8,16,32]);ax.set_yticklabels(['1','2','4','8','16','32'])
ax.grid(alpha=.2);ax.legend();fig.text(.5,.015,caption,ha='center',fontsize=8)
fig.tight_layout(rect=(0,.05,1,1));fig.savefig(FIG/'01-required-cpu-scaling.png',dpi=180);plt.close(fig)

fig,axes=plt.subplots(1,2,figsize=(12,4.8),gridspec_kw={'width_ratios':[1.4,1]})
names=[f'lap2d_{n}x{n}' for n in [128,256,512,768]]
sizes=[int(select(name,'serial')[0]['n']) for name in names]
for kind,label in [('serial','Serial CPU'),('openmp','OpenMP 4 threads'),('warp','GPU warp'),('optimized','GPU optimized')]:
    values=[med(select(name,kind,threads=4 if kind=='openmp' else None),'verified_solve_ms') for name in names]
    axes[0].loglog(sizes,values,'o-',label=label)
axes[0].set(xlabel='Unknowns (same Laplacian family)',ylabel='Verified solve time (ms)',title='Scaling with problem size')
axes[0].set_xticks(sizes);axes[0].set_xticklabels(['16k','66k','262k','590k'])
axes[0].legend();axes[0].grid(alpha=.2)
small=[name for name in ['bcsstk01','bcsstk02'] if select(name,'serial') and select(name,'optimized')]
if small:
    positions=np.arange(len(small));width=.19
    for i,(kind,label) in enumerate([('serial','Serial CPU'),('openmp','OpenMP 4'),('warp','GPU warp'),('optimized','GPU optimized')]):
        values=[med(select(name,kind,threads=4 if kind=='openmp' else None),'verified_solve_ms') for name in small]
        axes[1].bar(positions+(i-1.5)*width,values,width,label=label)
    axes[1].set_xticks(positions);axes[1].set_xticklabels([n+'\nn='+select(n,'serial')[0]['n'] for n in small])
    axes[1].set(yscale='log',ylabel='Verified solve time (ms)',title='Small real cases: show GPU overhead')
    axes[1].set_ylim(.02,1.2);axes[1].set_yticks([.02,.05,.1,.2,.5,1]);axes[1].set_yticklabels(['0.02','0.05','0.1','0.2','0.5','1'])
    axes[1].legend(fontsize=8)
else:axes[1].axis('off')
fig.suptitle(machine);fig.text(.5,.015,caption+' Laplacian parameters tuned separately; small cases use fixed parameters.',ha='center',fontsize=8)
fig.tight_layout(rect=(0,.06,1,.94));fig.savefig(FIG/'02-required-runtime-vs-size.png',dpi=180);plt.close(fig)

real=[r for r in summary if not r['matrix'].startswith('lap')]
fig,ax=plt.subplots(figsize=(9,max(4,len(real)*.45)))
values=[r['optimized_vs_warp'] for r in real]
bars=ax.barh([r['matrix'] for r in real],values,color=['#24836b' if v>=1 else '#b9633d' for v in values])
ax.bar_label(bars,labels=[f'{v:.2f}x' for v in values],padding=4)
ax.axvline(1,color='gray',ls='--');ax.invert_yaxis();ax.set_xlim(0,max(values)*1.2)
ax.set(xlabel='Warp verified solve time / optimized verified solve time',title=machine+'\nEffect of integrating the optimized kernel')
fig.text(.5,.015,caption+' Offline kernel tuning is separate.',ha='center',fontsize=8)
fig.tight_layout(rect=(0,.06,1,1));fig.savefig(FIG/'04-full-solver-optimization.png',dpi=180);plt.close(fig)

# Targeted CPU experiment: distinguish measured phases from an Amdahl model.
cpu_phases=[];amdahl=[]
for rec in latest.get('profile',{}).get('records',[]):
    if not rec['tag'].startswith('cpu-phases-'):continue
    rows=rec['rows'];name=rec['tag'][len('cpu-phases-'):]
    for row in rows:cpu_phases.append(dict(row,matrix=name))
    one=[r for r in rows if r['threads']=='1'];many=[r for r in rows if r['threads']=='32']
    t1=med(one,'total_ms');t32=med(many,'total_ms');serial_fraction=1-med(one,'spmv_ms')/t1
    speedup=t1/t32
    amdahl.append({'matrix':name,'serial_total_ms':t1,'threads32_total_ms':t32,
                   'serial_spmv_fraction':1-serial_fraction,'serial_other_fraction':serial_fraction,
                   'amdahl_32_prediction':1/(serial_fraction+(1-serial_fraction)/32),
                   'measured_32_speedup':speedup,'effective_serial_fraction_32':(1/speedup-1/32)/(1-1/32),
                   'spmv_32_speedup':med(one,'spmv_ms')/med(many,'spmv_ms')})
write(DATA/'cpu_phases.csv',cpu_phases);write(DATA/'amdahl.csv',amdahl)
if amdahl:
    fig,axes=plt.subplots(1,len(amdahl),figsize=(10,4.5),squeeze=False)
    for ax,model in zip(axes[0],amdahl):
        rows=[r for r in cpu_phases if r['matrix']==model['matrix']]
        xs=np.arange(4);sp=[med([r for r in rows if int(r['threads'])==n],'spmv_ms') for n in counts]
        other=[med([r for r in rows if int(r['threads'])==n],'other_ms') for n in counts]
        ax.bar(xs,sp,label='Supplied SpMV');ax.bar(xs,other,bottom=sp,label='Other solver work')
        ax.set_xticks(xs);ax.set_xticklabels(counts);ax.set(xlabel='CPU threads',ylabel='Time (ms)',title=model['matrix'])
        ax.legend(fontsize=8)
    fig.suptitle('Why CPU thread scaling stops helping')
    fig.text(.5,.02,'Targeted experiment: medians of 3 runs. Other includes vectors, reductions and serial true-residual checks.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.06,1,.94));fig.savefig(FIG/'05-cpu-phases.png',dpi=180);plt.close(fig)

# Nsight Compute raw CSV has a units row followed by one row per launch.
ncu=[]
metrics={'kernel_us':'gpu__time_duration.sum','dram_gb_s':'dram__bytes.sum.per_second',
         'dram_peak_pct':'gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed',
         'sm_throughput_pct':'sm__throughput.avg.pct_of_peak_sustained_elapsed',
         'achieved_occupancy_pct':'sm__warps_active.avg.pct_of_peak_sustained_active',
         'waves_per_sm':'launch__waves_per_multiprocessor','l2_hit_pct':'lts__t_sector_hit_rate.pct',
         'registers_per_thread':'launch__registers_per_thread'}
for phase in ['profile','profile-hot']:
    for rec in latest.get(phase,{}).get('records',[]):
        if not (rec['tag'].startswith('ncu-csv-') or rec['tag'].startswith('csv-ncu-hot-')):continue
        lines=artifact(rec['log']).read_text().splitlines()
        start=next(i for i,line in enumerate(lines) if line.startswith('"ID"'))
        raw=list(csv.DictReader(lines[start:]));units=raw[0]
        prefix='ncu-csv-' if phase=='profile' else 'csv-ncu-hot-'
        label=rec['tag'][len(prefix):];name,kernel=label.rsplit('-',1)
        for row in raw[1:]:
            result={'matrix':name,'kernel':kernel,'cache_mode':'flush' if phase=='profile' else 'warm_no_flush',
                    'block_size':row['Block Size'],'grid_size':row['Grid Size']}
            for key,metric in metrics.items():
                value=float(row[metric].replace(',',''))
                if key=='dram_gb_s':value *= {'Gbyte/second':1,'Tbyte/second':1000,'Mbyte/second':.001,'byte/second':1e-9}[units[metric]]
                if key=='kernel_us':value *= {'usecond':1,'nsecond':.001,'msecond':1000,'second':1e6}[units[metric]]
                result[key]=value
            ncu.append(result)
write(DATA/'ncu_metrics.csv',ncu)
if ncu:
    names=['bcsstk13','bcsstk17','lap2d_768x768'];fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    for i,kernel in enumerate(['warp_dot','optimized_dot']):
        rows=[next(r for r in ncu if r['matrix']==name and r['kernel']==kernel and r['cache_mode']=='warm_no_flush') for name in names]
        bars=axes[0].bar(np.arange(3)+(i-.5)*.35,[r['kernel_us'] for r in rows],.35,label=kernel)
        axes[0].bar_label(bars,labels=[f"{r['kernel_us']:.1f}" for r in rows],padding=3,fontsize=8)
        bars=axes[1].bar(np.arange(3)+(i-.5)*.35,[r['dram_gb_s'] for r in rows],.35,label=kernel)
        axes[1].bar_label(bars,labels=[f"{r['dram_gb_s']:.2f}" for r in rows],padding=3,fontsize=8)
    for ax in axes:
        ax.set_xticks(np.arange(3));ax.set_xticklabels(['bcsstk13','bcsstk17','Laplacian 768']);ax.legend(fontsize=8)
    axes[0].set(yscale='log',ylabel='Profiled kernel duration (microseconds)',title='Before / after: fused SpMV-dot')
    axes[1].set(ylabel='DRAM bandwidth (GB/s)',title='DRAM traffic (small cases may stay in cache)')
    fig.text(.5,.02,'Nsight Compute diagnostic launches: 3 warmups, cache-control=none, clocks unlocked. Excluded from benchmark timings.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.07,1,1));fig.savefig(FIG/'06-ncu-before-after.png',dpi=180);plt.close(fig)

# Read the installed Nsight Systems SQLite schema, preserving simultaneous lanes.
def union_ns(intervals):
    total=0;end=None
    for a,b in sorted(intervals):
        if end is None or a>end:total+=b-a;end=b
        elif b>end:total+=b-end;end=b
    return total
def clipped(intervals,start,end):
    return [(max(a,start),min(b,end)) for a,b in intervals if b>start and a<end]
traces=[];timeline=[]
for rec in latest.get('profile',{}).get('records',[]):
    if not rec['tag'].startswith('nsys-stats-'):continue
    label=rec['tag'][len('nsys-stats-'):];name,kernel=label.rsplit('-',1)
    database=artifact(rec['log']).parent/('timeline-'+label+'.sqlite')
    db=sqlite3.connect(database)
    strings=dict(db.execute('select id,value from StringIds'))
    nvtx=[(a,b,text or strings.get(textid,'')) for a,b,text,textid in db.execute('select start,end,text,textId from NVTX_EVENTS where end is not null')]
    kernels=list(db.execute('select start,end from CUPTI_ACTIVITY_KIND_KERNEL'))
    copies=list(db.execute('select start,end,copyKind from CUPTI_ACTIVITY_KIND_MEMCPY'))
    d2h_ids={row[0] for row in db.execute('select correlationId from CUPTI_ACTIVITY_KIND_MEMCPY where copyKind=2')}
    runtime=list(db.execute('select start,end,nameId,correlationId from CUPTI_ACTIVITY_KIND_RUNTIME'))
    sync=[(a,b) for a,b,nid,_ in runtime if 'Synchronize' in strings[nid]]
    # Pageable status/result copies can block inside cudaMemcpyAsync itself.
    # Report API wall intervals, rather than calling all of this pure idle time.
    waits=sync+[(a,b) for a,b,nid,cid in runtime if 'cudaMemcpy' in strings[nid] and cid in d2h_ids]
    read=next((a,b) for a,b,t in nvtx if t=='cpu_matrix_read_and_csr')
    rcm=next((a,b) for a,b,t in nvtx if t=='cpu_rcm_and_rhs_permutation')
    for start,end,ordering in nvtx:
        if ordering not in ['original','reordered']:continue
        row={'matrix':name,'kernel':kernel,'ordering':ordering,'window_ms':(end-start)/1e6,
             'read_once_ms':(read[1]-read[0])/1e6,'rcm_once_ms':(rcm[1]-rcm[0])/1e6,
             'gpu_kernel_busy_ms':union_ns(clipped(kernels,start,end))/1e6,
             'host_copy_sync_api_ms':union_ns(clipped(waits,start,end))/1e6,
             'host_sync_only_api_ms':union_ns(clipped(sync,start,end))/1e6}
        for kind,field in [(1,'h2d_busy_ms'),(2,'d2h_busy_ms')]:
            row[field]=union_ns(clipped([(a,b) for a,b,k in copies if k==kind],start,end))/1e6
        for a,b,t in nvtx:
            if start<=a and b<=end and t not in ['original','reordered']:row[t+'_ms']=(b-a)/1e6
        traces.append(row)
        if name=='bcsstk13' and ordering=='original':
            timeline.append((kernel,read[0],end,nvtx,kernels,copies,waits))
    db.close()
write(DATA/'gpu_phases.csv',traces)
if timeline:
    from matplotlib.patches import Patch
    fig,axes=plt.subplots(2,1,figsize=(12,7),sharex=True)
    colors={'cpu_matrix_read_and_csr':'#8c75ab','cpu_rcm_and_rhs_permutation':'#b8a5cd',
            'gpu_setup_alloc_and_h2d':'#999999','cuda_graph_setup':'#aaaaaa',
            'host_original_system_verification':'#937b67','gpu_iterations_and_host_waits':'#dddddd'}
    width=max((end-start)/1e6 for _,start,end,*_ in timeline)
    for ax,(kernel,start,end,nvtx,kernels,copies,waits) in zip(axes,sorted(timeline,reverse=True)):
        def bars(spans,y,color):
            spans=clipped(spans,start,end)
            ax.broken_barh([((a-start)/1e6,(b-a)/1e6) for a,b in spans],(y-.3,.6),facecolors=color)
        for label,color in colors.items():bars([(a,b) for a,b,t in nvtx if t==label],4,color)
        bars(waits,3,'#d15b48');bars(kernels,2,'#267bb5')
        bars([(a,b) for a,b,k in copies if k==1],1,'#319770')
        bars([(a,b) for a,b,k in copies if k==2],0,'#d6a22e')
        ax.set_yticks(range(5));ax.set_yticklabels(['GPU D2H','GPU H2D','GPU kernels','Host D2H / sync APIs','Host phases'])
        ax.set(title='bcsstk13: '+kernel+' (original ordering)',xlim=(0,width),ylim=(-.6,4.6));ax.grid(axis='x',alpha=.15)
    axes[-1].set_xlabel('Milliseconds since matrix reading started (CUDA context initialization excluded)')
    fig.legend(handles=[Patch(color=c,label=t) for c,t in [('#8c75ab','Read / CSR'),('#b8a5cd','RCM'),('#999999','Device / graph setup'),('#dddddd','Iteration wall window'),('#937b67','Host verification')]],loc='lower center',ncol=5,fontsize=8,bbox_to_anchor=(.5,.035))
    fig.text(.5,.01,'Diagnostic trace: copy/sync API intervals include waiting and overhead, and overlap GPU work. Do not add lane times.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.09,1,1));fig.savefig(FIG/'03-required-gpu-timeline.png',dpi=180);plt.close(fig)

methods=['# Validation and measurement method','',machine,'',
    '## Method paragraph for the report',
    'We integrated Nitin\'s configurable SpMV and fused SpMV-dot kernels into Aashrith\'s CG/Jacobi-PCG solver, retaining the original warp kernel as the baseline. We checked correctness before performance: standalone kernels against a CPU reference, and complete solves against the original matrix and RHS after undoing RCM. We tested 22 real Matrix Market inputs and four generated Laplacians, both before and after RCM. Native PCG used rtol=1e-8 and a 50000-iteration budget; six difficult SPD cases used explicitly labelled host-assisted refinement with a 150000-iteration budget. We compared serial/OpenMP CPU and baseline/optimized GPU executions on the same LS6 node and reported repeated-run medians. Native GPU comparisons were confirmed with longer warmups and reversed backend order. Setup and reordering were recorded separately. ThreadSanitizer/Archer, AddressSanitizer/UBSan and CUDA Compute Sanitizer checked the tested execution paths; Nsight Compute, Nsight Systems and a targeted CPU timing experiment supplied diagnostic evidence, separate from ordinary benchmark timings.',
    '',
    '## What changed',
    '- Nitin supplied configurable SpMV and fused SpMV-dot kernels plus a parameter benchmark.',
    '- Aashrith integrated those kernels into the CUDA-Graph CG/PCG solver behind --spmv optimized.',
    '- The original --spmv warp path remains available as a controlled baseline.',
    '- Added single-kernel checks for profilers, regression/edge tests, sanitizer commands, CPU phase measurements and NVTX trace ranges.',
    '- Existing matrix reader, CPU SpMV and RCM implementations are reused.',
    '- Nitin\'s kernel implementation files spmv_optimized.cu/.cuh are unchanged from gpu-optimization commit a1f1e3a4165815968f82cec5bd27e142a40ddf53. The benchmark gains a selected-kernel profiler interface.',
    '- Fixed shell wrappers so failed solves produce a failing exit status instead of being hidden by tee or a later successful command.',
    '', '## Inputs and correctness',
    '- Collection: 22 real NIST Matrix Market cases (the supplied 20 plus bcsstk01/02), and Laplacians of side length 128, 256, 512 and 768 from the teammate-provided generator.',
    '- The collection has 25 SPD solve cases and bcsstm27, which must be rejected for nonpositive curvature.',
    '- Six refined cases: nos7, s3rmq4m1, s3rmt3m1, s3rmt3m3, s3dkq4m2 and s3dkt3m2. Refined and native data are separate methods, not interchangeable speed comparisons.',
    '- Standalone kernels: all 60 parameter combinations on every collection input, plus square, skewed-degree and rectangular fixtures with empty rows. Fused dots require square matrices.',
    '- Additional standalone-only coverage: the ten teammate-provided nonsymmetric matrices. These are not CG solve cases and are not included in the 26-input solver collection.',
    '- Solver regressions: known solutions, CG/PCG/refinement, both kernel paths/orderings, zero RHS, iteration caps 0/1/7/51, invalid parameters, nonfinite inputs and indefinite rejection.',
    '- Separate analytic ill-conditioned 2x2 fixture checks the authoritative extended solution and demonstrates that rounding it to FP64 can lose the requested accuracy.',
    '', '## Sanitizer evidence',
    '- CPU API test: AddressSanitizer plus UndefinedBehaviorSanitizer.',
    '- OpenMP native and refined solves: Clang ThreadSanitizer with Archer enabled, including serial, static, dynamic and guided paths. A separate intentionally racy positive control must be detected.',
    '- CUDA memcheck and racecheck: baseline and optimized fused kernels, extreme lane/block settings, capped grid-stride processing, and both full-solver kernel paths on small fixtures.',
    '- A passed negative test means the expected error was detected; it does not mean that input was solved.',
    '', '## Ordinary performance measurements',
    '- CPU: optimized build; serial and static OpenMP at 4, 16 and 32 threads; one warmup and five measured runs.',
    '- OpenMP parallelizes the supplied SpMV; vector operations, reductions and true-residual checks remain serial. GPU speedups are against this tested CPU solver, not a fully parallel CPU CG implementation.',
    '- Initial GPU native measurements used two warmups and five measured runs. Several baseline series drifted downward partway through; these initial rows are retained in the bench/coverage manifests but superseded for final native comparisons.',
    '- Confirmed GPU native: 20 warmups per ordering (1000 for the tiny bcsstk01/02), five measured runs in each of two blocks; warp then optimized in block 0, optimized then warp in block 1. Final summaries use all 10 repeats per backend/ordering.',
    '- Refined examples: one warmup and five measured runs. CPU and GPU share rtol=1e-8, atol=0, RHS=ones and total budget 150000.',
    '- Native PCG budget is 50000. Report medians and retain all repeats and per-block results.',
    '- verified_solve_ms includes solving, GPU result download and the original-system check; one-time setup, input loading and CUDA context initialization are separate.',
    '- Kernel-only sweep: 60 parameter combinations, three warmups and 21 measured CUDA-event runs per configuration; selected fused configuration is retested.',
    '- Kernel-only timings exclude host transfers and initialization. Offline tuning is not part of solve time.',
    '- The fused microbenchmark event region includes the per-launch dot-buffer zeroing. NCU isolates the kernel itself. A configuration selected by this sweep is not guaranteed to minimize complete-solver time.',
    '- Eight core native cases use a separately selected fused-kernel configuration. bcsstk01/02 and refined comparisons use fixed lanes=8, threads=128, broadcast=1, max_blocks=0.',
    '- Performance coverage is 12 inputs (10 native and two refined), both orderings. Other collection cases are correctness checks, not repeated performance claims.',
    '- The two refined timing examples were not counterbalanced and are exploratory; final before/after performance figures use only the confirmed native comparisons.',
    '- OpenMP affinity: OMP_PLACES=cores and OMP_PROC_BIND=close; one GPU selected by CUDA_VISIBLE_DEVICES=0. Clocks were not fixed. Two native GPU blocks reverse backend order; this is counterbalancing, not randomized trials or a guarantee against all drift.',
    '- Sanitizer/profiler timings are diagnostic and are not mixed with ordinary benchmark measurements.',
    '', '## Accuracy and limitations',
    '- A measured solve passes only after certification against the original matrix and RHS, including restoring the permutation.',
    '- Refined mode retains host long-double x and residuals; FP64 corrections execute on the selected backend. It is host-assisted on GPU.',
    '- bcsstm27 is an expected CG rejection, not a successful solve.',
    '- Failure/zero-budget tests pass when they reject or stop correctly; that does not mean their requested solve converged.',
    '- RCM leaves the mathematical system unchanged, but floating-point accumulation can change iterations. The summary retains reordered iterations. Its reuse break-even estimate assumes the same matrix/RHS and amortizes the measured one-time RCM plus RHS permutation; a new RHS needs a new permutation.',
    '', '## Profiling method',
    '- CPU phase experiment: one warmup and three runs at 1/4/16/32 threads; measure the supplied SpMV callback and the remaining solver wall time. Other time includes vectors, reductions and serial true-residual checks.',
    '- Amdahl prediction uses the measured serial non-SpMV fraction. The effective fraction inferred from measured 32-thread speedup also includes parallel overhead; it is not a direct measurement of inherently serial instructions.',
    '- perf stat counts cycles, instructions, cache references and misses for a serial bcsstk17 process; its scope includes reading/reordering/warmup/verification. Counters were multiplexed, so do not present them as isolated SpMV counts.',
    '- Nsight Compute: full metric set for baseline/optimized fused SpMV-dot on bcsstk13, bcsstk17 and the largest Laplacian. Keep cache-flushed and warmed/no-flush captures separate. Warm mode skips one correctness launch and three warmups; clocks are unlocked.',
    '- Nsight Systems: baseline/optimized bcsstk13/17, one run and no warmup, tracing CUDA graph nodes and NVTX phase ranges. Figure 3 excludes context initialization and stops after the first original-order solve. The raw trace includes reordered solves too.',
    '- Timeline lanes overlap. Host D2H/sync API durations include waiting and API/profiler overhead; do not add them to GPU kernel time or label them pure idle time.',
    '', '## Recorded checks',
    '| Phase | Passed / recorded | State |','| --- | ---: | --- |']
for phase,m in latest.items():methods.append(f"| {phase} | {sum(r['passed'] for r in m['records'])}/{len(m['records'])} | {m['state']} |")
methods += ['', 'The phase JSON files contain exact commands, inputs and hashes, compiler versions, hardware, environment, exit codes and checked solver rows.',
            'For the saved November 30 campaign, raw-evidence.zip contains those phase JSON files, sanitizer logs and NCU/NSys reports. This summary command reads the archive automatically; newly generated campaigns can also use loose phase files.',
            'A clean sanitizer run is evidence for the tested inputs, not a proof for all possible executions.',
            '', '## Reproduce on an allocated LS6 A100 node',
            '```bash','module load gcc/11.2.0 cuda/12.2 python3/3.9.7 llvm/18.1.7',
            'python3 scripts/fetch_inputs.py --generated',
            'bash scripts/validate_ls6.sh all results/validation',
            'python3 scripts/summarize_validation.py results/validation','```',
            '', 'If the LLVM module omits compiler-rt, validate_ls6.sh builds the matching official runtime in a caller-owned scratch directory.',
            'The final Git commit/tag must be recorded after the user commits the integration. This run records exact source hashes; no commit or push is performed by the runner.']
methods += ['', '## Observed results (this run only)',
            '| Real matrix | Warp GPU ms | Optimized GPU ms | Speedup |',
            '| --- | ---: | ---: | ---: |']
for row in real:
    methods.append(f"| {row['matrix']} | {row['warp_ms']:.3f} | {row['optimized_ms']:.3f} | {row['optimized_vs_warp']:.2f}x |")
methods += ['', 'These are original-order native-PCG verified solve medians, not all 22 real matrices. The CSV includes every repeat and iterations; floating-point reduction order can change iteration counts.',
            'The full-solver result is the performance outcome. A single profiled microkernel is diagnostic and may not move in the same direction on a small cached matrix; in particular, bcsstk13\'s standalone NCU capture does not establish a kernel-only speedup.',
            '', '### CPU scaling evidence']
for row in amdahl:
    methods.append(f"- {row['matrix']}: SpMV is {100*row['serial_spmv_fraction']:.1f}% of serial phase time; measured 32-thread solve speedup {row['measured_32_speedup']:.2f}x, versus Amdahl estimate {row['amdahl_32_prediction']:.2f}x. Measured SpMV speedup alone is {row['spmv_32_speedup']:.2f}x.")
if ncu:
    lap=[r for r in ncu if r['matrix']=='lap2d_768x768' and r['cache_mode']=='warm_no_flush']
    old=next(r for r in lap if r['kernel']=='warp_dot');new=next(r for r in lap if r['kernel']=='optimized_dot')
    methods += ['', '### GPU memory evidence',
                f"- Largest Laplacian, warmed NCU capture: fused kernel {old['kernel_us']:.2f} -> {new['kernel_us']:.2f} microseconds; DRAM bandwidth {old['dram_gb_s']:.1f} -> {new['dram_gb_s']:.1f} GB/s; achieved occupancy {old['achieved_occupancy_pct']:.1f}% -> {new['achieved_occupancy_pct']:.1f}%.",
                '- Small matrices have very little warmed DRAM traffic and can fit in cache. Do not describe every tested matrix as DRAM-bandwidth limited. Some collected short-kernel L2 hit metrics slightly exceed 100%; retain those raw values as a measurement limitation rather than interpreting them as literal probabilities.']
methods += ['', '## Evidence map',
            '- data/checks.csv: each recorded command and its pass/fail result.',
            '- data/correctness.csv: complete CPU and both GPU kernel paths on the 26 solver inputs, with statuses/residuals and expected non-SPD rejections.',
            '- data/cpu.csv and gpu.csv: repeated performance rows; performance_summary.csv: matched medians, ranges, iterations and RCM overhead.',
            '- data/gpu_blocks.csv: each five-run confirmation block, so backend-order sensitivity remains visible.',
            '- data/kernel_parameters.csv: full core-case tuning sweeps; cpu_phases.csv and amdahl.csv: CPU scaling evidence.',
            '- data/ncu_metrics.csv and gpu_phases.csv: profiler summaries; raw-evidence.zip: raw phase records and sanitizer/profiler evidence (work/profile*/ inside the archive).',
            '- figures/01, 02 and 03: required CPU scaling, size scaling and GPU timeline figures. Figures 04-06 support optimization and bottleneck analysis.',
            '- Interpret correctness coverage separately from the smaller subset with repeated timings. This is one node/session, not evidence of universal speedups.']
(ROOT/'METHODS.md').write_text('\n'.join(methods)+'\n')
print('Wrote checks, matched repeated data, performance summary, methods and report figures:',ROOT)
if archive_temp is not None:archive_temp.cleanup()
