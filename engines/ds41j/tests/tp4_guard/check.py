"""Linux CPU-only control test, time-bounded children, inherited local sockets."""
import os, sys, socket, statistics as stats, subprocess as sp, tempfile, time
from pathlib import Path
here=Path(__file__).resolve().parent
root=here.parents[1]
cc=os.getenv('CXX','g++')
cuda=Path(os.getenv('CUDA_HOME','/usr/local/cuda'))/'include'

def build(path,baseline,restart=False):
    source='src/comm/ds41j_comm.cpp'
    text=sp.check_output(['git','show',os.environ['DS41J_GUARD_BASE']+':engines/ds41j/'+source],cwd=root) if baseline else (root/source).read_bytes()
    (path/'transport.cpp').write_bytes(text)
    exe=path/('base' if baseline else 'test')
    sp.run([cc,'-std=c++17','-fno-access-control','-O3','-pthread','-ffunction-sections',
            '-fdata-sections','-Wl,--gc-sections','-I'+str(path),'-I'+str(cuda),
            '-I'+str(root/'include'),'-I'+str(root/'src/comm'),'-DBASE' if baseline else '-DFIX',
            *(['-Wl,--wrap=bind',here/'restart.cpp'] if restart else [here/'star.cpp']),'-o',exe],check=True,timeout=35)
    return exe

def case(exe,mode,drop=-1):
    links=[socket.socketpair() for _ in range(3)]
    kids=[];result=[]
    t=time.monotonic()
    try:
        for r in range({'local':1,'pair':2}.get(mode,4)):
            fds=[-1]*4
            for i,(a,b) in enumerate(links,1):
                if r==0:fds[i]=a.fileno()
                if r==i:fds[0]=b.fileno()
            kids.append(sp.Popen([exe,mode,str(r),str(drop),*map(str,fds)],
                         pass_fds=[fd for fd in fds if fd>=0],stdout=sp.PIPE,stderr=sp.PIPE))
        for a,b in links:a.close();b.close()
        for k in kids:
            result.append(k.communicate(timeout=max(.01,9-(time.monotonic()-t))))
        elapsed=time.monotonic()-t
        rc=[k.returncode for k in kids]
        logs=[err.decode().strip() for _,err in result]
        want=[0]*len(kids) if mode in ('local','pair','normal','idle','progress','load','stop') else [17 if i==drop else 70 for i in range(4)]
        assert rc==want,(mode,rc,want,logs)
        if mode=='normal':return float(result[0][0])
        if mode=='silent':assert 'startup deadline. pending rank(s) 1' in logs[0] and logs[0].endswith(' 1'),logs
        if mode=='hidden':assert 'gather read. pending rank(s) 3' in logs[0],logs
        if mode=='fanout':assert 'control write' in logs[0],logs
        if mode=='partial':assert 'control deadline' in logs[1],logs
        if mode=='stalled':assert any('ring progress deadline' in log for log in logs),logs
        if mode=='fault':assert 'ring fault before reply' in logs[2],logs
        assert elapsed<4.5,elapsed
        print(mode,drop,rc,round(1000*elapsed),'ms',logs[0],flush=True)
    finally:
        for k in kids:
            if k.poll() is None:k.kill()
            k.wait()
        for a,b in links:a.close();b.close()

with tempfile.TemporaryDirectory() as tmp:
    path=Path(tmp)
    test=build(path,False)
    if '--rc' in sys.argv:
        for name in ('load', 'progress', 'stalled', 'stop'): case(test,name)
        sp.run([build(path,False,True)],check=True,timeout=19)
        raise SystemExit(0)
    for r in range(4):case(test,'drop',r)
    for r in (1,2,3):case(test,'fanout',r)
    case(test,'silent');case(test,'hidden',3)
    case(test,'partial');case(test,'fault');case(test,'idle')
    # The before/after comparison needs the transport from before this change (DS41J_GUARD_BASE=<git ref>).
    exes=[build(path,True),test] if os.getenv('DS41J_GUARD_BASE') else [test]
    for exe in exes:
        case(exe,'local');case(exe,'pair')
    trials={exe:[] for exe in exes}
    for i in range(5):
        for exe in (exes if i%2==0 else exes[::-1]):
            trials[exe].append(case(exe,'normal'))
    for exe,runs in trials.items():
        print(exe.name,runs,'median us/op',stats.median(runs))
