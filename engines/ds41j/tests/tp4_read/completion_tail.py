"""Exercise the Rust helper in isolation, without an engine, networking or a model."""
import os
from pathlib import Path
import subprocess as sp
import tempfile
import sys

root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[2]
s=(root/'front/src/main.rs').read_text(encoding="utf-8")
ffi=(root/'front/src/ffi.rs').read_text(encoding="utf-8")
opts=ffi[ffi.index('pub struct Ds41SubmitOpts'):].split('\n}',1)[0]+'\n}'
begin='static COMPLETION_TAIL_CFG:' if 'static COMPLETION_TAIL_CFG:' in s else 'fn completion_tail_cfg('
piece=s[s.index(begin):s.index('fn parse_completion_req_params(')]
cfg='let _ = COMPLETION_TAIL_CFG.set(completion_tail_cfg(world));' if begin.startswith('static') else ''
test=r'''
fn main(){
    let world:u32=std::env::args().nth(1).unwrap().parse().unwrap();
    SETUP
    let mut o=ffi::Ds41SubmitOpts::default();
    let p=completion_auto_breakpoint(&o,6274);
    println!("world={world} cut={p}");
    assert_eq!(completion_breakpoint_for(64,1024,&o,1023),0);
    assert_eq!(completion_breakpoint_for(0,1024,&o,8192),0);
    assert_eq!(completion_breakpoint_for(64,1024,&o,1024),960);
    o.bypass_cache=1; assert_eq!(completion_auto_breakpoint(&o,8192),0);
    o.bypass_cache=0;o.cache_breakpoint=37;
    assert_eq!(completion_auto_breakpoint(&o,8192),37);
    if world==4 && std::env::var("DS41_COMPLETION_TAIL").is_err(){
        assert!(p==6208||p==6210);
    } else {assert_eq!(p,0);}
}'''.replace('SETUP',cfg)
with tempfile.TemporaryDirectory() as tmp:
    p=Path(tmp)
    (p/'case.rs').write_text('mod ffi { #[derive(Default)] '+opts+' }\n'+piece+test)
    exe=p/('case.exe' if os.name=='nt' else 'case')
    sp.run(['rustc','--edition=2021','-Awarnings',str(p/'case.rs'),'-o',str(exe)],timeout=30,check=True)
    errors=0
    for world,tail in ((4,None),(1,None),(2,None),(4,'0'),(4,str((1<<64)-1))):
        env={k:v for k,v in os.environ.items() if not k.startswith('DS41_COMPLETION_')}
        if tail:env['DS41_COMPLETION_TAIL']=tail
        errors+=sp.run([str(exe),str(world)],env=env,timeout=3).returncode!=0
    print('failures',errors)
    raise SystemExit(int(errors>0))
