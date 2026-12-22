"""Check only the worker loop and cleanup with fake SSH. No remote commands or signals."""
import re, subprocess, tempfile
from pathlib import Path
s=(Path(__file__).resolve().parents[1]/'scripts/janght-spark').read_text()
def part(start,end):
    i=s.index(start)
    return s[i:s.index(end,i)]
code=r'''
set -eu
PEER_FILE=$PWD/peer
PID_FILE=$PWD/pid
kill(){ exit 90; }
ssh(){
    printf "%s\n" "$*" >>messages
    local arg host=empty
    for arg in "$@";do case "$arg" in w1|w2|w3)host=$arg;;esac;done
    case "$*" in
        *"nohup env"*) echo "start $host" >>actions; test "$host" != "$break_on";;
        *"wpid="*) echo "stop $host" >>actions;;
        *) exit 88;;
    esac
}
'''+part('remote_pid_file()','\n')+'\n'+part('cmd_stop() {','\n}')+r'''
}
run(){
    local workers=(w1 w2 w3) world_size=4 bdir=dummy kv_tokens=1000 ram_prefix_gib=0 engram_dir=dummy no_dspark=0 max_slots=1 peer_verbs= peer_pack= pack=d/rank0.ds41j peers_arg=a,b,c,d
'''+part('    if [[ "$'+'{world_size}" -gt 1 ]]; then\n        ','\n    local serve_args=')+r'''
}
run
cmd_stop
'''
failed=False
for i in (1,2,3,4):
    with tempfile.TemporaryDirectory() as tmp:
        r=subprocess.run(['bash','-c',code],cwd=tmp,capture_output=True,text=True,timeout=4,env={'PATH':'/usr/bin:/bin','break_on':'w'+str(i)})
        assert r.returncode==(1 if i<4 else 0), (r.returncode,r.stderr)
        msgs=Path(tmp,'actions').read_text().splitlines()
        paths=re.findall(r'ds41j_worker_r([1-3])\.([a-f0-9-]{36})\.pid', Path(tmp,'messages').read_text())
        assert paths and len({key for rank,key in paths})==1
        assert {rank for rank,key in paths} == {str(j) for j in range(1,min(i,3)+1)}
        print(i,msgs)
        failed |= [x.split()[1] for x in msgs if x.startswith('stop')]!=['w'+str(j) for j in range(1,i)]
assert not failed
