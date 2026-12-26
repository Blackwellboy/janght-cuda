"""CPU only. Exercise the real rank layouts and loader without transferring the payload."""
from pathlib import Path
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1]
stub = r'''
#pragma once
#include "fake_cuda.h"
enum { cudaHostRegisterDefault = 0 };
inline cudaError_t cudaHostRegister(void*, size_t, unsigned) { return cudaSuccess; }
inline cudaError_t cudaHostUnregister(void*) { return cudaSuccess; }
inline cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }
'''
test = r'''
#include "hy41_weights.h"
#include <cassert>
#define main pack_main
#include "hy41_pack.cpp"
#undef main

// Read the real header, descriptors and quantization table. Skip bulk transfers.
extern "C" ssize_t __real_pread(int,void*,size_t,off_t);
extern "C" ssize_t __wrap_pread(int f,void* buf,size_t len,off_t pos) {
    if (len >= 1048576) return len;
    return __real_pread(f,buf,len,pos);
}
cudaError_t fake_malloc(void** p, size_t) { *p = reinterpret_cast<void*>(1ULL<<40); return cudaSuccess; }
cudaError_t cudaFree(void*) { return cudaSuccess; }
cudaError_t cudaMemcpy(void*, const void*, size_t, cudaMemcpyKind) { return cudaSuccess; }

int main() {
    unsetenv("HY41_EXACT_BF16");
    for (int tp : {1,2,4}) for (int rank=0;rank<tp;rank++) for (int mode=0;mode<3;mode++) {
        const bool jang = mode != 0;
        LayerQuantTable profile{};
        for (int i=1; i<kNumLayers && jang; ++i)
            for (int side=0; side<2; ++side)
                profile[i][side] = static_cast<ExpertQuantKind>(1 + (i+side)%5);
        auto layout = build_layout(rank,tp,mode==2,jang,profile);
        PackHeader h{};
        h.magic=kPackMagic; h.version=jang?kPackVersionJang:kPackVersion;
        h.tp_world=tp; h.tp_rank=rank; h.has_dfly2=mode==2; h.num_tensors=layout.descs.size();
        h.payload_offset=layout.descs[0].offset; h.total_file_bytes=layout.cur_off;
        h.payload_bytes=h.total_file_bytes-h.payload_offset;
        auto check = [&](bool expected) {
            int fd=open("sample.hy41",O_RDWR|O_CREAT|O_TRUNC,0600);
            assert(fd>=0 && !ftruncate(fd,h.total_file_bytes));
            assert(pwrite_exact(fd,&h,sizeof(h),0));
            assert(pwrite_exact(fd,layout.descs.data(),layout.descs.size()*sizeof(PackTensorDesc),sizeof(h)));
            if (jang) assert(pwrite_exact(fd,profile.data(),sizeof(profile),layout.off_of("moe.quant_kinds")));
            close(fd);
            ModelWeights weights;
            std::string error;
            bool ok=weights.load("sample.hy41",rank,tp,&error);
            if(ok!=expected) std::fprintf(stderr,"TP %d rank %d expected %d: %s\n",tp,rank,expected,error.c_str());
            assert(ok==expected);
            if (ok && jang) for (int i=1;i<kNumLayers;i++) {
                const auto& m=weights.layers[i].moe;
                assert(m.exp_gu_kind==profile[i][0] && m.exp_dn_kind==profile[i][1]);
                assert(m.exp_gu_u32 && m.exp_dn_u32 && m.exp_gu_sb && m.exp_dn_sb);
            }
        };
        check(true);
        if (!jang) continue;
        h.version=kPackVersion; check(false); h.version=kPackVersionJang;
        auto& words=layout.descs[layout.by_name.at("L1.moe.exp_gu_u32")];
        words.offset+=256; check(false); words.offset-=256;
        words.shape[2]++; check(false); words.shape[2]--;
        auto& table=layout.descs[layout.by_name.at("moe.quant_kinds")];
        table.nbytes--; check(false); table.nbytes++;
        table.name[0]='?'; check(false); table.name[0]='m';
        std::swap(layout.descs[0],layout.descs[1]); check(false);
        std::swap(layout.descs[0],layout.descs[1]);
        auto& scale=layout.descs[layout.by_name.at("L1.moe.exp_dn_sb")];
        scale.dtype=kDtypeF16; check(false); scale.dtype=kDtypeBF16;
        profile[1][0]=kExpNvfp4; check(false);
        profile[1][0]=kExpJangh2; check(false);
    }
}
'''
with tempfile.TemporaryDirectory() as tmp:
    d = Path(tmp)
    (d/'test.cpp').write_text(test)
    for name in ('cuda_runtime.h', 'cuda_bf16.h', 'cublas_v2.h', 'cublasLt.h'):
        (d/name).write_text(stub if name == 'cuda_runtime.h' else '#include "cuda_runtime.h"\n')
    subprocess.run(['g++', '-std=c++17', '-O1', '-pthread', '-DHY41_WITH_CUDA=1',
                    '-I',d,'-I',root/'tests/cpu_engine','-I',root/'include','-I',root/'src/packer',
                    d/'test.cpp',root/'src/weights/hy41_weights.cpp','-ffunction-sections',
                    '-Wl,--gc-sections,--wrap=pread','-o',d/'test'],check=True)
    subprocess.run([d/'test'],cwd=d,check=True)
