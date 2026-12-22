std::vector<Slot> slots_;
std::vector<ParkedPrefixEntry> parked_pool_;
uint64_t tick_counter_=0,pool_id_counter_=0;
int stream_=0, comm_=0, d_tokens_=0, max_prefill_chunk_=8192;
std::atomic<int> prefix_cache_hits_{0},prefix_cache_misses_{0};
bool initialized_=true,loop_guard_enabled_=false,next_l1_prefetched_=false;
int next_l1_slot_=-1,engram_mode_=1;
struct {int calls=0;void wait_prefetch(int){++calls;}} engram_;
struct {int world_size=1;bool is_uma=true;} weights_;
struct {bool reuse_exact=true,enable_skeleton_sam=false;uint32_t max_model_len=1048576;} cfg_;
struct {
  void reset_slot(int){} bool hfd_active(){return false;}
  void reset_hfd_slot(int,int){} void prime_hfd_prompt(int,int,int,int){}
} dspark_;
struct {
  struct Row{int seq_len=0;int owner=0;};
  Row rows[16];
  bool fail=false;
  Row& slot(int i){return rows[i];}
  void free_slot(int i,int){slot(i)={};}
  void capture_checkpoint(int i,attn::KvCheckpoint& ck,int){
    ck.seq_len=slot(i).seq_len;ck.owner=slot(i).owner;
  }
  void detach_pages(int i,std::vector<int32_t>*,int*,int& len){len=slot(i).seq_len;free_slot(i,0);}
  bool fork_from_checkpoint(int i,int dst,const attn::KvCheckpoint& ck,int){
    if(fail||ck.seq_len>slot(i).seq_len)return false;
    slot(dst)={ck.seq_len,ck.owner};return true;
  }
  bool fork_from_detached(int dst,std::vector<int32_t>*,const attn::KvCheckpoint& ck,int){
    if(fail)return false;
    slot(dst)={ck.seq_len,ck.owner};return true;
  }
  bool can_restore_from_host(const attn::HostSpilledPages&,const attn::KvCheckpoint&){return !fail;}
  bool restore_from_host(int dst,const attn::HostSpilledPages&,const attn::KvCheckpoint& ck,int,int*){
    return fork_from_detached(dst,nullptr,ck,0);
  }
} kv_pool_;
bool evict_one_gpu_prefix_entry(int,uint64_t){return false;}
void free_pool_entry(size_t i){std::swap(parked_pool_[i],parked_pool_.back());parked_pool_.pop_back();}
explicit Engine(int n=3):slots_(n){}
int add(int rid,const std::vector<int32_t>& ids,uint32_t& cached,const std::vector<VlSpanMeta>& images={},ds41_submit_opts_t opts={}){
  return submit_impl({uint64_t(rid)},ids.data(),ids.size(),opts,{},images,&cached);
}
