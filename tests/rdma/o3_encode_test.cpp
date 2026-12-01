// Execute the production register encoder with lane-exact host Reg doubles;
// compare all bytes against the independent scalar wire encoder.
#include <deep_ep/comm/rdma_batch_encode.hpp>
#include <array>
#include <cassert>
#include <cstring>
using namespace deep_ep::rdma;
struct Scalar {uint32_t* p;void write_word(uint32_t offset,uint32_t v){p[offset/4]=v;}};
int main(){
 for(uint32_t batch:{1U,2U}) for(uint32_t tokens:{1U,2U})
 for(uint32_t sq:{0U,6U,7U,8U,0xfffffffeU}) for(uint32_t wr:{0U,3U,65535U,0xffffffffU})
 for(uint64_t base:{0x123450000ULL,0x12345fffffff0ULL}) {
  Queue q{};q.sq_depth=8;q.local_address=base;q.remote_address=base+64;
  q.local_key=0x12345678;q.remote_key=0x87654321;
  QueueState state;state.sq_head=sq;state.wr_head=wr;
  uint32_t tasks[]{31,tokens,4,3-tokens};
  alignas(32) uint32_t actual[64],expected[64];
  for(auto& x:actual)x=0xdeadbeef;
  for(auto& x:expected)x=0xdeadbeef;
  encode_four_sge_batch(q,state,{reinterpret_cast<uint8_t*>(actual)},{tasks},0,batch,
    7168,8192,64,3776,3584,32,128,7168,7232,7488);
  Scalar io{expected};
  for(uint32_t i=0;i<batch;++i){const uint32_t n=tasks[i*2+1],off=7168+i*8192;
   Sge sges[]{{off,n*3584,0},{off+7168,n*32,0},{off+7232,n*128,0},{off+7488,32,0}};
   encode_write(q,io,i*128,sq+i*2,wr+i,64+uint64_t(tasks[i*2])*3776,sges,4,n*(3584+32+128)+32,i+1==batch);
  }
  assert(!std::memcmp(actual,expected,sizeof(actual)));
 }
}
