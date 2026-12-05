"""Production MicroAPI arithmetic and receiver loop under a bounded host model."""
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]


def test_actual_vector_prefix_mapping_and_receiver_loop(tmp_path):
    source = tmp_path / 'zero.cpp'
    source.write_text('#include \"ep16_zero_cpu.hpp\"\n' + r'''int main(){
 static_assert(u::ZeroReceiverUbLayout::bytes==65536);
 std::mt19937 rng(719);
 for(unsigned bs:{32U,64U,128U})for(unsigned mode=0;mode<5;++mode){
  std::array<unsigned,2048> snapshot; snapshot.fill(0xdeadbeef);
  for(unsigned s=0;s<16;++s)for(unsigned e=0;e<24;++e)snapshot[s*128+e]=0;
  for(unsigned s=0;s<16;++s)for(unsigned t=0;t<bs;++t){
   for(unsigned k=0;k<8;++k){
    if(mode==0||(mode==1&&k))continue;
    unsigned e=mode==1?23:mode==2?k:mode==3?(t*7+k)%24:(rng()%3)*8+k;
    ++snapshot[s*128+e];
   }
  }
  std::array<unsigned,400> prefix;prefix.fill(0xa5a5a5a5);
  auto tensor=[](auto& a){return AscendC::LocalTensor<uint8_t>{reinterpret_cast<uint8_t*>(a.data())};};
  AscendC::MicroAPI::readStart=snapshot.data();AscendC::MicroAPI::readWords=snapshot.size();
  u::SmallCountPrefix384(tensor(snapshot),tensor(prefix));
  unsigned total=0;std::vector<unsigned> oracle;
  for(unsigned e=0;e<24;++e)for(unsigned s=0;s<16;++s){
   unsigned n=snapshot[s*128+e];assert(n<=bs);
   for(unsigned q=0;q<n;++q)oracle.push_back((e*16+s)*bs+q);
   total+=n;assert(prefix[e*16+s]==total);
  }
  for(unsigned i=384;i<400;++i)assert(prefix[i]==0xa5a5a5a5);
  unsigned coverage=0;
  for(unsigned r=0;r<32;++r){
   u::ZeroReceiverRange range(total,r);assert(range.begin==coverage&&range.tasks<=512);coverage+=range.tasks;
   std::array<unsigned,528> task;task.fill(0xdeadbeef);
   AscendC::MicroAPI::readStart=prefix.data();AscendC::MicroAPI::readWords=384;
   u::SmallReceiveTasks384(tensor(prefix),tensor(task),range.begin,range.tasks,bs);
   for(unsigned i=0;i<range.tasks;++i)assert(task[i]==oracle[range.begin+i]);
   for(unsigned i=range.tasks;i<task.size();++i)assert(task[i]==0xdeadbeef);
   Payload io(task.data(),range.tasks,range.begin);u::CopyZeroReceiverPayloads(io,range.begin,range.tasks);io.Finish();
   assert(io.loads==range.tasks&&io.records==range.tasks);
   for(unsigned i=0;i<range.tasks;++i)assert(io.out[32+i]==task[i]);
   for(unsigned i=0;i<32;++i)assert(io.out[i]==-1&&io.out[32+range.tasks+i]==-1);
  }
  assert(coverage==total);
  // All possible output rows, including first/last occupied region and repeated prefix values.
  for(unsigned begin=0;begin<total;begin+=63){
   unsigned n=std::min(63U,total-begin);std::array<unsigned,80> task;task.fill(0x12345678);
   u::SmallReceiveTasks384(tensor(prefix),tensor(task),begin,n,bs);
   for(unsigned i=0;i<n;++i)assert(task[i]==oracle[begin+i]);
   for(unsigned i=n;i<80;++i)assert(task[i]==0x12345678);
  }
 }
}
''')
    binary = tmp_path / 'zero'
    subprocess.run(['c++', '-std=c++17', '-O2', '-fno-strict-aliasing', '-Wall', '-Wextra', '-Werror',
                    '-I', str(ROOT / 'tests/elastic/fixtures'), '-I', str(ROOT / 'deep_ep/include'), str(source), '-o', str(binary)], check=True)
    subprocess.run([str(binary)], check=True, timeout=30)
